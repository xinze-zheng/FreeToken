"""Lightning-Indexer scoring over indexer rows split by context (DCP), and the candidates a rank sends.

Supports packed RowFormat uint8 pools (FP4_E8M0_B32 on DeepSeek-V4) and plain bf16 pools.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kvcache.dsv4.row_format import RowFormat

from .row_format import load_rows

BLOCK_T = 64


def local_indexer_width(n_blocks: int, page_size: int, ratio: int, size: int) -> int:
    """Slots of the local axis covering blocks ``[0, n_blocks)``; the same on every rank."""
    per_page = page_size // ratio
    pages, tail = divmod(n_blocks, per_page)
    return pages * triton.cdiv(per_page, size) + triton.cdiv(tail, size)


@triton.jit
def _local_block(snap, query, local, stride_sb, stride_sw, width, n_stage,
                 PAGE: tl.constexpr, RATIO: tl.constexpr, RANK: tl.constexpr, SIZE: tl.constexpr):
    """Local slot -> (this rank's local row, the request's global block, whether that block exists)."""
    per_page: tl.constexpr = PAGE // RATIO
    local_per_page: tl.constexpr = (per_page + SIZE - 1) // SIZE
    page = local // local_per_page
    full = tl.load(snap + query * stride_sb + page * PAGE * stride_sw,
                   (local < width) & (page * per_page < n_stage), other=-1)
    base = tl.maximum(full, 0) // RATIO
    # the first offset of the page whose row this rank owns, then every SIZE-th
    offset = (RANK + SIZE - base % SIZE) % SIZE + (local % local_per_page) * SIZE
    block = page * per_page + offset
    valid = (local < width) & (offset < per_page) & (block < n_stage) & (full >= 0)
    return (base + offset) // SIZE, block, valid


@triton.jit
def _local_logits_kernel(
    q_ptr, w_ptr, pool_ptr, snap_ptr, valid_ptr, out_ptr,
    width, n_stage,
    stride_qb, stride_qh, stride_qd,
    stride_wb, stride_wh,
    stride_pr, stride_pd,
    stride_sb, stride_sw,
    PAGE: tl.constexpr, RATIO: tl.constexpr, RANK: tl.constexpr, SIZE: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, ROW_BYTES: tl.constexpr, FMT: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK: tl.constexpr,
):
    query, tile = tl.program_id(0), tl.program_id(1)
    local = tile * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(valid_ptr + query)
    per_page: tl.constexpr = PAGE // RATIO
    local_per_page: tl.constexpr = (per_page + SIZE - 1) // SIZE
    out = out_ptr + query * width + local
    # a tile past the live blocks scores nothing (a captured graph's work tracks the position, not the staged width)
    if (tile * BLOCK // local_per_page) * per_page >= limit:
        tl.store(out, tl.full((BLOCK,), float("-inf"), tl.float32).to(out_ptr.dtype.element_ty), local < width)
        return
    row, block, valid = _local_block(snap_ptr, query, local, stride_sb, stride_sw, width, n_stage, PAGE, RATIO, RANK, SIZE)
    valid = valid & (block < limit)
    h, d = tl.arange(0, BLOCK_H), tl.arange(0, D)
    q = tl.load(q_ptr + query * stride_qb + h[:, None] * stride_qh + d[None, :] * stride_qd, h[:, None] < H, other=0.0)
    if FMT >= 0:
        k = load_rows(pool_ptr, row, valid, d, D, ROW_BYTES, FMT).to(tl.bfloat16)
    else:
        k = tl.load(pool_ptr + row[:, None].to(tl.int64) * stride_pr + d[None, :] * stride_pd, valid[:, None], other=0.0)
    w = tl.load(w_ptr + query * stride_wb + h * stride_wh, h < H, other=0.0).to(tl.float32)
    score = tl.maximum(tl.dot(q, tl.trans(k)), 0.0) * w[:, None]
    logits = tl.sum(score, axis=0)
    tl.store(out, tl.where(valid, logits, float("-inf")).to(out_ptr.dtype.element_ty), local < width)


def indexer_local_logits(
    q, weights, pool, full_snap, valid, n_stage, ratio, page_size, rank, size, *, out_dtype, fmt: RowFormat | None = None
):
    """Head-reduced indexer logits ``[rows, local_indexer_width]`` of the blocks this rank owns."""
    rows, heads, dim = q.shape
    if page_size % ratio or not 0 <= rank < size:
        raise ValueError(f"no indexer row split for a {page_size}-token page at ratio {ratio}, rank {rank} of {size}")
    if full_snap.shape[0] != rows or full_snap.shape[1] < n_stage * ratio:
        raise ValueError(f"the full locs {tuple(full_snap.shape)} do not cover {n_stage} blocks of {rows} queries")
    want_cols = fmt.row_bytes(dim) if fmt is not None else dim
    if weights.shape != (rows, heads) or valid.shape != (rows,) or pool.shape[1] != want_cols:
        raise ValueError(f"indexer shapes differ: q {tuple(q.shape)}, weights {tuple(weights.shape)}, "
                         f"valid {tuple(valid.shape)}, pool {tuple(pool.shape)}")
    if fmt is not None:
        assert pool.dtype == torch.uint8 and pool.is_contiguous(), (pool.dtype, pool.shape)
    width = local_indexer_width(n_stage, page_size, ratio, size)
    out = torch.empty((rows, width), device=q.device, dtype=out_dtype)
    if width == 0 or rows == 0:
        return out
    _local_logits_kernel[(rows, triton.cdiv(width, BLOCK_T))](
        q, weights, pool, full_snap, valid, out,
        width, n_stage,
        *q.stride(), *weights.stride(), *pool.stride(), *full_snap.stride(),
        PAGE=page_size, RATIO=ratio, RANK=rank, SIZE=size,
        H=heads, D=dim, ROW_BYTES=want_cols, FMT=fmt.code if fmt is not None else -1,
        BLOCK_H=triton.next_power_of_2(heads), BLOCK=BLOCK_T,
        num_warps=4, num_stages=2,
    )
    return out


@triton.jit
def _pack_kernel(
    values, picks, snap, valid, packet,
    stride_sb, stride_sw, width, n_stage,
    K: tl.constexpr, PAGE: tl.constexpr, RATIO: tl.constexpr, RANK: tl.constexpr, SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    local = tl.load(picks + query * K + col, col < K, other=0)
    score = tl.load(values + query * K + col, col < K, other=float("-inf")).to(tl.float32)
    _, block, live = _local_block(snap, query, local, stride_sb, stride_sw, width, n_stage, PAGE, RATIO, RANK, SIZE)
    live = live & (block < tl.load(valid + query))
    tl.store(packet + (query * K + col) * 2, score.to(tl.int32, bitcast=True), col < K)
    tl.store(packet + (query * K + col) * 2 + 1, tl.where(live, block, -1).to(tl.int32), col < K)


def pack_indexer_candidates(values, picks, full_snap, valid, width, n_stage, ratio, page_size, rank, size):
    """A rank's best local slots as ``[rows, k, 2]`` int32 ``(fp32 score bits, global block)`` pairs."""
    rows, k = values.shape
    packet = torch.empty((rows, k, 2), dtype=torch.int32, device=values.device)
    if rows == 0 or k == 0:
        return packet
    _pack_kernel[(rows,)](
        values.contiguous(), picks.contiguous(), full_snap, valid, packet,
        *full_snap.stride(), width, n_stage,
        K=k, PAGE=page_size, RATIO=ratio, RANK=rank, SIZE=size, BLOCK=triton.next_power_of_2(k),
    )
    return packet


__all__ = ["indexer_local_logits", "local_indexer_width", "pack_indexer_candidates"]
