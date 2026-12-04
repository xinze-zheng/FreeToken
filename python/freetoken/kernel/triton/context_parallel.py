"""Decode context parallelism (DCP): cached KV rows split round-robin over ``size`` ranks.

Row ``s`` (a token, a compressed block, an index block) lives on rank ``s % size`` at local row
``s // size``; page tables and candidate lists stay global and identical on every rank. A rank
attends every query head over the rows it owns and produces a partial ``(O, LSE)`` state per head;
the states merge by log-sum-exp into what one rank would compute over all rows.

States travel as fp32 records of ``D + 1`` values, ``O`` then ``LSE``, packed destination-major:
``[size, b, m, h // size, D + 1]``, where group ``g`` holds the heads rank ``g`` owns after TP.

Supports both packed DeepSeek-V4 rows (uint8 FP8_E8M0_B64_ROPE) and bf16 GLM-5.3 latent rows.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .dsv4.sparse_attn import BLOCK_H, BLOCK_T, _sparse_attn_paged_splitk_kernel, split_count


@triton.jit
def _store_shard(
    pool,
    rows,
    values,
    stride_v,
    D: tl.constexpr,
    RANK: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # 64-bit before the multiply: page tables hold int32 slots, and local row * D passes 2^31 in a large pool
    slot = tl.load(rows + row).to(tl.int64)
    d = tl.arange(0, BLOCK)
    value = tl.load(values + row * stride_v + d, d < D, other=0)
    tl.store(
        pool + (slot // SIZE) * D + d,
        value,
        (d < D) & (slot >= 0) & (slot % SIZE == RANK),
    )


def store_shard(pool, rows, values, rank, size):
    """Scatter ``values[i]`` to local row ``rows[i] // size`` when this rank owns ``rows[i]``; others and ``-1`` are skipped."""
    rows = rows.contiguous()
    values = values.contiguous()
    if not rows.numel():
        return
    if not pool.is_cuda:
        owned = (rows >= 0) & (rows % size == rank)
        pool.index_copy_(0, rows[owned] // size, values[owned].to(pool.dtype))
        return
    _store_shard[(rows.numel(),)](
        pool,
        rows,
        values,
        values.stride(0),
        pool.shape[1],
        rank,
        size,
        triton.next_power_of_2(pool.shape[1]),
    )


@triton.jit
def _partition_candidates(
    idx,
    counts,
    out,
    out_counts,
    out_window_counts,
    WIDTH,
    WINDOW,
    RANK: tl.constexpr,
    SIZE: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    slot = tl.load(idx + row * WIDTH + col, col < WIDTH, other=-1)
    limit = WIDTH
    if HAS_COUNTS:
        limit = WINDOW + tl.load(counts + row)
    valid = (col < limit) & (slot >= 0) & (slot % SIZE == RANK)
    is_window = col < WINDOW
    win_owned = valid & is_window
    win_offset = tl.cumsum(win_owned.to(tl.int32)) - 1
    win_count = tl.sum(win_owned.to(tl.int32))
    tl.store(out + row * WIDTH + win_offset, slot // SIZE, win_owned)
    owned = valid & ~is_window
    offset = tl.cumsum(owned.to(tl.int32)) - 1
    tl.store(out + row * WIDTH + win_count + offset, slot // SIZE, owned)
    tl.store(out_counts + row, tl.sum(owned.to(tl.int32)))
    tl.store(out_window_counts + row, win_count)


def partition_candidates(idx, n_window, rank, size, counts=None):
    """This rank's part of a global ``[window | compressed]`` candidate list, as local rows."""
    idx = idx.contiguous().to(torch.int32)
    out = torch.empty_like(idx)
    local_counts = torch.empty(idx.shape[:-1], device=idx.device, dtype=torch.int32)
    window_counts = torch.empty_like(local_counts)
    if counts is not None:
        counts = counts.contiguous().to(torch.int32)
    _partition_candidates[(local_counts.numel(),)](
        idx,
        counts if counts is not None else idx,
        out,
        local_counts,
        window_counts,
        idx.shape[-1],
        n_window,
        rank,
        size,
        counts is not None,
        triton.next_power_of_2(idx.shape[-1]),
    )
    return out, local_counts, window_counts


@triton.jit
def _merge_local_states(
    mid_o,
    mid_lse,
    sink,
    out,
    rows_per_group,
    H: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    head = row % H
    d = tl.arange(0, D)
    maximum = tl.load(sink + head)
    denom = tl.where(maximum == -float("inf"), 0.0, 1.0)
    acc = tl.zeros((D,), tl.float32)
    for split in range(SPLITS):
        lse = tl.load(mid_lse + row * SPLITS + split)
        partial = tl.load(mid_o + (row * SPLITS + split) * D + d)
        new_max = tl.maximum(maximum, lse)
        alpha = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - new_max))
        beta = tl.where(lse == -float("inf"), 0.0, tl.exp(lse - new_max))
        acc = acc * alpha + partial * beta
        denom = denom * alpha + beta
        maximum = new_max
    value = tl.where(denom > 0, acc / denom, 0.0)
    state_lse = tl.where(denom > 0, maximum + tl.log(denom), -float("inf"))
    local_h = H // HEAD_GROUPS
    packed_row = (head // local_h) * rows_per_group + (row // H) * local_h + head % local_h
    tl.store(out + packed_row * (D + 1) + d, value)
    tl.store(out + packed_row * (D + 1) + D, state_lse)


def _launch_attention_splits(
    q, window, compressed, idx, n_window, scale, counts, window_counts, mid, lse, splits, packed_groups=0, sink=None
):
    b, m, h, d = q.shape
    is_packed = window.dtype == torch.uint8
    assert window.dtype == compressed.dtype, (window.dtype, compressed.dtype)
    # one gather site selects a pool base per column, so both pools share strides and 16-byte alignment
    assert window.stride() == compressed.stride() and window.stride(-1) == 1, (window.stride(), compressed.stride())
    assert window.data_ptr() % 16 == 0 and compressed.data_ptr() % 16 == 0, (window.data_ptr(), compressed.data_ptr())
    assert not packed_groups or (m == 1 and splits == 1 and h % packed_groups == 0), (m, splits, h, packed_groups)
    _sparse_attn_paged_splitk_kernel[(m * splits, b, triton.cdiv(h, BLOCK_H))](
        q,
        window,
        compressed,
        mid,
        lse,
        idx,
        counts,
        float(scale),
        h,
        idx.shape[-1],
        n_window,
        *q.stride(),
        *mid.stride(),
        *lse.stride(),
        *idx.stride(),
        *counts.stride(),
        D=d,
        ROW_BYTES=window.stride(0),
        BLOCK_H=BLOCK_H,
        BLOCK_T=BLOCK_T,
        HAS_COUNTS=True,
        NUM_SPLITS=splits,
        IS_PACKED=is_packed,
        win_cnt_ptr=window_counts,
        HAS_WINDOW_COUNTS=True,
        sink_ptr=sink,
        PACKED_HEAD_GROUPS=packed_groups,
        num_warps=8,
        num_stages=2,
    )


def context_attention_states(
    q, window, compressed, sink, idx, n_window, scale, counts, window_counts, groups, *, out=None, mid=None, mid_lse=None
):
    """This rank's partial attention of every query head over its own rows, as packed ``(O, LSE)`` states."""
    b, m, h, d = q.shape
    assert h % groups == 0, (h, groups)
    if out is None:
        splits = max(1, split_count(b, m, h, idx.shape[-1], q.device))
        mid = torch.empty((b, m, h, splits, d), device=q.device, dtype=torch.float32)
        mid_lse = torch.empty((b, m, h, splits), device=q.device, dtype=torch.float32)
        out = torch.empty((groups, b, m, h // groups, d + 1), device=q.device, dtype=torch.float32)
    if mid is None:
        _launch_attention_splits(
            q, window, compressed, idx, n_window, scale, counts, window_counts, out, out[..., -1], 1,
            packed_groups=groups, sink=sink,
        )
        return out
    splits = mid.shape[3]
    _launch_attention_splits(q, window, compressed, idx, n_window, scale, counts, window_counts, mid, mid_lse, splits)
    _merge_local_states[(b * m * h,)](mid, mid_lse, sink, out, b * m * (h // groups), h, d, splits, groups)
    return out


@triton.jit
def _merge_context_states(
    states,
    out,
    ROWS,
    D: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    context = tl.arange(0, BLOCK_S)
    d = tl.arange(0, D)
    base = (context * ROWS + row) * (D + 1)
    lse = tl.load(states + base + D, context < SIZE, other=-float("inf"))
    maximum = tl.max(lse, 0)
    weight = tl.where(lse == -float("inf"), 0.0, tl.exp(lse - maximum))
    partial = tl.load(states + base[:, None] + d[None, :], context[:, None] < SIZE, other=0.0)
    denominator = tl.sum(weight, 0)
    value = tl.sum(partial * weight[:, None], 0)
    tl.store(out + row * D + d, tl.where(denominator > 0, value / denominator, 0.0))


def merge_context_states(states, dtype):
    """Merge every rank's ``(O, LSE)`` for one head group, ``[size, b, m, heads, d + 1]`` -> ``[b, m, heads, d]``."""
    size, b, m, heads, width = states.shape
    assert states.is_contiguous(), states.stride()
    out = torch.empty((b, m, heads, width - 1), device=states.device, dtype=dtype)
    _merge_context_states[(b * m * heads,)](
        states, out, b * m * heads, width - 1, size, triton.next_power_of_2(size)
    )
    return out


@triton.jit
def _weight_context_states(
    states,
    lse,
    ROWS,
    D: tl.constexpr,
    RANK: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    context = tl.arange(0, BLOCK_S)
    every = tl.load(lse + context * ROWS + row, context < SIZE, other=-float("inf"))
    maximum = tl.max(every, 0)
    own = tl.load(lse + RANK * ROWS + row)
    weight = tl.where(own == -float("inf"), 0.0, tl.exp(own - maximum))
    d = tl.arange(0, D)
    partial = tl.load(states + row * (D + 1) + d)
    tl.store(states + row * (D + 1) + d, partial * weight)
    tl.store(states + row * (D + 1) + D, weight)


def weight_context_states(states, lse, rank):
    """Rewrite this rank's ``(O, LSE)`` records as ``(w * O, w)``, ``w = exp(LSE - max over ranks)``."""
    size, width = lse.shape[0], states.shape[-1]
    assert states.is_contiguous() and lse.is_contiguous() and lse.shape[1] * width == states.numel(), (
        states.shape, lse.shape
    )
    _weight_context_states[(lse.shape[1],)](
        states, lse, lse.shape[1], width - 1, rank, size, triton.next_power_of_2(size)
    )


@triton.jit
def _normalize_context_states(states, out, D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    value = tl.load(states + row * (D + 1) + d)
    weight = tl.load(states + row * (D + 1) + D)
    tl.store(out + row * D + d, tl.where(weight > 0, value / weight, 0.0))


def normalize_context_states(states, dtype):
    """``(sum of w * O, sum of w)`` records ``[b, m, heads, d + 1]`` -> the merged ``[b, m, heads, d]``."""
    *lead, width = states.shape
    assert states.is_contiguous(), states.stride()
    out = torch.empty((*lead, width - 1), device=states.device, dtype=dtype)
    _normalize_context_states[(states.numel() // width,)](states, out, width - 1)
    return out


__all__ = [
    "context_attention_states",
    "merge_context_states",
    "normalize_context_states",
    "partition_candidates",
    "store_shard",
    "weight_context_states",
]
