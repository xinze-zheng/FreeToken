"""The Lightning Indexer's top-k over indexer rows split by context (DCP)."""

from __future__ import annotations

import torch

from freetoken.distributed import ParallelGroup
from freetoken.kernel.triton.dsv4.indexer_context import indexer_local_logits, pack_indexer_candidates
from freetoken.kvcache.dsv4.row_format import RowFormat

PREFILL_QUERY_TILE = 256


def candidate_sort_keys(packets: torch.Tensor) -> torch.Tensor:
    """int64 keys ordering [..., 2] int32 (fp32 score bits, block) packets by score, then by lower block."""
    bits = packets[..., 0].to(torch.int64)
    bits = torch.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    blocks = packets[..., 1].to(torch.int64)
    keys = (ordered << 32) | (0xFFFFFFFF - blocks)
    return torch.where(blocks < 0, torch.iinfo(torch.int64).min, keys)


def select_context_indexer(
    q: torch.Tensor,
    weights: torch.Tensor,
    pool: torch.Tensor,
    full_snap: torch.Tensor,
    valid: torch.Tensor,
    n_stage: int,
    ratio: int,
    page_size: int,
    topk: int,
    offset: int,
    group: ParallelGroup,
    *,
    is_decode: bool,
    fmt: RowFormat | None = None,
) -> torch.Tensor:
    """The min(topk, n_stage) best blocks of each query over indexer rows split across group."""
    rank, size = group.rank, group.size
    rows = q.shape[0]
    count = min(topk, n_stage)
    output = torch.empty((rows, count), device=q.device, dtype=torch.int64)
    if count == 0:
        return output
    tile = rows if is_decode else PREFILL_QUERY_TILE
    for start in range(0, rows, tile):
        end = min(start + tile, rows)
        snap, live = full_snap[start:end], valid[start:end]
        scores = indexer_local_logits(
            q[start:end], weights[start:end], pool, snap, live, n_stage, ratio, page_size, rank, size,
            out_dtype=q.dtype if is_decode else torch.float32, fmt=fmt,
        )
        local_k = min(topk, scores.shape[-1])
        values, picks = scores.topk(local_k, dim=-1)
        packet = pack_indexer_candidates(values, picks, snap, live, scores.shape[-1], n_stage, ratio, page_size, rank, size)
        gathered = packet.new_empty((size * (end - start), local_k, 2))
        group.all_gather_into(gathered, packet)
        candidates = gathered.view(size, end - start, local_k, 2).transpose(0, 1).reshape(end - start, size * local_k, 2)
        best = candidate_sort_keys(candidates).topk(count, dim=-1).indices
        blocks = candidates[..., 1].gather(1, best).to(torch.int64)
        output[start:end] = torch.where(blocks < 0, -1, blocks + offset)
    return output


__all__ = ["PREFILL_QUERY_TILE", "candidate_sort_keys", "select_context_indexer"]
