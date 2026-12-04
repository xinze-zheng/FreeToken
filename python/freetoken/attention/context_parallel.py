"""Sparse latent attention over KV rows split by context (DCP), shared by the DSV4 and GLM-5.3 backends.

Decode: each rank all-gathers the TP-local query heads over its DCP ParallelGroup, attends all of them
over the rows it owns, and exchanges the partial ``(O, LSE)`` states to the ranks that own their heads,
which merge them by log-sum-exp (``kernel/triton/context_parallel.py``).

Prefill: a call's many queries share far fewer distinct rows than they have heads and states to exchange,
so every rank gathers the rows the call's candidate lists reference and runs the unsplit kernel on its
own heads (``gather_rows``). ``PREFILL_PATH`` picks per call; a short turn on a long history still exchanges.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from freetoken.distributed import ParallelGroup
from freetoken.kernel.triton.context_parallel import (
    context_attention_states,
    merge_context_states,
    normalize_context_states,
    partition_candidates,
    weight_context_states,
)
from freetoken.kernel.triton.dsv4.sparse_attn import sparse_attn_paged, split_count

PREFILL_PATH = "auto"
GATHER_BUDGET = 1 << 30
PLAN_TILE = 1 << 22


class RowGather(NamedTuple):
    local: tuple[torch.Tensor, ...]
    offsets: tuple[int, ...]
    width: int
    size: int
    candidates: tuple[torch.Tensor, ...]

    @property
    def rows(self) -> int:
        return self.size * self.width


def _query_tiles(ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if not ids.numel():
        return ()
    rows = ids.reshape(-1, ids.shape[-1]) if ids.dim() > 1 else ids.reshape(1, -1)
    return rows.split(max(1, PLAN_TILE // max(1, rows.shape[1])))


def plan_row_gather(candidates, rank: int, size: int) -> RowGather:
    """Plan the gather of the global rows candidates[t] reference (negative for none) from the tiers' shards."""
    local, offsets, tiers, width = [], [], [], 0
    for ids in candidates:
        parts = [torch.unique(t[t >= 0]) for t in _query_tiles(ids)] or [ids.new_empty(0)]
        rows = parts[0] if len(parts) == 1 else torch.unique(torch.cat(parts))
        owner = rows % size
        order = torch.argsort(owner, stable=True)
        counts = torch.bincount(owner, minlength=size)
        first = (torch.cumsum(counts, 0) - counts).to(rows.dtype)
        place = torch.empty_like(rows)
        place[order] = torch.arange(rows.numel(), device=rows.device, dtype=rows.dtype) - first[owner[order]]
        local.append(rows[owner == rank] // size)
        offsets.append(width)
        tiers.append((rows, place))
        width += int(counts.max()) if rows.numel() else 0
    remapped = []
    for ids, (rows, place), offset in zip(candidates, tiers, offsets):
        out = torch.full(ids.shape, -1, dtype=torch.int32, device=ids.device)
        if rows.numel():
            last = rows.numel() - 1
            done = 0
            dst = out.view(-1, ids.shape[-1]) if ids.dim() > 1 else out.view(1, -1)
            for t in _query_tiles(ids):
                at = torch.searchsorted(rows, t.clamp_min(0), out_int32=True).clamp_max_(last)
                row = (t % size) * width + offset + place[at]
                dst[done : done + t.shape[0]] = torch.where(t < 0, -1, row)
                done += t.shape[0]
        remapped.append(out)
    return RowGather(tuple(local), tuple(offsets), width, size, tuple(remapped))


def gather_rows(group: ParallelGroup, shards, plan: RowGather) -> torch.Tensor:
    """Every rank's packet of plan in rank order, [size * width, ...]: the buffer plan.candidates index."""
    first = shards[0]
    if any(s.shape[1:] != first.shape[1:] or s.dtype != first.dtype for s in shards):
        raise ValueError(f"one row gather needs one row shape and dtype, got {[(tuple(s.shape), s.dtype) for s in shards]}")
    packet = first.new_empty(plan.width, *first.shape[1:])
    for shard, local, offset in zip(shards, plan.local, plan.offsets):
        torch.index_select(shard, 0, local, out=packet[offset : offset + local.numel()])
    rows = first.new_empty(plan.rows, *first.shape[1:])
    if plan.width:
        group.all_gather_into(rows, packet)
    return rows


def exchanged_bytes(queries: int, heads: int, head_dim: int, query_bytes: int) -> int:
    """Bytes the exchange gathers for queries of a prefill call: every head's query, then its fp32 (O, LSE) state."""
    return queries * heads * (head_dim * query_bytes + (head_dim + 1) * 4)


def prefill_row_gather(group: ParallelGroup, shards, candidates, exchanged: int) -> RowGather | None:
    """The row gather a prefill call takes, or None to exchange (PREFILL_PATH)."""
    if PREFILL_PATH not in ("auto", "gather", "exchange"):
        raise ValueError(f"PREFILL_PATH is {PREFILL_PATH!r}, not 'auto', 'gather' or 'exchange'")
    if PREFILL_PATH == "exchange":
        return None
    plan = plan_row_gather(candidates, group.rank, group.size)
    gathered = plan.rows * shards[0].shape[1:].numel() * shards[0].element_size()
    if PREFILL_PATH == "auto" and gathered > min(exchanged, GATHER_BUDGET):
        return None
    return plan


def attend_gathered(
    q: torch.Tensor,
    window: torch.Tensor,
    compressed: torch.Tensor,
    sink: torch.Tensor,
    idx: torch.Tensor,
    n_window: int,
    scale: float,
    group: ParallelGroup,
    counts: torch.Tensor | None = None,
    plan: RowGather | None = None,
) -> torch.Tensor:
    """Prefill attention of this rank's heads over gathered packed rows via unsplit sparse_attn_paged."""
    rank, size = group.rank, group.size
    local_h = q.shape[2]
    if sink.numel() != local_h * size:
        raise ValueError(f"context-parallel attention needs the sinks of all {local_h * size} heads, got {sink.numel()}")
    if plan is None:
        plan = plan_row_gather((idx[..., :n_window], idx[..., n_window:]), rank, size)
    rows = gather_rows(group, (window, compressed), plan)
    local_sink = sink[rank * local_h : (rank + 1) * local_h]
    return sparse_attn_paged(q, rows, rows, local_sink, torch.cat(plan.candidates, -1), n_window, scale, cmp_counts=counts)


class ContextQuery(NamedTuple):
    gathered: torch.Tensor
    source: torch.Tensor
    work: Any
    group: ParallelGroup


def begin_context_query(q: torch.Tensor, group: ParallelGroup) -> ContextQuery:
    """Start a decode step's query all-gather early, so it overlaps compressor/indexer work."""
    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"an early query all-gather is for decode, one query per request, not q of {tuple(q.shape)}")
    source = q.permute(2, 0, 1, 3).contiguous()
    gathered = q.new_empty((source.shape[0] * group.size, *source.shape[1:]))
    work = group.all_gather_into(gathered, source, async_op=True)
    return ContextQuery(gathered, source, work, group)


class DecodeWorkspace(NamedTuple):
    gathered: torch.Tensor
    send: torch.Tensor
    received: torch.Tensor
    lse: torch.Tensor | None
    mid: torch.Tensor | None
    mid_lse: torch.Tensor | None


def allocate_decode_workspace(q: torch.Tensor, size: int, splits: int) -> DecodeWorkspace:
    """One decode attention's buffers in two allocations, aliased along stream order."""
    b, m, local_h, d = q.shape
    assert m == 1 and size > 1 and splits >= 1 and q.element_size() <= 4, (q.shape, q.dtype, size, splits)
    h = local_h * size
    state_shape = (size, b, 1, local_h, d + 1)
    state_elements = b * h * (d + 1)
    send = torch.empty(state_shape, device=q.device, dtype=torch.float32)
    scratch = torch.empty(state_elements * splits, device=q.device, dtype=torch.float32)
    query_storage = send if splits > 1 else scratch
    gathered = query_storage.view(q.dtype).reshape(-1)[: b * h * d].view(h, b, 1, d)
    lse = None
    if size == 2:
        received = scratch[:state_elements].view(state_shape)
    else:
        chunk = state_elements // size
        assert chunk + size * b * h <= scratch.numel(), (size, d)
        received = scratch[:chunk].view(state_shape[1:])
        lse = scratch[chunk : chunk + size * b * h].view(size, b * h)
    mid = mid_lse = None
    if splits > 1:
        mid_elements = b * h * splits * d
        mid = scratch[:mid_elements].view(b, 1, h, splits, d)
        mid_lse = scratch[mid_elements:].view(b, 1, h, splits)
    return DecodeWorkspace(gathered, send, received, lse, mid, mid_lse)


def exchange_context_states(
    group: ParallelGroup, received: torch.Tensor, send: torch.Tensor, lse: torch.Tensor | None = None
) -> None:
    """Move partial fp32 (O, LSE) attention states to the ranks that own their query heads.

    Built purely from all-gather and reduce-scatter (no point-to-point all-to-all, which hangs
    inside CUDA graphs when graph batch sizes alternate):
    - 2 ranks: all-gather peer-destined chunk + local copy (received is send-shaped).
    - >2 ranks: all-gather LSE, weight in place, reduce-scatter (received is chunk-shaped).
    """
    rank, size = group.rank, group.size
    if size == 2:
        group.all_gather_into(received.flatten(0, 1), send[1 - rank])
        received[rank].copy_(send[rank])
        return
    if lse is None:
        lse = send.new_empty(size, send[..., -1].numel())
    lse[rank].view(send.shape[:-1]).copy_(send[..., -1])
    group.all_gather_into(lse, lse[rank])
    weight_context_states(send, lse, rank)
    group.reduce_scatter_into(received, send.flatten(0, 1))


def attend_context_parallel(
    q: torch.Tensor,
    window: torch.Tensor,
    compressed: torch.Tensor,
    sink: torch.Tensor,
    idx: torch.Tensor,
    n_window: int,
    scale: float,
    group: ParallelGroup,
    counts: torch.Tensor | None = None,
    *,
    is_decode: bool = False,
    query_exchange: ContextQuery | None = None,
) -> torch.Tensor:
    """Attention of this rank's TP-local query heads over every rank's rows."""
    rank, size = group.rank, group.size
    b, m, local_h, d = q.shape
    if sink.numel() != local_h * size:
        raise ValueError(f"context-parallel attention needs the sinks of all {local_h * size} heads, got {sink.numel()}")
    if query_exchange is not None and not is_decode:
        raise ValueError("an early query all-gather is only valid for decode")
    if is_decode:
        splits = max(1, split_count(b, m, local_h * size, idx.shape[-1], q.device))
        workspace = allocate_decode_workspace(q, size, splits)
        gathered = workspace.gathered
        if query_exchange is None:
            group.all_gather_into(gathered, q.permute(2, 0, 1, 3).contiguous())
        else:
            gathered = query_exchange.gathered
            if (
                query_exchange.group is not group
                or gathered.shape != workspace.gathered.shape
                or gathered.dtype != q.dtype
                or gathered.device != q.device
            ):
                raise ValueError("the early query all-gather does not match this attention call")
            if query_exchange.work is not None:
                query_exchange.work.wait()
        local_idx, local_counts, window_counts, local_sink = _local_candidates(idx, n_window, counts, sink, rank, size)
        send = context_attention_states(
            gathered.permute(1, 2, 0, 3), window, compressed, local_sink, local_idx, n_window, scale,
            local_counts, window_counts, size, out=workspace.send, mid=workspace.mid, mid_lse=workspace.mid_lse,
        )
        received, lse = workspace.received, workspace.lse
    else:
        source = q.permute(2, 0, 1, 3).contiguous()
        gathered = q.new_empty((source.shape[0] * size, *source.shape[1:]))
        group.all_gather_into(gathered, source)
        local_idx, local_counts, window_counts, local_sink = _local_candidates(idx, n_window, counts, sink, rank, size)
        send = context_attention_states(
            gathered.permute(1, 2, 0, 3), window, compressed, local_sink, local_idx, n_window, scale,
            local_counts, window_counts, size,
        )
        received = torch.empty_like(send) if size == 2 else torch.empty_like(send[0])
        lse = None
    return exchange_states(group, send, received, lse, q.dtype)


def _local_candidates(idx, n_window, counts, sink, rank, size):
    local_idx, local_counts, window_counts = partition_candidates(idx, n_window, rank, size, counts)
    local_sink = sink.float() if rank == 0 else torch.full_like(sink, -float("inf"), dtype=torch.float32)
    return local_idx, local_counts, window_counts, local_sink


def exchange_states(
    group: ParallelGroup, send: torch.Tensor, received: torch.Tensor, lse: torch.Tensor | None, dtype: torch.dtype
) -> torch.Tensor:
    """Exchange packed states across group and merge into this rank's output."""
    exchange_context_states(group, received, send, lse)
    if group.size == 2:
        return merge_context_states(received, dtype)
    return normalize_context_states(received, dtype)


__all__ = [
    "GATHER_BUDGET", "PLAN_TILE", "PREFILL_PATH", "ContextQuery", "DecodeWorkspace", "RowGather", "allocate_decode_workspace",
    "attend_context_parallel", "attend_gathered", "begin_context_query", "exchange_context_states", "exchange_states",
    "exchanged_bytes", "gather_rows", "plan_row_gather", "prefill_row_gather",
]
