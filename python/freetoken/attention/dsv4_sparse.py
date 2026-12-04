"""DeepSeek-V4-Flash sparse-attention backend.

DSV4's attention is bespoke (MLA sliding window + learned KV compression + Lightning
Indexer), so it does not share the generic paged kernels. It does follow the same backend
contract as every other model: the backend owns the per-forward KV ADDRESSING, allocates the
CUDA-graph input buffers, and stages them before a replay -- the model computes projections
and the compressor/indexer picks, and asks the backend to resolve them into pool slots.

The addressing DSV4 needs is a whole-history full-loc row per request:

* the window tier is a 128-entry ring, so a decode query's window candidates are
  ``translate(full_loc[pos - (pos - j) % win])`` for j in [0, win);
* the compressed tiers are addressed by BLOCK index, so block ``b`` lives at compressed row
  ``full_loc(b * ratio) // ratio``.

Both read positions anywhere in the request's history, so the backend keeps a per-batch
SNAPSHOT of those rows (``DSV4AttnMetadata.full_snap``) instead of letting the captured kernels
walk the live page table: the next batch's ``allocate_paged`` mutates that table while the
current graph is still replaying. This is the same shape as the generic backend's
``_point_to_capture`` (which copies its ragged ``indices`` into the captured buffer) and as
sglang's ``DSV4AttnMetadata.copy_()``, which copies ``page_table`` into the captured metadata.

The snapshot's width comes from ``init_capture_graph``'s ``max_seq_len``: the engine's live
ceiling min(model max, KV token budget), rounded up to the page table's 32-column alignment.
The decode staging grids are sized off that same width, so no static grid can address a column
the snapshot lacks, and the only columns either has beyond the scheduler's admission bound are
the <= 31 alignment ones -- permanently -1, hence masked in the kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Tuple

import torch
from freetoken.core import Batch, get_global_ctx

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata
from .dsv4_compress import CompressorBackendMixin
from .dsv4_indexer import IndexerBackendMixin

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup
    from freetoken.models import ModelConfig

_CONTEXT_PREFILL_BYTES = 256 << 20
INDEXER_PREFILL_TILE = 1 << 25


@dataclass
class DSV4AttnMetadata(BaseAttnMetadata):
    """Per-forward DSV4 addressing.

    ``last_indices`` is the generic contract (the LM head picks each request's final row).
    A prefill batch carries ``segments`` -- one ``(offset, extend_len, table_idx, start_pos)``
    per request, tiling the flat token stream -- so the model reads addressing off the
    metadata, never off ``Req``. ``full_snap`` is decode-only and None on a prefill batch,
    where the model addresses the live slot maps directly -- no captured graph is in flight,
    so there is nothing to race.
    """

    last_indices: torch.Tensor
    # Prefill only: per-request (offset, extend_len, table_idx, start_pos) tiling [0, T).
    segments: List[Tuple[int, int, int, int]] | None = None
    full_snap: torch.Tensor | None = None  # [B, stage_width] int64 whole-history full locs
    # Eager decode defers the snapshot: a graph-eligible batch has its metadata replaced by
    # prepare_for_replay before anything reads it, so taking it here would be pure waste on the
    # hot path. ``full_snapshot`` materializes it from these rows on first use.
    table_rows: torch.Tensor | None = None
    # The backend's cached arange(window_size) (address-stable across the capture's life).
    window_ar: torch.Tensor | None = None

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]

    @property
    def stage_width(self) -> int:
        """Static width of the compressed-candidate staging grids. A capture bakes it, so it
        must cover every position a replay can reach -- which is exactly the snapshot's width,
        since that is the buffer those grids gather from."""
        assert self.full_snap is not None, "stage_width is capture/replay-only"
        return self.full_snap.shape[1]

    def full_snapshot(self) -> torch.Tensor:
        """This decode batch's whole-history full locs (the buffer every decode gather reads).

        Under a replay this is the captured buffer, already staged. Eager, it is materialized
        here on first use -- a copy, so the next batch's allocate_paged cannot move the rows
        this forward reads.
        """
        if self.full_snap is None:
            assert self.table_rows is not None, "snapshot is decode-only"
            pool = get_global_ctx().kv_cache
            self.full_snap = pool.full_loc_map.index_select(0, self.table_rows).to(torch.int64)
        return self.full_snap

    def window_ctx(
        self, pos: torch.Tensor, rows: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer-INVARIANT 128-ring context for a decode step: ``(window_slots,
        prev_window_slots, window_slots_topk)``. The model resolves it ONCE per forward and
        threads it into every layer.

        Computed FRESH on every call -- NEVER cached on the metadata. Under CUDA-graph capture
        the GraphRunner runs a warm forward and then the captured forward on the SAME batch and
        metadata; a cached tensor would leave these gathers out of the captured graph, freezing
        every replay at the capture-time ring slots (-1 fills included -> the window store
        drops its writes on the first real step). Reads the snapshot rather than the live map, so a
        concurrent allocate_paged cannot redirect an in-flight replay; runs inside the captured
        graph (its inputs -- the snapshot and ``positions`` -- are graph buffers), which is why
        it takes ``pos`` instead of reading it off the batch.
        """
        snap = self.full_snapshot()
        translate = get_global_ctx().kv_cache.translate_full_to_window
        bs = pos.shape[0]
        j = self.window_ar
        assert j is not None, "window_ctx is decode-only"
        win = j.shape[0]
        window_slots = translate(snap[rows, pos])
        prev_window_slots = translate(snap[rows, (pos - 1).clamp_min(0)])
        # Ring slot j holds the latest position p <= pos with p % win == j, i.e.
        # p = pos - ((pos - j) % win); p < 0 (early decode) is masked to -1.
        p = pos[:, None] - ((pos[:, None] - j[None, :]) % win)
        ws = translate(snap[rows[:, None], p.clamp(min=0)])
        ring = torch.where(p >= 0, ws, torch.full_like(ws, -1))
        window_slots_topk = torch.where(
            j[None, :] <= pos[:, None], ring, torch.full_like(ring, -1)
        ).view(bs, 1, win)
        return window_slots, prev_window_slots, window_slots_topk


@dataclass
class DSV4CaptureData:
    """CUDA-graph input buffers. Addresses must stay stable for the life of the capture, so
    these are allocated once per capture generation and only ever overwritten in place."""

    full_snap: torch.Tensor
    last_indices: torch.Tensor

    @classmethod
    def create(cls, max_bs: int, width: int, device: torch.device) -> DSV4CaptureData:
        return cls(
            # -1 is the "no such position" sentinel: the window translate maps it to -1 (which
            # the sparse kernel masks) and the compressed row arithmetic floors below zero.
            full_snap=torch.full((max_bs, width), -1, dtype=torch.int64, device=device),
            last_indices=torch.arange(max_bs, dtype=torch.int32, device=device),
        )


class DSV4SparseAttnBackend(BaseAttnBackend, CompressorBackendMixin, IndexerBackendMixin):
    def __init__(self, config: ModelConfig, context: ParallelGroup | None = None):
        rows = get_global_ctx().kv_cache.row_split
        if rows != (context.info if context is not None else None):
            raise ValueError(f"the KV pool splits its rows over {rows}, the attention over {context}")
        self.context = context
        self.config = config
        self.device = get_global_ctx().kv_cache.device
        self.window_size = config.dsv4_args.window_size
        self.capture: DSV4CaptureData | None = None
        self.capture_bs: List[int] = []
        self.max_graph_bs = 0
        self._window_ar = torch.arange(self.window_size, device=self.device)

    # Read the pool live: a runtime rebuild swaps it with no backend rebind (same reason the
    # model reads its buffers off ctx.kv_cache per access).
    @property
    def pool(self):
        return get_global_ctx().kv_cache

    # ----- generic contract -------------------------------------------------------------
    def forward(self, q, k, v, layer_id, batch, attn_spec: AttentionSpec | None = None):
        raise NotImplementedError(
            "DeepSeek-V4 attention is driven per-tier from the model module; use "
            "DSV4SparseAttnBackend.attend()."
        )

    def prepare_metadata(self, batch: Batch) -> None:
        last = torch.tensor(
            [r.extend_len for r in batch.padded_reqs], dtype=torch.int32, device=self.device
        ).cumsum_(0) - 1
        if not batch.is_decode:
            # Segments tile the flat token stream per request: (offset, extend_len, table_idx,
            # start_pos). Built host-side here (the scheduler stream under overlap) from the
            # same Req counters every backend's prepare_metadata reads, so the model's forward
            # takes its addressing off the metadata, never off Req.
            segments = []
            off = 0
            for r in batch.reqs:
                segments.append((off, r.extend_len, r.table_idx, r.cached_len))
                off += r.extend_len
            batch.attn_metadata = DSV4AttnMetadata(last_indices=last, segments=segments)
            return
        # Decode: carry the rows, not the snapshot. A graph-eligible batch gets its metadata
        # replaced by prepare_for_replay (into the captured buffer) before any read, so taking
        # the snapshot here would be a full-width gather thrown away on every replay. The eager
        # path materializes it lazily in ``full_snapshot()``, still inside this batch's forward.
        batch.attn_metadata = DSV4AttnMetadata(
            last_indices=last, table_rows=self._table_rows(batch), window_ar=self._window_ar
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        if rows_per_req != 1:
            raise NotImplementedError("dsv4_sparse captures decode graphs only")
        assert self.capture is None, "Capture already initialized."
        self.max_graph_bs = max(bs_list)
        self.capture = DSV4CaptureData.create(self.max_graph_bs, max_seq_len, self.device)
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        # The capture batch is all dummy rows; stage them so the captured gather reads the
        # reserved page-0 slots instead of the -1 fill.
        bs = batch.size
        rows = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._point_to_capture(batch, bs, rows)

    def prepare_for_replay(self, batch: Batch) -> None:
        self._point_to_capture(batch, batch.padded_size, self._table_rows(batch))

    # ----- DSV4 addressing vocabulary ---------------------------------------------------
    def snapshot(self) -> torch.Tensor:
        """The current decode batch's snapshot (see ``DSV4AttnMetadata.full_snapshot``);
        internal vocabulary for the compressor/indexer mixins."""
        md = get_global_ctx().batch.attn_metadata
        assert isinstance(md, DSV4AttnMetadata)
        return md.full_snapshot()

    def window_slots_of(self, ti: int, lo: int, hi: int) -> torch.Tensor:
        """Window slots for a prefill/extend range, off the request's LIVE full locs (positions
        that have slid out of the window translate to -1)."""
        return self.pool.translate_full_to_window(self.pool.full_loc_map[ti, lo:hi])

    def win_cols_to_global(self, win_cols: torch.Tensor, slot_lut: torch.Tensor) -> torch.Tensor:
        """Per-query window columns (or -1) -> GLOBAL window-pool slots via ``slot_lut``."""
        g = slot_lut[win_cols.clamp_min(0)]
        return torch.where(win_cols < 0, torch.full_like(g, -1), g)

    def blocks_to_global(
        self, blocks: torch.Tensor, ratio: int, ti: int | None = None,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compressed BLOCK indices (or -1) -> GLOBAL compressed rows: block b lives at
        ``full_loc(b * ratio) // ratio``. Prefill passes ``ti`` (the live map); decode passes
        ``rows`` (the snapshot)."""
        safe = blocks.clamp_min(0)
        if rows is None:
            assert ti is not None
            full_at = self.pool.full_loc_map[ti, safe * ratio]
        else:
            full_at = self.snapshot()[rows[:, None, None], safe * ratio]
        g = self.pool.cmp_rows(full_at, ratio)
        return torch.where(blocks < 0, torch.full_like(g, -1), g)

    def store_window(self, kv: torch.Tensor, layer_id: int, window_slots: torch.Tensor) -> None:
        self.pool.store_window(kv, layer_id, window_slots)

    def begin_context_query(self, q: torch.Tensor):
        """Start a decode step's query all-gather when the rows split by context, so it overlaps the
        compressor and indexer work before ``attend`` waits on it; None otherwise."""
        if self.context is None:
            return None
        from .context_parallel import begin_context_query

        return begin_context_query(q, self.context)

    def attend(
        self, q: torch.Tensor, layer_id: int, topk_idxs: torch.Tensor, n_window: int,
        attn_sink: torch.Tensor, softmax_scale: float,
        cmp_counts: torch.Tensor | None = None, has_compression: bool = True,
        query_exchange=None,
    ) -> torch.Tensor:
        """Paged sparse MLA attention over ``[window | compressed]`` global slots.

        ``cmp_counts`` bounds the compressed half per query from DEVICE memory, so a captured
        graph's work tracks the live position instead of the staged width.
        """
        from freetoken.kernel.triton.dsv4.sparse_attn import sparse_attn_paged

        pool = self.pool
        # ratio-0 layers have no compressed pool; the kernel never reads it there (n_window ==
        # topk), so alias the window pool to keep the two-pool shape assert happy.
        cmp = pool.cmp_pool[layer_id] if has_compression else pool.window_pool[layer_id]
        if self.context is not None:
            return self._attend_context(
                q, pool.window_pool[layer_id], cmp, attn_sink, topk_idxs.int(), n_window, softmax_scale,
                cmp_counts, query_exchange,
            )
        return sparse_attn_paged(
            q, pool.window_pool[layer_id], cmp, attn_sink,
            topk_idxs.int(), n_window, softmax_scale, cmp_counts=cmp_counts,
        )

    def _attend_context(self, q, window, cmp, sink, idx, n_window, scale, counts, query_exchange):
        from .context_parallel import attend_context_parallel, attend_gathered, exchanged_bytes, prefill_row_gather

        b, m, local_h, d = q.shape
        if m == 1:  # decode (and a one-token prefill): the graph-safe workspace path
            return attend_context_parallel(
                q, window, cmp, sink, idx, n_window, scale, self.context, counts,
                is_decode=True, query_exchange=query_exchange,
            )
        heads = local_h * self.context.size
        plan = prefill_row_gather(
            self.context, (window, cmp), (idx[..., :n_window], idx[..., n_window:]),
            exchanged_bytes(b * m, heads, d, q.element_size()),
        )
        if plan is not None:
            return attend_gathered(q, window, cmp, sink, idx, n_window, scale, self.context, counts, plan)
        per_query = b * (heads * (d * q.element_size() + 3 * (d + 1) * 4) + 2 * idx.shape[-1] * 4)
        step = max(1, _CONTEXT_PREFILL_BYTES // per_query)
        out = q.new_empty(b, m, local_h, d)
        for s0 in range(0, m, step):
            s1 = min(m, s0 + step)
            out[:, s0:s1] = attend_context_parallel(
                q[:, s0:s1], window, cmp, sink, idx[:, s0:s1], n_window, scale, self.context,
                None if counts is None else counts[:, s0:s1],
            )
        return out

    # ----- Lightning-Indexer selection --------------------------------------------------
    def indexer_prefill(
        self, q: torch.Tensor, weights: torch.Tensor, *, ti: int, layer_id: int, start_pos: int,
        ratio: int, topk: int, offset: int,
    ) -> torch.Tensor:
        """Causal top-k blocks ``[bsz, seqlen, k]`` of a prefill/extend range."""
        bsz, seqlen, heads, dim = q.shape
        n_blocks = (start_pos + seqlen) // ratio
        if self.context is None:
            keys = self.indexer_keys(ti, n_blocks, ratio, layer_id, bsz)
        else:
            from freetoken.kernel.triton.dsv4.pack import unpack_rows
            from .context_parallel import GATHER_BUDGET, gather_rows, prefill_row_gather

            pool = self.compress_pool(layer_id, "idx")
            rows = self.compress_rows_of(ti, torch.arange(0, n_blocks * ratio, ratio, device=self.device), ratio)
            plan = prefill_row_gather(self.context, (pool,), (rows,), GATHER_BUDGET)
            if plan is None:
                from .indexer_context_parallel import select_context_indexer

                live = ((start_pos + torch.arange(1, seqlen + 1, device=q.device)) // ratio).repeat(bsz)
                snap = self.pool.full_loc_map[ti].unsqueeze(0).expand(bsz * seqlen, -1)
                picks = select_context_indexer(
                    q.reshape(-1, heads, dim), weights.reshape(-1, heads), pool, snap, live,
                    n_blocks, ratio, self.pool.P, topk, offset, self.context, is_decode=False,
                    fmt=self.pool.idx_fmt,
                )
                return picks.view(bsz, seqlen, -1)
            gathered = gather_rows(self.context, (pool,), plan)
            keys = unpack_rows(gathered, self.pool.idx_fmt, self.pool.index_head_dim, plan.candidates[0])
            keys = keys.unsqueeze(0).expand(bsz, -1, -1)
        step = max(1, INDEXER_PREFILL_TILE // max(1, bsz * keys.shape[1]))
        picks = []
        for s0 in range(0, max(seqlen, 1), step):
            s1 = min(seqlen, s0 + step)
            scores = self.indexer_prefill_logits(q[:, s0:s1], keys, weights[:, s0:s1])
            picks.append(self.indexer_select_prefill(
                scores, start_pos=start_pos + s0, seqlen=s1 - s0, ratio=ratio, topk=topk, offset=offset,
            ))
            del scores
        return picks[0] if len(picks) == 1 else torch.cat(picks, dim=1)

    def indexer_decode(
        self, q: torch.Tensor, weights: torch.Tensor, valid: torch.Tensor, n_stage: int, ratio: int,
        layer_id: int, *, topk: int, offset: int,
    ) -> torch.Tensor:
        """Top-k blocks ``[B, 1, k]`` of a decode step, off the decode snapshot."""
        if self.context is None:
            scores = self.indexer_decode_scores(q, weights, valid, n_stage, ratio, layer_id)
            return self.indexer_select_decode(
                scores.view(q.shape[0], 1, n_stage), valid=valid, topk=topk, offset=offset,
            )
        from .indexer_context_parallel import select_context_indexer

        picks = select_context_indexer(
            q, weights, self.compress_pool(layer_id, "idx"), self.snapshot(), valid, n_stage, ratio,
            self.pool.P, topk, offset, self.context, is_decode=True, fmt=self.pool.idx_fmt,
        )
        return picks.unsqueeze(1)

    # ----- internals --------------------------------------------------------------------
    def _table_rows(self, batch: Batch) -> torch.Tensor:
        assert batch.active_table_idx is not None, "decode batch is missing its page-table rows"
        return batch.active_table_idx.to(torch.int64)

    def _point_to_capture(self, batch: Batch, bs: int, rows_ti: torch.Tensor) -> None:
        """Stage this batch's rows into the captured snapshot, then hand the model a view of it.

        On replay this runs on the engine stream immediately before ``graph.replay()``, so the
        copy is ordered against both the replay that reads it and the next batch's allocation.
        """
        assert self.capture is not None and bs <= self.max_graph_bs
        cap = self.capture
        src = self.pool.full_loc_map.index_select(0, rows_ti)
        w = min(src.shape[1], cap.full_snap.shape[1])
        cap.full_snap[:bs, :w].copy_(src[:bs, :w])
        batch.attn_metadata = DSV4AttnMetadata(
            last_indices=cap.last_indices[:bs], full_snap=cap.full_snap[:bs],
            window_ar=self._window_ar,
        )


__all__ = ["DSV4SparseAttnBackend", "DSV4AttnMetadata"]
