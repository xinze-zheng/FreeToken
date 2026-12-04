"""Context-parallel (DCP) sparse attention, indexer, and DeepSeek-V4 layer stack over ParallelGroup.

Covers both bf16 latent rows (GLM-5.3) and packed uint8 rows (DeepSeek-V4 FP8_E8M0_B64_ROPE / FP4_E8M0_B32),
using ParallelGroup + ParallelState + shard_weights with zero ContextGroup or multi.py.
"""

from __future__ import annotations

import importlib
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from freetoken.distributed import (
    DistributedImpl,
    ParallelGroup,
    ParallelState,
    TorchDistributedImpl,
    destroy_parallel_state,
    parallel_state,
    set_parallel_state,
    shard_weights,
)
from freetoken.kvcache.dsv4.row_format import FP4_E8M0_B32, FP8_E8M0_B64_ROPE

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SIZES = [pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")) for n in (2, 4, 8)]

# D=128 supports both bf16 and packed FP8_E8M0_B64_ROPE (64 nope + 64 rope)
D, HEADS, NW, NC, B = 128, 16, 32, 257, 2
CASES = [
    (1, 257, True, "all"),
    (1, 7, True, "all"),
    (1, 0, True, "all"),
    (1, 257, True, "skewed"),
    (1, 257, True, "nosink"),
    (1, 257, False, "all"),
    (3, 257, False, "all"),
    (3, 257, False, "nocounts"),
    (3, 257, False, "skewed"),
    (3, 257, False, "nosink"),
]


def _case(device, m, live, layout, size, seed=81):
    g = torch.Generator(device=device).manual_seed(seed)
    win = torch.randn(NW, D, device=device, dtype=torch.bfloat16, generator=g)
    cmp = torch.randn(NC, D, device=device, dtype=torch.bfloat16, generator=g)
    sink = torch.randn(HEADS, device=device, generator=g)
    q = torch.randn(B, m, HEADS, D, device=device, dtype=torch.bfloat16, generator=g)
    idx = torch.cat((torch.arange(NW), torch.arange(live))).to(device, torch.int32).expand(B, m, -1).contiguous()
    idx[0] = -1
    if layout == "skewed":
        slots = torch.arange(live, device=device, dtype=torch.int32)
        idx[1, :, :NW] = -1
        idx[1, :, NW:] = torch.where(slots % size == 1, slots, -1)
        cmp[1] *= 6
    if layout == "nosink":
        sink.fill_(-float("inf"))
    counts = None if layout == "nocounts" else torch.full((B, m), live, device=device, dtype=torch.int32)
    return q, win, cmp, sink, idx, counts


def _reference(q, win, cmp, sink, idx, counts, scale):
    col = torch.arange(idx.shape[-1], device=idx.device)
    live = idx >= 0
    if counts is not None:
        live &= col < NW + counts[..., None]
    is_win = (col < NW)[:, None]
    kv = torch.where(is_win, win[idx.clamp(0, len(win) - 1)], cmp[idx.clamp(0, len(cmp) - 1)]).float()
    scores = torch.einsum("bmhd,bmnd->bmhn", q.float(), kv) * scale
    scores = scores.masked_fill(~live[:, :, None], -float("inf"))
    logits = torch.cat((scores, sink.float().view(1, 1, -1, 1).expand(*scores.shape[:3], 1)), -1)
    p = (logits - logits.amax(-1, keepdim=True).clamp(min=-1e30)).exp()
    denom = p.sum(-1, keepdim=True)
    out = torch.einsum("bmhn,bmnd->bmhd", p[..., :-1], kv) / denom.clamp(min=1e-30)
    return torch.where(denom > 0, out, 0.0)


def _attend(group: ParallelGroup, case, is_decode, overlap, path="exchange", packed=True):
    from freetoken.attention.context_parallel import attend_context_parallel, attend_gathered, begin_context_query
    from freetoken.kernel.triton.context_parallel import store_shard
    from freetoken.kernel.triton.dsv4.pack import pack_rows, quant_roundtrip
    from freetoken.kernel.triton.dsv4.sparse_attn import sparse_attn_paged

    rank, size = group.rank, group.size
    q, win_bf16, cmp_bf16, sink, idx, counts = case
    if packed:
        win_full = pack_rows(win_bf16, FP8_E8M0_B64_ROPE)
        cmp_full = pack_rows(cmp_bf16, FP8_E8M0_B64_ROPE)
        win_ref = quant_roundtrip(win_bf16, FP8_E8M0_B64_ROPE)
        cmp_ref = quant_roundtrip(cmp_bf16, FP8_E8M0_B64_ROPE)
    else:
        win_full, cmp_full = win_bf16, cmp_bf16
        win_ref, cmp_ref = win_bf16, cmp_bf16
    shards = []
    for rows in (win_full, cmp_full):
        shard = torch.zeros(-(-len(rows) // size), rows.shape[1], device=rows.device, dtype=rows.dtype)
        store_shard(shard, torch.arange(len(rows), device=rows.device), rows, rank, size)
        owned = rows[rank::size]
        assert torch.equal(shard[: len(owned)], owned) and not shard[len(owned) :].any()
        shards.append(shard)
    local_h = HEADS // size
    local_q = q[:, :, rank * local_h : (rank + 1) * local_h].contiguous()

    def forward():
        if path == "gather":
            return attend_gathered(local_q, *shards, sink, idx, NW, D**-0.5, group, counts)
        exchange = begin_context_query(local_q, group) if overlap else None
        return attend_context_parallel(
            local_q, *shards, sink, idx, NW, D**-0.5, group, counts, is_decode=is_decode, query_exchange=exchange
        )

    def expected():
        heads = slice(rank * local_h, (rank + 1) * local_h)
        if path == "gather":
            return sparse_attn_paged(local_q, win_full, cmp_full, sink[heads], idx, NW, D**-0.5, cmp_counts=counts)
        return _reference(q, win_ref, cmp_ref, sink, idx, counts, D**-0.5)[:, :, heads]

    return local_q, q, forward, expected


class _Done:
    def wait(self):
        pass


@dataclass
class _ThreadImpl(DistributedImpl):
    ranks: _ThreadRanks
    rank: int

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        x.copy_(sum(self.ranks._meet(self.rank, x)))
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.ranks._meet(self.rank, x), dim=0)

    def all_gather_into(self, out: torch.Tensor, x: torch.Tensor, *, async_op: bool = False):
        out.copy_(torch.stack(self.ranks._meet(self.rank, x)).view_as(out))
        return _Done() if async_op else None

    def reduce_scatter_into(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        out.copy_(sum(t.view(self.ranks.size, -1)[self.rank] for t in self.ranks._meet(self.rank, x)).view_as(out))
        return out


class _ThreadRanks:
    """size ranks as threads of this process bound to ParallelGroup via _ThreadImpl (no dist monkeypatching)."""

    def __init__(self, size: int):
        self.size, self.slots = size, [None] * size
        self.barrier = threading.Barrier(size, timeout=120)
        self.lock = threading.Lock()
        self.local = threading.local()

    def _wait(self):
        self.lock.release()
        try:
            self.barrier.wait()
        finally:
            self.lock.acquire()

    def _meet(self, rank: int, x: torch.Tensor):
        self.slots[rank] = x.clone()
        self._wait()
        inputs = list(self.slots)
        self._wait()
        return inputs

    def run(self, fn):
        results, errors = [None] * self.size, []

        def body(rank: int):
            self.local.rank = rank
            group = ParallelGroup(rank, self.size, impl=_ThreadImpl(self, rank))
            try:
                with self.lock:
                    results[rank] = fn(group)
            except BaseException as e:
                errors.append(e)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(self.size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


@cuda
@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("path, packed", [("exchange", True), ("exchange", False), ("gather", True)])
def test_context_split_attention_matches_dense(size, path, packed):
    for m, live, is_decode, layout in CASES:
        if is_decode and path == "gather":
            continue
        for overlap in (False, True) if is_decode else (False,):
            case = _case(torch.device("cuda"), m, live, layout, size)

            def rank_fn(group, case=case, is_decode=is_decode, overlap=overlap):
                _, _, forward, expected = _attend(group, case, is_decode, overlap, path, packed=packed)
                return forward().float(), expected().float()

            tol = 0 if path == "gather" else 3e-2
            for rank, (got, want) in enumerate(_ThreadRanks(size).run(rank_fn)):
                torch.testing.assert_close(
                    got, want, atol=tol, rtol=tol, equal_nan=path == "gather",
                    msg=lambda s: f"rank {rank}, {(m, live, is_decode, layout, packed)}: {s}",
                )


@cuda
@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("tile", [1 << 22, 7])
def test_row_gather_matches_direct_indexing(monkeypatch, size, tile):
    from freetoken.attention import context_parallel
    from freetoken.attention.context_parallel import gather_rows, plan_row_gather

    monkeypatch.setattr(context_parallel, "PLAN_TILE", tile)
    g = torch.Generator().manual_seed(3)
    tiers = [torch.randn(n, D, generator=g).to("cuda", torch.bfloat16) for n in (37, 301, 5)]
    skewed = torch.randint(0, 301 // size, (3, 40), generator=g) * size + 1
    calls = [
        (
            torch.randint(-1, 37, (2, 5, 9), generator=g),
            torch.where(torch.rand(3, 40, generator=g) < 0.8, skewed, torch.randint(-1, 301, (3, 40), generator=g)),
            torch.empty(4, 0, dtype=torch.int64),
        ),
        tuple(torch.full((2, 3), -1) for _ in tiers),
    ]
    for candidates in calls:
        candidates = [c.to("cuda", torch.int32) for c in candidates]

        def rank_fn(group, candidates=candidates):
            rank = group.rank
            shards = []
            for rows in tiers:
                shard = torch.zeros(-(-len(rows) // size), D, device=rows.device, dtype=rows.dtype)
                shard[: len(rows[rank::size])] = rows[rank::size]
                shards.append(shard)
            plan = plan_row_gather(candidates, rank, size)
            return plan.candidates, gather_rows(group, shards, plan)

        results = _ThreadRanks(size).run(rank_fn)
        for remapped, gathered in results:
            if all((c < 0).all() for c in candidates):
                assert gathered.numel() == 0
            for rows, ids, got, first in zip(tiers, candidates, remapped, results[0][0]):
                assert got.shape == ids.shape and torch.equal(got, first) and torch.equal(got < 0, ids < 0)
                live = ids >= 0
                assert torch.equal(gathered[got[live].long()], rows[ids[live].long()])


@cuda
def test_store_shard_reaches_local_rows_past_32_bit_offsets():
    from freetoken.kernel.triton.context_parallel import store_shard

    rows, d = (1 << 21) + 2, 1024
    if torch.cuda.mem_get_info()[0] < rows * d + (1 << 30):
        pytest.skip("needs 3 GB of free GPU memory")
    pool = torch.zeros(rows, d, dtype=torch.int8, device="cuda")
    values = torch.arange(1, d + 1, device="cuda").remainder(127).add(1).to(torch.int8).repeat(2, 1)
    slots = torch.tensor([2 * (rows - 1) + 1, 3], dtype=torch.int32, device="cuda")
    store_shard(pool, slots, values, 1, 2)
    torch.cuda.synchronize()
    assert torch.equal(pool[rows - 1], values[0]) and torch.equal(pool[1], values[1])
    assert int(pool.count_nonzero()) == 2 * d


def test_auto_prefill_path_takes_the_smaller_crossing(monkeypatch):
    import freetoken.attention.context_parallel as cp

    group = ParallelGroup(0, 2)
    shard = torch.zeros(8, 4, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, 2, 3, 5]])
    cases = {
        ("auto", 48, 1 << 30): True,
        ("auto", 47, 1 << 30): False,
        ("auto", 1 << 20, 47): False,
        ("exchange", 1 << 20, 1 << 30): False,
        ("gather", 0, 0): True,
    }
    for (path, exchanged, budget), gathers in cases.items():
        monkeypatch.setattr(cp, "PREFILL_PATH", path)
        monkeypatch.setattr(cp, "GATHER_BUDGET", budget)
        assert (cp.prefill_row_gather(group, (shard,), (ids,), exchanged) is not None) == gathers


@cuda
@pytest.mark.parametrize("size", [2, 4, 8])
def test_state_exchange_merges_by_log_sum_exp(size):
    from freetoken.attention.context_parallel import exchange_states

    g = torch.Generator(device="cuda").manual_seed(5)
    rows, width = 3 * 4, 33
    sends = torch.randn(size, size, rows, width, device="cuda", generator=g)
    sends[..., -1] = torch.rand(size, size, rows, device="cuda", generator=g) * 80 - 40
    sends[:, :, 0, -1] = -float("inf")
    sends[1:, :, 1, -1] = -float("inf")
    sends[:, :, :2, :-1] = torch.where(sends[:, :, :2, -1:] == -float("inf"), 0.0, sends[:, :, :2, :-1])

    def rank_fn(group):
        send = sends[group.rank].clone().view(size, 3, 1, 4, width)
        received = torch.empty_like(send) if size == 2 else torch.empty_like(send[0])
        return exchange_states(group, send, received, None, torch.float32)

    got = torch.stack([out.reshape(rows, width - 1) for out in _ThreadRanks(size).run(rank_fn)])
    states = sends.double().transpose(0, 1)
    weights = (states[..., -1] - states[..., -1].logsumexp(1, keepdim=True)).exp().nan_to_num(0.0)
    want = (weights[..., None] * states[..., :-1]).sum(1)
    torch.testing.assert_close(got.double(), want, atol=2e-6, rtol=1e-5)
    assert torch.equal(got[:, 0], torch.zeros_like(got[:, 0]))


@pytest.mark.parametrize("rank", [0, 1])
def test_two_rank_exchange_preserves_source_order(rank):
    from freetoken.attention.context_parallel import exchange_context_states

    sends = torch.arange(2 * 2 * 3 * 4 * 9).reshape(2, 2, 3, 1, 4, 9).float()
    received = torch.empty_like(sends[rank])

    class _TwoImpl(DistributedImpl):
        def all_reduce(self, x):
            raise NotImplementedError

        def all_gather(self, x):
            raise NotImplementedError

        def all_gather_into(self, out, source, *, async_op=False):
            assert torch.equal(source, sends[rank, 1 - rank])
            out.copy_(torch.cat((sends[0, 1], sends[1, 0]), dim=0))

    group = ParallelGroup(rank, 2, impl=_TwoImpl())
    exchange_context_states(group, received, sends[rank])
    torch.testing.assert_close(received, sends[:, rank], atol=0, rtol=0)


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("splits", [1, 3, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_decode_workspace_lifetimes(size, splits, dtype):
    from freetoken.attention.context_parallel import allocate_decode_workspace

    q = torch.empty(8, 1, 64 // size, 512, dtype=dtype)
    ws = allocate_decode_workspace(q, size, splits)
    storage = lambda tensor: tensor.untyped_storage().data_ptr()  # noqa: E731
    assert ws.gathered.shape == (64, 8, 1, 512) and ws.gathered.is_contiguous()
    assert ws.send.is_contiguous() and ws.received.is_contiguous()
    assert storage(ws.send) != storage(ws.received)
    ws.gathered.fill_(3)
    if splits == 1:
        assert ws.mid is None and ws.mid_lse is None
        ws.send.fill_(4)
        assert (ws.gathered == 3).all()
    else:
        ws.mid.fill_(5)
        ws.mid_lse.fill_(6)
        assert (ws.gathered == 3).all() and (ws.mid == 5).all()
        ws.send.fill_(4)
        assert (ws.mid == 5).all() and (ws.mid_lse == 6).all()
    if size > 2:
        ws.lse.fill_(8)
        assert (ws.send == 4).all()
        ws.send.fill_(4)
        assert (ws.lse == 8).all()
    ws.received.fill_(7)
    assert (ws.send == 4).all()
    unique = {storage(t): t.untyped_storage().nbytes() for t in ws if t is not None}
    assert len(unique) == 2
    assert sum(unique.values()) == ws.send.numel() * 4 * (splits + 1)


# --- Lightning Indexer over packed FP4_E8M0_B32 indexer rows split by context ---

PAGE, RATIO, IDX_H, IDX_D = 128, 4, 16, 128


def test_indexer_candidate_keys_order_scores_then_lower_blocks():
    from freetoken.attention.indexer_context_parallel import candidate_sort_keys

    scores = torch.tensor([float("-inf"), -100.0, -0.0, 0.0, 0.01, 3.0, 3.0, float("inf"), 100.0, 5.0])
    blocks = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0, -1, 9], dtype=torch.int32)
    keys = candidate_sort_keys(torch.stack((scores.view(torch.int32), blocks), dim=-1))
    assert keys.argsort(descending=True).tolist() == [7, 9, 6, 5, 4, 3, 2, 1, 0, 8]
    assert keys.unique().numel() == keys.numel()


def _indexer_case(device, rows, n_stage, tie, seed):
    from freetoken.kernel.triton.dsv4.pack import pack_rows

    g = torch.Generator().manual_seed(seed)
    pages = -(-n_stage * RATIO // PAGE)
    raw_keys = torch.randn((pages + 3) * (PAGE // RATIO), IDX_D, generator=g).to(device, torch.bfloat16)
    keys = pack_rows(raw_keys, FP4_E8M0_B32)
    order = torch.stack([torch.randperm(pages + 3, generator=g)[:pages] for _ in range(rows)])
    snap = (order[:, :, None] * PAGE + torch.arange(PAGE)).flatten(1).to(device)
    q = torch.randn(rows, IDX_H, IDX_D, generator=g).to(device, torch.bfloat16)
    weights = torch.zeros(rows, IDX_H) if tie else torch.randn(rows, IDX_H, generator=g)
    valid = torch.arange(rows) * 61 % (n_stage + 1)
    valid[-1] = n_stage
    return keys, snap, q, weights.to(device), valid.to(device)


@cuda
@pytest.mark.parametrize("size", [2, 4, 8])
def test_context_split_indexer_picks_the_whole_pools_top_k(size):
    from freetoken.attention.indexer_context_parallel import select_context_indexer
    from freetoken.kernel.triton.dsv4.indexer import indexer_decode_logits

    topk, n_stage, offset = 64, 300, 9
    for rows, is_decode, tie in ((6, True, False), (6, True, True), (300, False, False), (300, False, True)):
        keys, snap, q, weights, valid = _indexer_case(torch.device("cuda"), rows, n_stage, tie, seed=rows + tie)

        def rank_fn(group, keys=keys, snap=snap, q=q, weights=weights, valid=valid, is_decode=is_decode):
            rank = group.rank
            shard = torch.zeros(-(-len(keys) // size), keys.shape[1], device=keys.device, dtype=keys.dtype)
            shard[: len(keys[rank::size])] = keys[rank::size]
            return select_context_indexer(
                q, weights, shard, snap, valid, n_stage, RATIO, PAGE, topk, offset, group,
                is_decode=is_decode, fmt=FP4_E8M0_B32,
            )

        picks = _ThreadRanks(size).run(rank_fn)
        assert all(torch.equal(p, picks[0]) for p in picks[1:]), "the ranks picked different blocks"
        picks = picks[0]
        want_live = valid.clamp(max=topk)
        ids = picks - offset
        live = picks >= 0
        assert picks.shape == (rows, topk)
        assert torch.equal(live.sum(1), want_live) and (ids < valid[:, None])[live].all()
        assert ((ids.sort(1).values.diff(1) > 0) | ~live.sort(1).values[:, 1:]).all(), "a block picked twice"
        if tie:
            col = torch.arange(topk, device=picks.device)
            assert torch.equal(picks, torch.where(col < want_live[:, None], col + offset, -1))
            continue
        scores = indexer_decode_logits(
            q, weights, keys, FP4_E8M0_B32, snap, valid, n_stage, RATIO,
            out=torch.empty(rows, n_stage, device=q.device, dtype=torch.bfloat16 if is_decode else torch.float32),
        )
        chosen = torch.where(live, scores.gather(1, ids.clamp_min(0)), -float("inf"))
        torch.testing.assert_close(chosen.sort(1, descending=True).values, scores.topk(topk).values, atol=0, rtol=0)


# --- DeepSeek-V4 attention layers over packed KV rows split by context ---

LAYER_PAGES = ((5, 2, 7, 0), (3, 6, 1, 4))
LAYER_CHUNKS = (((0, 0, 256), (1, 0, 128)), ((0, 256, 125), (1, 128, 122)))
LAYER_STEPS = 10


def _layer_args():
    from freetoken.models.deepseek_v4.args import DeepseekV4Args

    return DeepseekV4Args(
        dim=512, n_layers=3, n_heads=8, head_dim=512, rope_head_dim=64, q_lora_rank=128, o_groups=8, o_lora_rank=128,
        moe_inter_dim=1024, vocab_size=64, index_n_heads=IDX_H, index_head_dim=IDX_D, index_topk=16,
        compress_ratios=(0, 4, 128), window_size=PAGE, max_seq_len=512,
    )


def _layer_inputs():
    from freetoken.models.deepseek_v4.attention import Attention
    from freetoken.utils.torch_utils import torch_dtype

    args, g = _layer_args(), torch.Generator().manual_seed(11)
    weights = {}
    with parallel_state(tp=ParallelGroup(0, 1)):
        for i in range(args.n_layers):
            with torch.device("meta"), torch_dtype(torch.bfloat16):
                layer = Attention(i, args)
            for name, t in layer.state_dict().items():
                v = torch.randn(t.shape, generator=g)
                if name.endswith("norm.weight"):
                    v = 1 + 0.1 * v
                elif name.endswith(("weight", "wo_a")):
                    v = v * t.shape[-1] ** -0.5
                weights[f"model.layers.{i}.attn.{name}"] = v.to(t.dtype)
    chunks = [torch.randn(1, sum(n for *_, n in c), args.dim, generator=g).bfloat16() for c in LAYER_CHUNKS]
    steps = [torch.randn(len(LAYER_PAGES), 1, args.dim, generator=g).bfloat16() for _ in range(LAYER_STEPS)]
    return weights, chunks, steps


class _LayerStack:
    def __init__(self, holder, device, weights, tp_group: ParallelGroup, dcp_group: ParallelGroup | None = None):
        from freetoken.attention.dsv4_sparse import DSV4SparseAttnBackend
        from freetoken.core import Context
        from freetoken.kvcache.dsv4.v4_cost_model import dsv4_pool_sizes
        from freetoken.kvcache.dsv4.v4_pool import DSV4PagedKVCache
        from freetoken.models.deepseek_v4.attention import Attention
        from freetoken.models.deepseek_v4.config import validate_parallel
        from freetoken.utils.torch_utils import torch_dtype

        args, bs = _layer_args(), len(LAYER_PAGES)
        if tp_group.size > 1:
            validate_parallel(tp_group, SimpleNamespace(dsv4_args=args, is_multimodal=False), dcp=dcp_group)
        self.device = device
        self.pool = DSV4PagedKVCache(
            dsv4_pool_sizes(10, args, 1.0, P=PAGE, rows=dcp_group.info if dcp_group is not None else None),
            args, device, n_scratch=bs + 1,
        )
        self.pool._init_paged_state(bs, True)
        table = torch.full((bs + 1, args.max_seq_len), -1, dtype=torch.int32, device=device)
        for ti, pages in enumerate(LAYER_PAGES):
            table[ti] = (torch.tensor(pages)[:, None] * PAGE + torch.arange(PAGE)).flatten()
            self.pool.alloc_swa(table[ti])
        self.pool.attach_page_table(table)
        holder.ctx = self.ctx = Context(page_size=PAGE)
        self.ctx.kv_cache = self.pool
        self.ctx.attn_backend = DSV4SparseAttnBackend(SimpleNamespace(dsv4_args=args), context=dcp_group)
        with parallel_state(tp=tp_group, dcp=dcp_group), torch.device(device), torch_dtype(torch.bfloat16):
            self.layers = [Attention(i, args) for i in range(3)]
        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}.attn."
            raw = {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}
            sharded = dict(shard_weights(layer, raw.items()))
            layer.load_state_dict({k: v.to(device) for k, v in sharded.items()})
            layer.bind(self.pool, device)

    def prefill(self, x, chunk):
        segments, positions, offset = [], [], 0
        for ti, start, n in chunk:
            segments.append((offset, n, ti, start))
            positions.append(torch.arange(start, start + n))
            offset += n
        positions = torch.cat(positions).to(self.device)
        x = x.to(self.device)
        return torch.stack([layer.forward_ragged(x, segments, positions) for layer in self.layers])

    def decode_batch(self, pos):
        from freetoken.core import Batch, Req, SamplingParams

        reqs = [Req(input_ids=torch.zeros(1, dtype=torch.int32), table_idx=ti, cached_len=0, output_len=1, uid=ti,
                    sampling_params=SamplingParams(), cache_handle=None) for ti in range(len(LAYER_PAGES))]
        batch = Batch(reqs=reqs, phase="decode")
        batch.padded_reqs = reqs
        batch.active_table_idx = torch.arange(len(reqs), device=self.device)
        batch.positions = pos
        return batch

    def decode(self, x, pos):
        rows = torch.arange(len(LAYER_PAGES), device=self.device)
        cap = self.pool.full_loc_map.shape[1] - 1
        return torch.stack([layer.decode_step(x, pos, rows, cap) for layer in self.layers])

    def first_decode_pos(self):
        return torch.tensor([s + n for _, s, n in LAYER_CHUNKS[-1]], device=self.device)

    def run_prefill(self, chunks):
        return [self.prefill(x, chunk).float().cpu() for x, chunk in zip(chunks, LAYER_CHUNKS)]

    def run_decode(self, steps):
        out, pos = [], self.first_decode_pos()
        for x in steps:
            batch = self.decode_batch(pos)
            self.ctx.attn_backend.prepare_metadata(batch)
            with self.ctx.forward_batch(batch):
                out.append(self.decode(x.to(self.device), pos).float().cpu())
            pos = pos + 1
        return out

    def state(self):
        p = self.pool
        rings = [r.buffer for r in (*p.state_ring, *p.indexer_state_ring) if r is not None]
        return [t for t in (*p.window_pool, *p.cmp_pool, *p.idx_pool, *rings) if t is not None]


_LAYER_MODULES = ("freetoken.models.deepseek_v4.attention", "freetoken.models.deepseek_v4.compress",
                  "freetoken.attention.dsv4_sparse")


def _assert_layers_close(got, want, what):
    for i, (g, w) in enumerate(zip(got, want)):
        for layer in range(len(w)):
            err = (g[layer] - w[layer]).abs().max().item()
            scale = w[layer].abs().max().item()
            assert err <= 2e-2 * scale, f"{what}: call {i}, layer {layer} is {err} off one GPU's output (scale {scale})"


@cuda
@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("path", ["exchange", "gather"])
def test_context_split_attention_layers_match_one_gpu(monkeypatch, size, path):
    from freetoken.attention import context_parallel

    monkeypatch.setattr(context_parallel, "PREFILL_PATH", path)
    weights, chunks, steps = _layer_inputs()
    ranks = _ThreadRanks(size)
    for name in _LAYER_MODULES:
        monkeypatch.setattr(importlib.import_module(name), "get_global_ctx", lambda: ranks.local.ctx)
    one = _LayerStack(ranks.local, torch.device("cuda"), weights, ParallelGroup(0, 1))
    want = one.run_prefill(chunks) + one.run_decode(steps)

    def rank_fn(group):
        stack = _LayerStack(ranks.local, torch.device("cuda"), weights, group, group)
        prefill = stack.run_prefill(chunks)
        out = prefill + stack.run_decode(steps)
        if path == "gather":
            tp_only = _LayerStack(ranks.local, torch.device("cuda"), weights, group, None)
            for i, (got, ref) in enumerate(zip(prefill, tp_only.run_prefill(chunks))):
                assert torch.equal(got, ref), f"rank {group.rank} of {size}: prefill chunk {i} is not --tp's"
        return out

    for rank, got in enumerate(ranks.run(rank_fn)):
        _assert_layers_close(got, want, f"rank {rank} of {size}")


@cuda
@pytest.mark.parametrize("size", [1, 2])
def test_indexer_prefill_scores_in_query_tiles(monkeypatch, size):
    from freetoken.attention import context_parallel, dsv4_sparse

    monkeypatch.setattr(context_parallel, "PREFILL_PATH", "gather")
    weights, chunks, _ = _layer_inputs()
    ranks = _ThreadRanks(size)
    for name in _LAYER_MODULES:
        monkeypatch.setattr(importlib.import_module(name), "get_global_ctx", lambda: ranks.local.ctx)

    def prefill(split):
        def rank_fn(group):
            dcp = group if split else None
            return _LayerStack(ranks.local, torch.device("cuda"), weights, group, dcp).run_prefill(chunks)

        return ranks.run(rank_fn)

    want = prefill(split=False)
    monkeypatch.setattr(dsv4_sparse, "INDEXER_PREFILL_TILE", 3)
    for split in (False, True) if size > 1 else (False,):
        for rank, (got, ref) in enumerate(zip(prefill(split), want)):
            for i, (g, w) in enumerate(zip(got, ref)):
                assert torch.equal(g, w), f"rank {rank} of {size} (split {split}): prefill chunk {i} is not one pass's"


# --- real NCCL: one process per GPU ---


def _spawn(worker, size, *args, timeout=600):
    context = mp.spawn(worker, args=(size, *args), nprocs=size, join=False)
    deadline = time.monotonic() + timeout
    while not context.join(timeout=5):
        if time.monotonic() > deadline:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
            pytest.fail(f"{size} ranks did not finish in {timeout} s: a collective hung")


def _init(rank, size, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=size, timeout=timedelta(seconds=120))
    cpu_group = dist.new_group(backend="gloo")
    dcp_pg = dist.new_group(ranks=list(range(size)), backend="nccl")
    tp = ParallelGroup(rank, size, impl=TorchDistributedImpl(group=None))
    dcp = ParallelGroup(rank, size, impl=TorchDistributedImpl(group=dcp_pg, owns_group=True))
    set_parallel_state(ParallelState(tp=tp, dcp=dcp))
    return cpu_group, tp, dcp


def _attention_worker(rank, size, rendezvous, overlap, path):
    cpu_group, _, group = _init(rank, size, rendezvous)
    device = torch.device("cuda", rank)
    graph = None
    try:
        for m, live, is_decode, layout in CASES:
            if (overlap and not is_decode) or (path == "gather" and is_decode):
                continue
            case = _case(device, m, live, layout, size)
            local_q, q, forward, expected = _attend(group, case, is_decode, overlap, path, packed=True)
            tol = 0 if path == "gather" else 3e-2
            torch.testing.assert_close(forward().float(), expected().float(), atol=tol, rtol=tol, equal_nan=path == "gather")
            if not is_decode:
                continue
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                first = forward()
                captured = forward()
            q.mul_(0.5)
            local_q.copy_(q[:, :, rank * (HEADS // size) : (rank + 1) * (HEADS // size)])
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured.float(), expected(), atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(first, captured, atol=0, rtol=0)
            graph.reset()
    finally:
        if graph is not None:
            graph.reset()
        destroy_parallel_state()
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("overlap, path", [(False, "exchange"), (True, "exchange"), (False, "gather")])
def test_distributed_context_attention(tmp_path, size, overlap, path):
    _spawn(_attention_worker, size, f"file://{tmp_path}/rendezvous", overlap, path)


def _layers_worker(rank, size, rendezvous, path):
    from freetoken.attention import context_parallel

    context_parallel.PREFILL_PATH = path
    cpu_group, tp, dcp = _init(rank, size, rendezvous)
    holder = SimpleNamespace(ctx=None)
    for name in _LAYER_MODULES:
        importlib.import_module(name).get_global_ctx = lambda: holder.ctx
    device = torch.device("cuda", rank)
    graph = None
    try:
        weights, chunks, steps = _layer_inputs()
        one = _LayerStack(holder, device, weights, ParallelGroup(0, 1))
        want = one.run_prefill(chunks) + one.run_decode(steps)
        stack = _LayerStack(holder, device, weights, tp, dcp)
        prefill = stack.run_prefill(chunks)
        state = stack.state()
        saved = [t.clone() for t in state]
        eager = stack.run_decode(steps)
        _assert_layers_close(prefill + eager, want, f"rank {rank} of {size}")

        def restore():
            for t, snapshot in zip(state, saved):
                t.copy_(snapshot)

        backend = stack.ctx.attn_backend
        backend.init_capture_graph(stack.pool.full_loc_map.shape[1], [len(LAYER_PAGES)])
        pos = stack.first_decode_pos()
        x = steps[0].to(device)
        batch = stack.decode_batch(pos)
        backend.prepare_for_replay(batch)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with stack.ctx.forward_batch(batch):
            with torch.cuda.stream(stream):
                for _ in range(2):
                    restore()
                    stack.decode(x, pos)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = stack.decode(x, pos)
        restore()
        replayed = []
        for i, step in enumerate(steps):
            x.copy_(step)
            pos.copy_(stack.first_decode_pos() + i)
            graph.replay()
            replayed.append(captured.float().cpu())
        torch.testing.assert_close(torch.stack(replayed), torch.stack(eager), atol=0, rtol=0)
    finally:
        if graph is not None:
            graph.reset()
        destroy_parallel_state()
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("path", ["exchange", "gather"])
def test_distributed_context_split_attention_layers(tmp_path, size, path):
    _spawn(_layers_worker, size, f"file://{tmp_path}/rendezvous", path)
