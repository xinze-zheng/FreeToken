"""Glm5NextForCausalLM wiring smoke test (tiny random model, dense MLPs).

The per-op math is covered elsewhere (KDA kernels/op, kpool backend, mHC); this
test checks the ASSEMBLY: a 2-layer hybrid (KDA + DSA) model with mHC threading
runs prefill and decode through the real backends/pools, and the strongest
cache invariant holds -- decoding token T after prefilling [0, T) produces the
same logits as prefilling [0, T] outright (state handoff across the KDA
recurrent pool, the MLA latent pool, and the kpool indexer cache).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HIDDEN, VOCAB = 64, 128
KDA_D = 128  # KDA kernels specialize on D=128
IDX_H, IDX_D = 16, 64
LATENT = 32
DEV = "cuda"


def _hf_config(heads: int = 2):
    from freetoken.utils.hf import RawConfigShim

    text = {
        "hidden_size": HIDDEN, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": heads, "vocab_size": VOCAB, "hidden_act": "silu",
        "rms_norm_eps": 1e-5, "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "q_lora_rank": 48, "kv_lora_rank": LATENT, "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 0, "v_head_dim": 32, "mla_use_nope": True,
        "index_n_heads": IDX_H, "index_head_dim": IDX_D, "index_topk": 32,
        "indexer_types": ["full", "full"], "indexer_rope_interleave": True,
        "index_kpool": 4, "index_kpool_compress": True,
        "index_kpool_always_select_tail": True,
        "linear_attn_config": {
            "num_heads": heads, "head_dim": KDA_D,
            "short_conv_kernel_size": 4, "gate_lower_bound": -5.0,
        },
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "dense"],  # no MoE machinery in this test
        "first_k_dense_replace": 2,
        "mhc": True, "hc_mult": 4, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20,
        "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "moe_intermediate_size": 32, "norm_topk_prob": True,
        "routed_scaling_factor": 2.5, "scoring_func": "sigmoid",
        "n_group": 1, "topk_group": 1, "swiglu_limit": 10.0,
        "attention_bias": False, "model_type": "glm5_next_text",
    }
    return RawConfigShim({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next", "text_config": text,
    })


@pytest.fixture()
def rig(monkeypatch):
    from freetoken.attention.dsa_indexer_kpool import Glm5NextDSABackend
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.kvcache.dsa_pool import KpoolDSAKVCache
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.glm5_next.config import parse_config
    from freetoken.models.glm5_next.model import Glm5NextForCausalLM

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    config = parse_config(_hf_config())

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    prev_dev = torch.get_default_device()
    torch.set_default_device(DEV)
    try:
        model = Glm5NextForCausalLM(config)
    finally:
        torch.set_default_dtype(prev_dtype)
        torch.set_default_device(prev_dev)

    # Random weights via the state-dict round trip (keeps shapes/dtypes honest).
    torch.manual_seed(0)
    sd = model.state_dict()
    rand = {}
    for k, v in sd.items():
        t = torch.randn(v.shape, dtype=torch.float32, device=DEV) * 0.05
        if k.endswith("norm.weight") or ".o_norm.weight" in k:
            t = t.abs() + 0.5
        rand[k] = t.to(v.dtype)
    model.load_state_dict(rand)

    kv = KpoolDSAKVCache(
        latent_dim=LATENT, num_layers=2, num_pages=4, page_size=64,
        dtype=torch.bfloat16, device=torch.device(DEV),
        index_head_dim=IDX_D, num_index_layers=1,
        index_ratio=4, num_req_slots=4,
    )
    page_table = torch.full((2, 256), -1, dtype=torch.int32, device=DEV)
    page_table[0] = torch.arange(256, dtype=torch.int32, device=DEV)
    linear_pool = LinearStatePool(
        config.linear_attention_group(), num_slots=4,
        dtype=torch.bfloat16, device=torch.device(DEV), tp_size=1,
    )

    ctx = SimpleNamespace(
        kv_cache=kv, page_table=page_table, linear_state_pool=linear_pool,
        attn_backend=None, batch=None,
    )
    for mod in (
        "freetoken.attention.dsa.get_global_ctx",
        "freetoken.models.glm5_next.kda.get_global_ctx",
        "freetoken.models.glm5_next.attention.get_global_ctx",
        "freetoken.models.glm5_next.model.get_global_ctx",
        "freetoken.layers.embedding.get_global_ctx",
    ):
        monkeypatch.setattr(mod, lambda: ctx)
    ctx.attn_backend = Glm5NextDSABackend(config)
    return model, ctx


def _req(device_len, cached_len):
    return SimpleNamespace(
        table_idx=0, device_len=device_len, extend_len=device_len - cached_len,
        cached_len=cached_len, linear_slot_idx=1, mamba_ping_pong=None,
    )


def _batch(ctx, ids, t0, phase):
    from freetoken.attention.linear import FLAMetadata

    t1 = t0 + len(ids)
    is_decode = phase == "decode"
    batch = SimpleNamespace(
        phase=phase,
        is_prefill=not is_decode, is_decode=is_decode, size=1,
        reqs=[_req(t1, t0)], padded_reqs=[_req(t1, t0)],
        input_ids=torch.tensor(ids, device=DEV),
        positions=torch.arange(t0, t1, device=DEV),
        out_loc=torch.arange(t0, t1, device=DEV),
        active_table_idx=torch.tensor([0], device=DEV) if is_decode else None,
        features=None,
        fla_metadata=FLAMetadata(
            cu_seqlens=torch.tensor([0, len(ids)], dtype=torch.int32, device=DEV),
            cache_indices=torch.tensor([1], dtype=torch.int32, device=DEV),
            has_initial_state=None if is_decode else torch.tensor([t0 > 0], device=DEV),
            fresh_state_indices=(
                None if (is_decode or t0 > 0)
                else torch.tensor([1], dtype=torch.int64, device=DEV)
            ),
        ),
        mm_embeds=None,
    )
    ctx.batch = batch
    ctx.attn_backend.prepare_metadata(batch)
    return batch


def _reset(ctx):
    ctx.linear_state_pool.reset(1)
    ctx.kv_cache._kv_buffer.zero_()
    ctx.kv_cache._index_k_buffer.zero_()
    ctx.kv_cache._tail_k.zero_()
    ctx.kv_cache._tail_gate.zero_()


def test_prefill_decode_consistency(rig):
    model, ctx = rig
    torch.manual_seed(1)
    total = 24
    ids = torch.randint(0, VOCAB, (total,)).tolist()

    # One-shot prefill over the full sequence: last-token logits per position
    # are only produced for the final token, so run it twice at different splits.
    _reset(ctx)
    _batch(ctx, ids, 0, "prefill")
    full_logits = model.forward()  # [1, VOCAB] logits of the last position
    assert full_logits.shape == (1, VOCAB)
    assert torch.isfinite(full_logits.float()).all()

    # Prefill [0, total-1) then decode the last token: must match the one-shot run.
    _reset(ctx)
    _batch(ctx, ids[:-1], 0, "prefill")
    model.forward()
    _batch(ctx, ids[-1:], total - 1, "decode")
    dec_logits = model.forward()
    err = (dec_logits.float() - full_logits.float()).abs().max().item()
    scale = full_logits.float().abs().max().item() + 1e-8
    assert err / scale < 3e-2, f"decode/prefill divergence: {err} (scale {scale})"


def test_chunked_prefill_consistency(rig):
    model, ctx = rig
    torch.manual_seed(2)
    total = 28  # split 16 + 12; chunk boundary pool-aligned (16 % 4 == 0)
    ids = torch.randint(0, VOCAB, (total,)).tolist()

    _reset(ctx)
    _batch(ctx, ids, 0, "prefill")
    full_logits = model.forward()

    _reset(ctx)
    _batch(ctx, ids[:16], 0, "prefill")
    model.forward()
    _batch(ctx, ids[16:], 16, "prefill")
    chunk_logits = model.forward()
    err = (chunk_logits.float() - full_logits.float()).abs().max().item()
    scale = full_logits.float().abs().max().item() + 1e-8
    assert err / scale < 3e-2, f"chunked/one-shot divergence: {err} (scale {scale})"


def _run_passes(rank, size, rendezvous, out, weights):
    from datetime import timedelta

    import torch.distributed as dist
    from freetoken.attention import context_parallel, dsa as dsa_mod, dsa_indexer_kpool
    from freetoken.attention.dsa_indexer_kpool import Glm5NextDSABackend
    from freetoken.distributed import (
        ParallelGroup,
        ParallelState,
        TorchDistributedImpl,
        destroy_parallel_state,
        set_parallel_state,
        set_tp_info,
        shard_weights,
    )
    from freetoken.kvcache.base import UNSPLIT, KVSplit
    from freetoken.kvcache.dsa_pool import KpoolDSAKVCache
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.layers import embedding as emb_mod
    from freetoken.models.glm5_next import attention as attn_mod, kda as kda_mod, model as model_mod
    from freetoken.models.glm5_next.config import parse_config, validate_parallel

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=size, timeout=timedelta(seconds=120))
    cpu_group = dist.new_group(backend="gloo")
    set_tp_info(rank=rank, size=size)
    tp = ParallelGroup(rank, size, impl=TorchDistributedImpl(group=None))
    dcp = None
    if size > 1:
        dcp_pg = dist.new_group(ranks=list(range(size)), backend="nccl")
        dcp = ParallelGroup(rank, size, impl=TorchDistributedImpl(group=dcp_pg, owns_group=True))
    set_parallel_state(ParallelState(tp=tp, dcp=dcp))
    config = parse_config(_hf_config(heads=4))
    if size > 1:
        validate_parallel(tp, config, dcp=dcp)
    dsa_indexer_kpool._CONTEXT_PREFILL_BYTES = 16 << 10

    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(DEV)
    try:
        model = model_mod.Glm5NextForCausalLM(config)
    finally:
        torch.set_default_dtype(torch.float32)
        torch.set_default_device("cpu")
    if size == 1:
        torch.manual_seed(0)
        full = {}
        for k, v in model.state_dict().items():
            t = torch.randn(v.shape, dtype=torch.float32) * 0.05
            full[k] = t.abs() + 0.5 if k.endswith("norm.weight") or ".o_norm.weight" in k else t
        torch.save(full, weights)
    else:
        full = dict(shard_weights(model, torch.load(weights).items()))
    dtypes = {k: v.dtype for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEV, dtypes[k]) for k, v in full.items()})

    ctx = SimpleNamespace(attn_backend=None, batch=None)
    for mod in (dsa_mod, kda_mod, attn_mod, model_mod, emb_mod):
        mod.get_global_ctx = lambda: ctx
    torch.manual_seed(7)
    ids = torch.randint(0, VOCAB, (69,)).tolist()
    results, graphs = {}, []
    try:
        for name, context in (("tp", None), ("dcp", dcp), ("dcp-gather", dcp))[: 3 if dcp is not None else 1]:
            context_parallel.PREFILL_PATH = "gather" if name == "dcp-gather" else "exchange"
            heads = tp.info if size > 1 else UNSPLIT.heads
            ctx.kv_cache = KpoolDSAKVCache(
                latent_dim=LATENT, num_layers=2, num_pages=4, page_size=64, dtype=torch.bfloat16,
                device=torch.device(DEV), index_head_dim=IDX_D, num_index_layers=1, index_ratio=4, num_req_slots=4,
                split=KVSplit(heads, rows=context),
            )
            ctx.page_table = torch.full((2, 256), -1, dtype=torch.int32, device=DEV)
            ctx.page_table[0] = torch.arange(256, dtype=torch.int32, device=DEV)
            ctx.linear_state_pool = LinearStatePool(
                config.linear_attention_group(), num_slots=4, dtype=torch.bfloat16, device=torch.device(DEV),
                split=KVSplit(heads),
            )
            ctx.attn_backend = backend = Glm5NextDSABackend(config, context=context)

            _batch(ctx, ids[:17], 0, "prefill")
            first = model.forward().float().cpu()
            _batch(ctx, ids[17:64], 17, "prefill")
            prefill = torch.cat((first, model.forward().float().cpu()))
            kv, linear = ctx.kv_cache, ctx.linear_state_pool
            state = (linear.conv_states, linear.recurrent_states, kv._kv_buffer, kv._index_k_buffer, kv._tail_k,
                     kv._tail_gate)
            saved = [t.clone() for t in state]

            def restore():
                for t, snapshot in zip(state, saved):
                    t.copy_(snapshot)

            decode = []
            for i in range(64, len(ids)):
                _batch(ctx, ids[i : i + 1], i, "decode")
                decode.append(model.forward().float().cpu())

            backend.init_capture_graph(max_seq_len=256, bs_list=[1])
            capture = _batch(ctx, ids[64:65], 64, "decode")
            capture.padded_size = 1
            backend.prepare_for_replay(capture)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    restore()
                    model.forward()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            restore()
            dist.barrier(group=cpu_group)
            graphs.append(graph := torch.cuda.CUDAGraph())
            with torch.cuda.graph(graph, stream=stream):
                captured = model.forward()
            restore()
            replayed = []
            for i in range(64, len(ids)):
                staged = _batch(ctx, ids[i : i + 1], i, "decode")
                staged.padded_size = 1
                backend.prepare_for_replay(staged)
                for field in ("input_ids", "positions", "out_loc"):
                    getattr(capture, field).copy_(getattr(staged, field))
                graph.replay()
                replayed.append(captured.float().cpu())
            results[name] = {"prefill": prefill, "decode": torch.cat(decode), "graph_decode": torch.cat(replayed)}
        if rank == 0:
            torch.save(results, out)
        dist.barrier(group=cpu_group)
    finally:
        for graph in graphs:
            graph.reset()
        destroy_parallel_state()
        dist.destroy_process_group()


def _spawn(size, *args, timeout=600):
    import time

    import torch.multiprocessing as mp

    procs = mp.spawn(_run_passes, args=(size, *args), nprocs=size, join=False)
    deadline = time.monotonic() + timeout
    while not procs.join(timeout=5):
        if time.monotonic() > deadline:
            for p in procs.processes:
                if p.is_alive():
                    p.kill()
            pytest.fail(f"{size} ranks did not finish in {timeout} s: a collective hung")


@pytest.mark.slow
@pytest.mark.parametrize("size", [
    pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")) for n in (2, 4)
])
def test_split_model_logits_match_one_gpu(tmp_path, size):
    weights = str(tmp_path / "weights.pt")
    _spawn(1, f"file://{tmp_path}/rendezvous-1", str(tmp_path / "one.pt"), weights)
    _spawn(size, f"file://{tmp_path}/rendezvous-{size}", str(tmp_path / "split.pt"), weights)
    ref = torch.load(tmp_path / "one.pt")["tp"]
    torch.testing.assert_close(ref["graph_decode"], ref["decode"], atol=0, rtol=0)
    split = torch.load(tmp_path / "split.pt")
    torch.testing.assert_close(split["dcp-gather"]["prefill"], split["tp"]["prefill"], atol=0, rtol=0)
    for name, got in split.items():
        torch.testing.assert_close(got["graph_decode"], got["decode"], atol=0, rtol=0)
        for phase in ("prefill", "decode"):
            err = (got[phase] - ref[phase]).abs().max().item()
            scale = ref[phase].abs().max().item()
            assert err / scale < 3e-2, f"{name} {size}: {phase} logits {err} off one GPU's (scale {scale})"
            picked = ref[phase].gather(-1, got[phase].argmax(-1, keepdim=True)).squeeze(-1)
            assert torch.equal(picked, ref[phase].amax(-1)), f"{name} {size}: {phase} picks a token one GPU does not"
