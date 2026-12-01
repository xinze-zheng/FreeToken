"""Tests for --moe-low-ram exclusive DRAM+VRAM expert cache (moe/low_ram.py)."""

from __future__ import annotations

import pytest
import torch

from freetoken.layers.quantization.moe import MoEConfig
from freetoken.layers.quantization.moe.mxfp4 import Mxfp4MoEMethod
from freetoken.layers.quantization.moe.unquantized import UnquantizedMoEMethod
from freetoken.moe.cpu_executor import CpuMoeExecutor
from freetoken.moe.expert_banks import build_expert_banks
from freetoken.moe.low_ram import build_low_ram_expert_banks, plan_low_ram
from freetoken.moe.offload_cache import OffloadMoeCache

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_plan_low_ram_geometry_and_tight_vram():
    p = plan_low_ram(num_layers=24, num_experts=32, cache_size=256, prefill_overlap=True, top_k=4, decode_target="hybrid")
    assert p.prefill_overlap is True
    assert p.stage_slots == 64
    assert p.exclusive_slots == 192
    assert p.vram_resident + p.ring_cap == p.exclusive_slots
    assert p.vram_resident + p.dram_resident == 24 * 32
    assert p.dram_total == p.dram_resident + p.ring_cap
    assert p.dram_total < 24 * 32
    assert sum(p.vram_per_layer) == p.vram_resident

    # Tight VRAM (< 3*E) auto-disables overlap so exclusive VRAM retains slots.
    tight = plan_low_ram(num_layers=43, num_experts=256, cache_size=600, prefill_overlap=True, top_k=6, decode_target="hybrid")
    assert tight.prefill_overlap is False
    assert tight.stage_slots == 256
    assert tight.exclusive_slots == 344
    assert tight.vram_resident > 300
    assert tight.dram_total < 43 * 256

    with pytest.raises(ValueError, match="moe_cache_size"):
        plan_low_ram(num_layers=4, num_experts=16, cache_size=16, prefill_overlap=False, top_k=2)


def _bf16_pieces(num_layers: int, num_experts: int, H: int, I: int, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    raw = []
    for l in range(num_layers):
        gu = torch.randn(num_experts, 2 * I, H, dtype=torch.bfloat16, generator=g) * 0.05
        dn = torch.randn(num_experts, H, I, dtype=torch.bfloat16, generator=g) * 0.05
        raw.append((gu, dn))
    return raw


def _iter_pieces(raw):
    for l, (gu, dn) in enumerate(raw):
        yield l, 0, gu.shape[0], {"gate_up": gu, "down": dn}


def _dsfp4_pieces(num_layers: int, num_experts: int, H: int, I: int, seed: int = 77):
    g = torch.Generator().manual_seed(seed)
    raw = []
    for l in range(num_layers):
        p = {
            "gate": torch.randint(0, 256, (num_experts, I, H // 2), dtype=torch.uint8, generator=g),
            "up": torch.randint(0, 256, (num_experts, I, H // 2), dtype=torch.uint8, generator=g),
            "gate_scale": torch.randint(114, 120, (num_experts, I, H // 32), dtype=torch.uint8, generator=g),
            "up_scale": torch.randint(114, 120, (num_experts, I, H // 32), dtype=torch.uint8, generator=g),
            "down": torch.randint(0, 256, (num_experts, H, I // 2), dtype=torch.uint8, generator=g),
            "down_scale": torch.randint(114, 120, (num_experts, H, I // 32), dtype=torch.uint8, generator=g),
        }
        raw.append(p)
    return raw


def _check_all_weights_exact(cache: OffloadMoeCache, ref_banks: dict[str, list[torch.Tensor]]) -> None:
    """Verify every (layer, expert) weight row in VRAM or DRAM matches reference bit-for-bit."""
    lr = cache.low_ram
    lr.verify_invariants(cache)
    slot = cache.slot_for_id.cpu()
    dram = lr.dram_slot_for_id.cpu()
    L, E = lr.plan.num_layers, lr.plan.num_experts
    for name in cache.bank_schema:
        vram_cpu = cache.bank_caches[name].cpu()
        dram_cpu = lr.dram_tensors[cache.bank_schema.index(name)]
        for l in range(L):
            ref_l = ref_banks[name][l]
            for e in range(E):
                g = int(slot[l, e])
                d = int(dram[l, e])
                if g >= 0:
                    assert torch.equal(vram_cpu[g], ref_l[e]), f"VRAM mismatch {name} layer={l} e={e} slot={g}"
                if d >= 0:
                    assert torch.equal(dram_cpu[d], ref_l[e]), f"DRAM mismatch {name} layer={l} e={e} dram={d}"


@cuda
@pytest.mark.parametrize("d2h_engine", ["dma", "sm"])
@pytest.mark.parametrize("prefill_overlap", [True, False])
def test_low_ram_offload_bijection_and_prefill_parity(d2h_engine, prefill_overlap):
    device = torch.device("cuda:0")
    L, E, H, I, top_k = 6, 8, 128, 64, 2
    cache_size = 36  # stage=16 (overlap) or 8 (non-overlap), plenty of swaps!
    cfg = MoEConfig(num_experts=E, top_k=top_k, hidden=H, intermediate=I)
    method = UnquantizedMoEMethod(cfg)
    raw = _bf16_pieces(L, E, H, I)

    ref_banks = build_expert_banks(method, L, _iter_pieces(raw), device=device)
    plan = plan_low_ram(
        num_layers=L, num_experts=E, cache_size=cache_size, prefill_overlap=prefill_overlap,
        top_k=top_k, decode_target="gpu", spare_override=4,
    )
    assert plan.dram_total < L * E
    _, load_res = build_low_ram_expert_banks(method, plan, _iter_pieces(raw), device=device)

    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=cache_size, device=device,
        prefill_overlap=plan.prefill_overlap, quant_format="bf16", decode_target="gpu",
    )
    cache.set_low_ram_sources(load_res, evict_mode="concurrent", d2h_engine=d2h_engine)
    assert cache.low_ram.d2h_engine == d2h_engine
    _check_all_weights_exact(cache, ref_banks.sources)

    # Stress 80 decode steps including steps where num_missing > ring_cap (bs=4, top_k=2 -> up to 8 > 4!).
    gen = torch.Generator().manual_seed(99)
    for step in range(80):
        bs = 4 if step % 7 == 0 else 1
        for l in range(L):
            raw_ids = torch.stack([torch.randperm(E, generator=gen)[:top_k] for _ in range(bs)]).to(torch.int32).to(device)
            ids = raw_ids.clone()
            cache.ensure_experts(l, ids)
            cache.copy_missing()
            # Verify copied GPU rows match reference immediately after copy_missing!
            vgu, vdn = cache.pool_bank_views(l)
            torch.cuda.synchronize()
            for b in range(bs):
                for k in range(top_k):
                    e_id = int(raw_ids[b, k])
                    s_id = int(ids[b, k])
                    assert torch.equal(vgu[s_id].cpu(), ref_banks.sources["gate_up"][l][e_id])
                    assert torch.equal(vdn[s_id].cpu(), ref_banks.sources["down"][l][e_id])
        cache.flush_evict()
        if step in (15, 45, 79):
            # Interleaved full-layer prefill must preserve every exclusive weight and stage exact rows.
            cache.begin_prefill()
            for l in range(L):
                if cache.prefill_overlap:
                    cache.prefetch_prefill_layer(l, l)
                    if l + 1 < L:
                        cache.prefetch_prefill_layer(l + 1, l + 1)
                    gu_v, dn_v = cache.wait_prefill_layer(l, l)
                else:
                    cache.materialize_layer(l)
                    cache.copy_missing()
                    gu_v, dn_v = cache.stage_views(l, 0)
                torch.cuda.synchronize()
                assert torch.equal(gu_v.cpu(), ref_banks.sources["gate_up"][l])
                assert torch.equal(dn_v.cpu(), ref_banks.sources["down"][l])
                cache.release_prefill_layer(l, l)
            _check_all_weights_exact(cache, ref_banks.sources)
        if step == 30:
            cache.reset()
            _check_all_weights_exact(cache, ref_banks.sources)

    _check_all_weights_exact(cache, ref_banks.sources)


@cuda
@pytest.mark.parametrize("d2h_engine", ["dma", "sm"])
@pytest.mark.parametrize("evict_mode", ["post_cpu", "concurrent"])
def test_low_ram_hybrid_parity_and_cuda_graph(d2h_engine, evict_mode):
    device = torch.device("cuda:0")
    L, E, H, I, top_k = 4, 8, 512, 256, 4
    cache_size = 24
    cfg = MoEConfig(num_experts=E, top_k=top_k, hidden=H, intermediate=I, act_block=128)
    method = Mxfp4MoEMethod(cfg, requested="ds_fp4")
    raw = _dsfp4_pieces(L, E, H, I)

    def pieces():
        for l, p in enumerate(raw):
            yield l, 0, E, p

    ref_banks = build_expert_banks(method, L, pieces(), device=device)
    ref_cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=cache_size, device=device,
        prefill_overlap=False, quant_format="ds_fp4", decode_target="hybrid", hybrid_max_fetch=2,
        layout=method.layout(),
    )
    ref_cache.set_bank_sources(ref_banks.sources)
    ref_exec = CpuMoeExecutor(
        ref_cache, top_k=top_k, activation="swiglu_clamp", apply_router_weight_on_input=False,
        num_threads=4, max_tokens=2, device=device, swiglu_limit=10.0,
        layer_formats=[("ds_fp4", {"act_block": 128})] * L,
    )
    ref_cache.set_cpu_executor(ref_exec)

    plan = plan_low_ram(
        num_layers=L, num_experts=E, cache_size=cache_size, prefill_overlap=False,
        top_k=top_k, decode_target="hybrid", spare_override=4,
    )
    assert plan.dram_total < L * E
    _, load_res = build_low_ram_expert_banks(method, plan, pieces(), device=device)
    lr_cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=cache_size, device=device,
        prefill_overlap=False, quant_format="ds_fp4", decode_target="hybrid", hybrid_max_fetch=2,
        layout=method.layout(),
    )
    lr_cache.set_low_ram_sources(load_res, evict_mode=evict_mode, d2h_engine=d2h_engine)
    lr_exec = CpuMoeExecutor(
        lr_cache, top_k=top_k, activation="swiglu_clamp", apply_router_weight_on_input=False,
        num_threads=4, max_tokens=2, device=device, swiglu_limit=10.0,
        layer_formats=[("ds_fp4", {"act_block": 128})] * L,
    )
    lr_cache.set_cpu_executor(lr_exec)

    from freetoken.layers.quantization import ExpertView
    from freetoken.moe.legacy_format import canonical_role
    from types import SimpleNamespace

    fake_layer = SimpleNamespace(
        quant_method=method, activation="swiglu_clamp", limit=10.0, alpha=1.0, beta=0.0,
        apply_router_weight_on_input=False, interleaved=False, has_bias=False,
    )

    def run_step(cache, ex, x, ids_per_layer, w_per_layer):
        out = x
        for l in range(L):
            ids = ids_per_layer[l].clone()
            w = w_per_layer[l]
            gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(l, ids, w, clamp=False)
            pending = ex.decode_submit(l, out, w, cpu_ids)
            cache.copy_missing()
            views = cache.pool_bank_views(l)
            ev = ExpertView({canonical_role(n): t for n, t in zip(cache.bank_schema, views)}, slots=gpu_slots, n=None)
            gpu_out = method.apply(out, gpu_w, gpu_slots, ev, layer=fake_layer, is_prefill=False)
            out = ex.decode_sync(pending, add_to=gpu_out)
            # Keep activations O(1) across layers, like RMSNorm + residual in a real transformer.
            out = x + out * 0.1
            cache.after_hybrid_sync()
        cache.flush_evict()
        return out

    # 1. Eager multi-step parity vs baseline hybrid!
    gen = torch.Generator().manual_seed(55)
    for step in range(25):
        x = torch.randn(1, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
        ids_l = [torch.randperm(E, generator=gen)[:top_k].unsqueeze(0).to(torch.int32).to(device) for _ in range(L)]
        w_l = [torch.softmax(torch.randn(1, top_k, generator=gen), dim=-1).to(device) for _ in range(L)]
        y_ref = run_step(ref_cache, ref_exec, x, ids_l, w_l)
        y_lr = run_step(lr_cache, lr_exec, x, ids_l, w_l)
        torch.cuda.synchronize()
        torch.testing.assert_close(y_lr, y_ref, atol=2e-2, rtol=2e-2)

    lr_cache.low_ram.verify_invariants(lr_cache)

    # 2. CUDA Graph capture + multi-step replay parity!
    stream = torch.cuda.Stream(device=device)
    x_buf = torch.randn(1, H, dtype=torch.bfloat16, device=device) * 0.2
    ids_buf = [torch.arange(top_k, dtype=torch.int32, device=device).unsqueeze(0) for _ in range(L)]
    w_buf = [torch.full((1, top_k), 1.0 / top_k, dtype=torch.float32, device=device) for _ in range(L)]
    out_buf = torch.empty_like(x_buf)
    with torch.cuda.stream(stream):
        out_buf.copy_(run_step(lr_cache, lr_exec, x_buf, ids_buf, w_buf))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out_buf.copy_(run_step(lr_cache, lr_exec, x_buf, ids_buf, w_buf))
    stream.synchronize()

    for step in range(20):
        x = torch.randn(1, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
        ids_l = [torch.randperm(E, generator=gen)[:top_k].unsqueeze(0).to(torch.int32).to(device) for _ in range(L)]
        w_l = [torch.softmax(torch.randn(1, top_k, generator=gen), dim=-1).to(device) for _ in range(L)]
        y_ref = run_step(ref_cache, ref_exec, x, ids_l, w_l)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            x_buf.copy_(x)
            for l in range(L):
                ids_buf[l].copy_(ids_l[l])
                w_buf[l].copy_(w_l[l])
            g.replay()
        stream.synchronize()
        torch.testing.assert_close(out_buf, y_ref, atol=2e-2, rtol=2e-2)

    lr_cache.low_ram.verify_invariants(lr_cache)
