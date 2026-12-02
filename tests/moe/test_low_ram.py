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


def test_plan_low_ram_pools_geometry_and_safety():
    from freetoken.moe.low_ram import plan_low_ram_pools

    # 3 heterogeneous pools simulating Q6_K (2L, widest) + Q4_K (4L, mid) + Q3_K (6L, narrow) with MMQ tail pads.
    E = 16
    groups = [[0, 1], [2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]
    sizes = [12, 36, 60]
    rows = [[4096, 2048], [3072, 1536], [2048, 1024]]
    pads = [[256, 128], [128, 64], [64, 32]]
    plan = plan_low_ram_pools(
        num_layers=12,
        num_experts=E,
        pool_groups=groups,
        pool_sizes=sizes,
        bank_row_bytes=rows,
        bank_pad_bytes=pads,
        prefill_overlap=False,
        top_k=4,
        max_decode_tokens=3,  # M = 12
        decode_target="gpu",
    )
    p0, p1, p2 = plan.pools
    assert p0.is_inclusive and p0.ring_cap == 0 and p0.vram_resident == 0 and p0.dram_total == 2 * E
    assert 0 < p1.stage_slots < 12
    assert p1.stage_slots + p1.ring_cap >= 12
    assert p1.vram_resident > 0 and p1.dram_total < 4 * E
    assert p2.stage_slots == 0 and p2.ring_cap >= 12
    assert p2.vram_resident > 0 and p2.dram_total < 6 * E

    plan_hyb = plan_low_ram_pools(
        num_layers=12,
        num_experts=E,
        pool_groups=groups,
        pool_sizes=sizes,
        bank_row_bytes=rows,
        bank_pad_bytes=pads,
        prefill_overlap=False,
        top_k=4,
        max_decode_tokens=4,
        decode_target="hybrid",
    )
    assert plan_hyb.pools[2].stage_slots == 0
    assert plan_hyb.pools[2].ring_cap == 4

    plan_tight = plan_low_ram_pools(
        num_layers=12,
        num_experts=E,
        pool_groups=groups,
        pool_sizes=[12, 20, 20],
        bank_row_bytes=rows,
        bank_pad_bytes=pads,
        prefill_overlap=True,
        top_k=4,
        max_decode_tokens=1,
        decode_target="hybrid",
    )
    assert not plan_tight.prefill_overlap
    assert plan_tight.vram_resident > 0


@cuda
@pytest.mark.parametrize("prefill_overlap", [False, True])
@pytest.mark.parametrize("decode_target", ["gpu", "hybrid"])
def test_low_ram_multi_pool_raw_banks_byte_integrity(prefill_overlap, decode_target):
    """3-pool heterogeneous uint8 raw-bank cache (swallowed + partial + trailing pools + MMQ tail pads)."""
    from freetoken.moe.host_banks import HostBank, pin_banks
    from freetoken.moe.low_ram import LowRamLoadResult, alloc_low_ram_vram_slabs, plan_low_ram_pools
    from freetoken.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    L, E, TOPK = 6, 8, 3
    groups = [[0], [1, 2], [3, 4, 5]]
    pool_sizes = [6, 16, 20] if not prefill_overlap else [6, 22, 24]
    pool_shapes = [
        [(16, 32), (8, 32)],
        [(16, 24), (8, 24)],
        [(16, 16), (8, 16)],
    ]
    pool_pads = [[64, 32], [48, 32], [32, 16]]
    bank_roles = ["gate_up", "down"]
    pool_layouts = [[(torch.uint8, s0), (torch.uint8, s1)] for s0, s1 in pool_shapes]
    bank_row_bytes = [[s0[0] * s0[1], s1[0] * s1[1]] for s0, s1 in pool_shapes]

    plan = plan_low_ram_pools(
        num_layers=L,
        num_experts=E,
        pool_groups=groups,
        pool_sizes=pool_sizes,
        bank_row_bytes=bank_row_bytes,
        bank_pad_bytes=pool_pads,
        prefill_overlap=prefill_overlap,
        top_k=TOPK,
        max_decode_tokens=2,
        decode_target=decode_target,
    )
    assert plan.prefill_overlap == prefill_overlap
    assert plan.pools[0].is_inclusive
    assert plan.pools[2].stage_slots == 0 and plan.pools[2].vram_resident > 0

    gen = torch.Generator().manual_seed(1234)
    gt = {r: [] for r in bank_roles}
    layer_tags = []
    row_tail_bytes = {r: [] for r in bank_roles}
    for l in range(L):
        p = plan.pool_of_layer[l]
        s0, s1 = pool_shapes[p]
        gt["gate_up"].append(torch.randint(1, 255, (E, *s0), dtype=torch.uint8, generator=gen))
        gt["down"].append(torch.randint(1, 255, (E, *s1), dtype=torch.uint8, generator=gen))
        layer_tags.append(("ggml", f"T{p}", f"T{p}"))
        row_tail_bytes["gate_up"].append(pool_pads[p][0])
        row_tail_bytes["down"].append(pool_pads[p][1])

    vram_caches, vram_pool_views, raw_banks = alloc_low_ram_vram_slabs(
        bank_roles=bank_roles,
        pool_layouts=pool_layouts,
        pool_sizes=pool_sizes,
        pool_pad_bytes=pool_pads,
        device=device,
    )
    assert raw_banks

    pool_dram_banks = [{} for _ in range(len(groups))]
    all_hb = {}
    for p, pp in enumerate(plan.pools):
        for k, r in enumerate(bank_roles):
            hb = HostBank((pp.dram_total, *pool_shapes[p][k]), torch.uint8)
            all_hb[(p, r)] = hb
            pool_dram_banks[p][r] = hb.tensor
    for l in range(L):
        p = plan.pool_of_layer[l]
        vc = plan.vram_per_layer[l]
        vb = plan.vram_layer_base[l]
        db = plan.dram_layer_base[l]
        for r in bank_roles:
            if vc > 0:
                vram_pool_views[p][r][vb : vb + vc].copy_(gt[r][l][:vc])
            if E - vc > 0:
                pool_dram_banks[p][r][db : db + (E - vc)].copy_(gt[r][l][vc:])
    pin_banks(all_hb)

    load_res = LowRamLoadResult(
        plan=plan,
        vram_caches=vram_caches,
        dram_banks=pool_dram_banks[0],
        dram_host_banks=all_hb,
        pool_dram_banks=pool_dram_banks,
        layer_tags=layer_tags,
        row_tail_bytes=row_tail_bytes,
    )
    cache = OffloadMoeCache(
        num_layers=L,
        num_experts=E,
        cache_size=plan.cache_size,
        device=device,
        prefill_overlap=prefill_overlap,
        quant_format="gguf",
        decode_target=decode_target,
        hybrid_max_fetch=2,
        pool_of_layer=list(plan.pool_of_layer),
        pool_sizes=pool_sizes,
    )
    cache.set_low_ram_sources(load_res, evict_mode="concurrent", d2h_engine="sm")
    cache.low_ram.verify_invariants(cache)

    for step in range(20):
        for l in range(L):
            p = plan.pool_of_layer[l]
            bs = 2 if (step % 2 == 0) else 1
            ids = torch.stack([torch.randperm(E, generator=gen)[:TOPK] for _ in range(bs)]).to(torch.int32).to(device)
            orig_ids = ids.clone()
            if decode_target == "hybrid":
                w = torch.softmax(torch.randn(bs, TOPK, generator=gen), dim=-1).to(device)
                gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(l, ids, w, clamp=False)
                cache.copy_missing()
                cache.after_hybrid_sync()
                cache.flush_evict()
                torch.cuda.synchronize(device)
                views = cache.pool_bank_views(l)
                for bi in range(bs):
                    for ki in range(TOPK):
                        e = int(orig_ids[bi, ki])
                        gs = int(gpu_slots[bi, ki])
                        cs = int(cpu_ids[bi, ki])
                        if gs >= 0:
                            assert cs == -1
                            assert torch.equal(views[0][gs].cpu(), gt["gate_up"][l][e])
                            assert torch.equal(views[1][gs].cpu(), gt["down"][l][e])
                        else:
                            assert cs >= 0 and float(gpu_w[bi, ki]) == 0.0
                            assert torch.equal(pool_dram_banks[p]["gate_up"][cs], gt["gate_up"][l][e])
                            assert torch.equal(pool_dram_banks[p]["down"][cs], gt["down"][l][e])
            else:
                cache.ensure_experts(l, ids)
                cache.copy_missing()
                cache.flush_evict()
                torch.cuda.synchronize(device)
                views = cache.pool_bank_views(l)
                for bi in range(bs):
                    for ki in range(TOPK):
                        e = int(orig_ids[bi, ki])
                        gs = int(ids[bi, ki])
                        assert torch.equal(views[0][gs].cpu(), gt["gate_up"][l][e])
                        assert torch.equal(views[1][gs].cpu(), gt["down"][l][e])
    cache.low_ram.verify_invariants(cache)

    for l in range(L):
        step = cache.prefill_step(l)
        if prefill_overlap:
            cache.prefetch_prefill_layer(l, step)
            if l + 1 < L:
                cache.prefetch_prefill_layer(l + 1, step + 1)
            views = cache.wait_prefill_layer(l, step)
            buf_id = step % 2
        else:
            cache.materialize_layer(l)
            cache.copy_missing()
            views = cache.stage_views(l, 0)
            buf_id = 0
        torch.cuda.synchronize(device)
        assert torch.equal(views[0].cpu(), gt["gate_up"][l]), f"prefill gate_up mismatch at layer {l}"
        assert torch.equal(views[1].cpu(), gt["down"][l]), f"prefill down mismatch at layer {l}"
        for tail in cache._stage_tails[cache.layer_layout[l]][buf_id]:
            assert int(tail.sum().item()) == 0, f"non-zero MMQ stage tail at layer {l}"
        cache.release_prefill_layer(l, step)
    cache.low_ram.verify_invariants(cache)

    cache.reset()
    cache.low_ram.verify_invariants(cache)
    for l in range(L):
        ids = torch.arange(TOPK, dtype=torch.int32, device=device).unsqueeze(0)
        if decode_target == "hybrid":
            w = torch.full((1, TOPK), 1.0 / TOPK, device=device)
            gpu_slots, _, cpu_ids = cache.ensure_experts_hybrid(l, ids, w, clamp=False)
            cache.copy_missing()
            cache.after_hybrid_sync()
            cache.flush_evict()
            torch.cuda.synchronize(device)
            views = cache.pool_bank_views(l)
            p = plan.pool_of_layer[l]
            for ki in range(TOPK):
                gs, cs = int(gpu_slots[0, ki]), int(cpu_ids[0, ki])
                if gs >= 0:
                    assert torch.equal(views[0][gs].cpu(), gt["gate_up"][l][ki])
                else:
                    assert torch.equal(pool_dram_banks[p]["gate_up"][cs], gt["gate_up"][l][ki])
        else:
            cache.ensure_experts(l, ids)
            cache.copy_missing()
            cache.flush_evict()
            torch.cuda.synchronize(device)
            views = cache.pool_bank_views(l)
            for ki in range(TOPK):
                assert torch.equal(views[0][int(ids[0, ki])].cpu(), gt["gate_up"][l][ki])
    cache.low_ram.verify_invariants(cache)


@pytest.mark.parametrize("scaled", [False, True])
def test_low_ram_gguf_multi_pool_pread_loader(tmp_path, monkeypatch, scaled: bool) -> None:
    """Real-file multi-pool GGUF low-ram load via os.pread/preadv matches exact file bytes."""
    import numpy as np
    from freetoken.layers.quantization.ggml_types import mmq_tail_bytes, row_bytes
    from freetoken.models.gguf import experts as gguf_experts
    from freetoken.models.gguf import tensors as gguf_tensors
    from freetoken.models.gguf.reader import GgufTensorInfo
    from freetoken.engine.cache_budget import layer_slot_bytes
    from freetoken.moe.low_ram import plan_low_ram_pools
    from freetoken.moe.offload_cache import bank_layouts
    from freetoken.moe.pool_policy import group_layers
    from freetoken.third_party.gguf.constants import GGMLQuantizationType as QType

    E, H, I, first_layer = 8, 256, 256, 2
    # 4 MoE layers across 3 distinct pools: Q4_K (split), Q8_0 (fused), Q4_K (shared pool 0), F16 (float cast).
    # When scaled=True, layer 0 uses NVFP4 with per-expert .scale tensors (exercising gguf_scaled + global role).
    layer_specs = [
        (int(QType.NVFP4 if scaled else QType.Q4_K), False),
        (int(QType.Q8_0), True),
        (int(QType.NVFP4 if scaled else QType.Q4_K), False),
        (int(QType.F16), False),
    ]
    L = len(layer_specs)
    rng = np.random.default_rng(1234 if not scaled else 5678)
    blob_path = str(tmp_path / f"synth_multipool_{'scaled' if scaled else 'plain'}.gguf")

    class _FileInfo(GgufTensorInfo):
        def data(self) -> np.ndarray:
            if self.name.endswith(".weight"):
                raise AssertionError(f"mmap data() must not be touched for weight tensor {self.name}")
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                return np.frombuffer(fh.read(self.nbytes), dtype=np.uint8).copy()

    index: dict[str, GgufTensorInfo] = {}
    gt: dict[str, list[torch.Tensor]] = {"gate_up": [], "down": []}
    if scaled:
        gt["global"] = []

    with open(blob_path, "wb") as f:
        def _write(name: str, raw: np.ndarray, ggml_type: int, ne: tuple[int, ...]) -> None:
            off = f.tell()
            raw_u8 = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
            f.write(raw_u8.tobytes())
            index[name] = _FileInfo(name, blob_path, off, int(raw_u8.nbytes), ggml_type, ne, blob_path)

        for l, (qtype, fused_gu) in enumerate(layer_specs):
            blk = f"blk.{first_layer + l}"
            is_f16 = qtype == int(QType.F16)
            if is_f16:
                g = rng.standard_normal((E, I, H)).astype(np.float16)
                u = rng.standard_normal((E, I, H)).astype(np.float16)
                d = rng.standard_normal((E, H, I)).astype(np.float16)
                _write(f"{blk}.ffn_gate_exps.weight", g, qtype, (H, I, E))
                _write(f"{blk}.ffn_up_exps.weight", u, qtype, (H, I, E))
                _write(f"{blk}.ffn_down_exps.weight", d, qtype, (I, H, E))
                gt["gate_up"].append(torch.from_numpy(np.concatenate([g, u], axis=1)).to(torch.bfloat16))
                gt["down"].append(torch.from_numpy(d).to(torch.bfloat16))
            else:
                rb_h = row_bytes(qtype, H)
                rb_i = row_bytes(qtype, I)
                if fused_gu:
                    gu = rng.integers(0, 256, size=(E, 2 * I, rb_h), dtype=np.uint8)
                    _write(f"{blk}.ffn_gate_up_exps.weight", gu, qtype, (H, 2 * I, E))
                    gt["gate_up"].append(torch.from_numpy(gu.copy()))
                else:
                    g = rng.integers(0, 256, size=(E, I, rb_h), dtype=np.uint8)
                    u = rng.integers(0, 256, size=(E, I, rb_h), dtype=np.uint8)
                    _write(f"{blk}.ffn_gate_exps.weight", g, qtype, (H, I, E))
                    _write(f"{blk}.ffn_up_exps.weight", u, qtype, (H, I, E))
                    gt["gate_up"].append(torch.from_numpy(np.concatenate([g, u], axis=1).copy()))
                d = rng.integers(0, 256, size=(E, H, rb_i), dtype=np.uint8)
                _write(f"{blk}.ffn_down_exps.weight", d, qtype, (I, H, E))
                gt["down"].append(torch.from_numpy(d.copy()))

            if scaled:
                sc = torch.ones((E, 4), dtype=torch.float32)
                if qtype == int(QType.NVFP4):
                    for col, part in enumerate(("gate", "up", "down")):
                        vals = (0.5 + rng.random(E)).astype(np.float32)
                        _write(f"{blk}.ffn_{part}_exps.scale", vals, int(QType.F32), (E,))
                        sc[:, col] = torch.from_numpy(vals)
                gt["global"].append(sc)

    monkeypatch.setattr(gguf_experts, "gguf_tensor_index", lambda _p: index)
    monkeypatch.setattr(gguf_tensors, "gguf_tensor_index", lambda _p: index)

    qfmt, meta_sources, tags, tails = gguf_experts.inspect_gguf_expert_meta(blob_path, L, first_layer=first_layer)
    assert qfmt == ("gguf_scaled" if scaled else "gguf")
    assert len(tags) == L
    assert tails["gate_up"][0] == mmq_tail_bytes(layer_specs[0][0], H) > 0
    assert tails["gate_up"][3] == 0

    pool_groups = group_layers("unified", bank_layouts(meta_sources, tags), layer_slot_bytes(meta_sources))
    assert len(pool_groups) == 3
    bank_roles = list(meta_sources.keys())
    bank_row_bytes = [
        [meta_sources[r][grp[0]][0].numel() * meta_sources[r][grp[0]].element_size() for r in bank_roles]
        for grp in pool_groups
    ]
    bank_pad_bytes = [
        [max((-(-tails[r][l] // 16) * 16) for l in grp) for r in bank_roles]
        for grp in pool_groups
    ]
    # 3 pools with distinct sizes (pool 0 has 2 layers, pools 1 and 2 have 1 layer each).
    pool_sizes = [14, 10, 12]
    plan = plan_low_ram_pools(
        num_layers=L,
        num_experts=E,
        pool_groups=pool_groups,
        pool_sizes=pool_sizes,
        bank_row_bytes=bank_row_bytes,
        bank_pad_bytes=bank_pad_bytes,
        prefill_overlap=False,
        top_k=2,
        max_decode_tokens=1,
        decode_target="gpu",
    )
    assert len(plan.pools) == 3
    assert plan.pool_of_layer[0] == plan.pool_of_layer[2]
    assert len(set(plan.pool_of_layer)) == 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    banks, lr_res = gguf_experts.load_low_ram_gguf_expert_banks(
        blob_path, L, first_layer=first_layer, plan=plan, device=device
    )
    assert banks.quant_format == qfmt
    assert lr_res.pool_dram_banks is not None

    # Reconstruct typed per-pool views from lr_res.vram_caches matching OffloadMoeCache._slice_pools.
    pool_vram_views: list[dict[str, torch.Tensor]] = [{} for _ in range(len(plan.pools))]
    for k, role in enumerate(bank_roles):
        slab = lr_res.vram_caches[role]
        off = 0
        for p, grp in enumerate(pool_groups):
            ref = meta_sources[role][grp[0]]
            row_shape = tuple(ref.shape[1:])
            nbytes = pool_sizes[p] * bank_row_bytes[p][k]
            pad = bank_pad_bytes[p][k]
            pool_vram_views[p][role] = slab[off : off + nbytes].view(ref.dtype).view(pool_sizes[p], *row_shape)
            off += nbytes + pad
            if pad > 0:
                assert int(slab[off - pad : off].sum().item()) == 0, f"non-zero MMQ pad pool={p} role={role}"

    for l in range(L):
        p = plan.pool_of_layer[l]
        v_cnt = plan.vram_per_layer[l]
        v_base = plan.vram_layer_base[l]
        d_base = plan.dram_layer_base[l]
        for role in bank_roles:
            if v_cnt > 0:
                assert torch.equal(pool_vram_views[p][role][v_base : v_base + v_cnt].cpu(), gt[role][l][:v_cnt]), (
                    f"VRAM mismatch layer={l} role={role}"
                )
            if E - v_cnt > 0:
                assert torch.equal(lr_res.pool_dram_banks[p][role][d_base : d_base + (E - v_cnt)], gt[role][l][v_cnt:]), (
                    f"DRAM mismatch layer={l} role={role}"
                )

    # Also verify dummy=True path initializes global scales to 1.0 and weights to 0 without file reads.
    _, dummy_res = gguf_experts.load_low_ram_gguf_expert_banks(
        blob_path, L, first_layer=first_layer, plan=plan, device=torch.device("cpu"), dummy=True
    )
    if scaled:
        for p in range(len(plan.pools)):
            dr = plan.pools[p].dram_resident
            if dr > 0:
                assert torch.all(dummy_res.pool_dram_banks[p]["global"][:dr] == 1.0)


def test_ggml_slot_limit_and_per_pool_caps():
    """GgmlMoEKernel.slot_limit enforces MMQ/MMVQ's 32-bit block cap per pool without over-clamping wider-block pools."""
    from freetoken.layers.quantization.ggml_types import max_slots_32bit
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.gguf import GgmlMoEKernel
    from freetoken.layers.quantization.scheme import QuantKind, QuantScheme, WeightDesc
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.pool_policy import make_pools, split_slots
    from freetoken.third_party import gguf as gguf_lib

    MXFP4 = int(gguf_lib.GGMLQuantizationType.MXFP4)
    IQ3_S = int(gguf_lib.GGMLQuantizationType.IQ3_S)
    IQ4_XS = int(gguf_lib.GGMLQuantizationType.IQ4_XS)
    Q8_0 = int(gguf_lib.GGMLQuantizationType.Q8_0)
    BF16 = int(gguf_lib.GGMLQuantizationType.BF16)

    def _mk_cfg(gu_t: int, dn_t: int, hidden: int = 4096, inter: int = 2048) -> MoEConfig:
        scheme = QuantScheme(
            QuantKind.GGUF,
            WeightDesc(elem=f"ggml:{gu_t},{gu_t},{dn_t}", group=None, scale=None),
            ("gate_up", "down"),
        )
        return MoEConfig(num_experts=256, hidden=hidden, intermediate=inter, top_k=6, scheme=scheme)

    kern = GgmlMoEKernel()
    # DeepSeek-V4-Flash MXFP4 (QK=32, 4096x2048): 4096 * (4096/32) = 524,288 blocks/slot -> floor((2^31-1)/524288) = 4095
    assert kern.slot_limit(_mk_cfg(MXFP4, MXFP4)) == 4095
    assert max_slots_32bit(MXFP4, 4096, 4096) == 4095
    # GLM-5.3-Flash IQ3_S/IQ4_XS (QK=256, 4096x2048): 4096 * (4096/256) = 65,536 blocks/slot -> 32,767
    assert kern.slot_limit(_mk_cfg(IQ3_S, IQ4_XS)) == 32767
    # Pure float GGUF experts run on bf16 fused MoE (no ggml 32-bit block cap)
    assert kern.slot_limit(_mk_cfg(BF16, BF16)) is None
    # Q8_0 (QK=32) layer in mixed pool has 4095 cap
    assert kern.slot_limit(_mk_cfg(Q8_0, Q8_0)) == 4095

    # Mixed-pool GGUF: pool 0 has Q8_0 (cap 4095, 1 layer -> 288 max), pool 1 has IQ3_S (cap 32767, 39 layers -> 11232 max).
    pools = make_pools([[0], list(range(1, 40))], num_experts=288, min_num_slots=8, slot_limit=[4095, 32767])
    assert [p.max_num_slots for p in pools] == [288, 39 * 288]
    assert split_slots(6691, pools) == [168, 6523]

    # OffloadMoeCache.validate_rebuild enforces per-pool limits without rejecting pool 1 > pool 0's cap.
    cache = OffloadMoeCache.__new__(OffloadMoeCache)
    cache.num_experts = 288
    cache.max_slots = [4095, 32767]
    cache.layout = None
    cache.quant_format = "gguf"
    cache._raw_banks = False
    cache.validate_rebuild(6691, [168, 6523])
    with pytest.raises(ValueError, match="MoE slot pool 0"):
        cache.validate_rebuild(6691, [4096, 2595])
