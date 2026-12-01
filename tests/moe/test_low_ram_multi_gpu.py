"""Multi-GPU (--tp 2, rank and numa host pools) tests for --moe-low-ram."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from freetoken.layers.quantization.moe import MoEConfig
from freetoken.layers.quantization.moe.mxfp4 import Mxfp4MoEMethod
from freetoken.moe.low_ram import plan_low_ram
from freetoken.moe.placement import plan_expert_placement

two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2 CUDA GPUs",
)

L, E, H, I, TOPK = 4, 8, 512, 512, 4
CACHE_SIZE = 24  # stage=8 (non-overlap), exclusive=16 (12 resident + 4 spare) -> dram=24 of 32 (75%)


def _dsfp4_raw(seed: int = 41):
    g = torch.Generator().manual_seed(seed)
    raw = []
    for _ in range(L):
        raw.append({
            "gate": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, generator=g),
            "up": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, generator=g),
            "gate_scale": torch.randint(114, 120, (E, I, H // 32), dtype=torch.uint8, generator=g),
            "up_scale": torch.randint(114, 120, (E, I, H // 32), dtype=torch.uint8, generator=g),
            "down": torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g),
            "down_scale": torch.randint(114, 120, (E, H, I // 32), dtype=torch.uint8, generator=g),
        })
    return raw


def _tp2_low_ram_worker(
    rank: int,
    store_path: str,
    pool_mode: str,
    strategy: str,
    prefill_overlap: bool,
    evict_mode: str,
    out_path: str,
):
    import torch.distributed as dist

    from freetoken.core import Context, set_global_ctx
    from freetoken.distributed import set_tp_info
    from freetoken.distributed.plan import ExpertGroup
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import QuantConfig
    from freetoken.moe.cpu_executor import CpuMoeExecutor, physical_core_cpus
    from freetoken.moe.low_ram import plan_low_ram
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.shared_banks import load_placed_low_ram_expert_banks
    from freetoken.moe.split_experts import SplitExperts

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=f"file://{store_path}", rank=rank, world_size=2)
    try:
        set_tp_info(rank, 2)
        ctx = Context(page_size=1)
        set_global_ctx(ctx)

        cores = physical_core_cpus()
        node_cores = {0: cores[:8]} if strategy == "hybrid" else None
        # Both GPUs placed on logical node 0 so numa mode shares one wide DRAM bank + one CPU pool!
        placement = plan_expert_placement(
            I, [0, 0], mode=pool_mode, alignment=256, node_cores=node_cores, threads=3, reserve=1
        )
        split = SplitExperts(placement, rank)
        eg = ExpertGroup(2, I, shard=(split.shard.start, split.shard.stop))
        qcfg = QuantConfig.from_hf(
            {"quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4", "weight_block_size": [128, 128]}}
        )

        decode_target = "hybrid" if strategy == "hybrid" else "gpu"
        layers = [
            OffloadMoELayer(
                l, E, TOPK, H, I,
                activation="swiglu_clamp", limit=10.0,
                strategy=strategy, decode_target=decode_target,
                expert_group=eg, quant_config=qcfg, prefix=f"layers.{l}.experts",
            )
            for l in range(L)
        ]
        method = layers[0].quant_method
        cache_sz = 28 if prefill_overlap else CACHE_SIZE
        plan = plan_low_ram(
            num_layers=L, num_experts=E, cache_size=cache_sz, prefill_overlap=prefill_overlap,
            top_k=TOPK, decode_target=decode_target, spare_override=4,
        )
        assert plan.prefill_overlap == prefill_overlap
        raw = _dsfp4_raw()

        def read_pieces(want_layers):
            for l in want_layers:
                yield l, 0, E, raw[l]

        banks, load_res = load_placed_low_ram_expert_banks(
            placement, rank, method, read_pieces, plan=plan, device=device,
        )
        source_runs = split.low_ram_source_runs(method, banks)
        cache = OffloadMoeCache(
            num_layers=L, num_experts=E, cache_size=cache_sz, device=device,
            prefill_overlap=prefill_overlap, quant_format=banks.quant_format,
            decode_target=decode_target, hybrid_max_fetch=2, layout=method.layout(),
        )
        cache.set_low_ram_sources(load_res, source_runs=source_runs, evict_mode=evict_mode, d2h_engine="sm")
        for l in layers:
            l.offload_cache = cache

        executor = None
        if strategy == "hybrid":
            pool_cores = split.attach_cpu_pool(cache)
            if pool_cores is not None:
                executor = CpuMoeExecutor(
                    cache, top_k=TOPK, activation="swiglu_clamp", apply_router_weight_on_input=False,
                    num_threads=len(pool_cores), max_tokens=2, device=device, swiglu_limit=10.0,
                    layer_formats=[method.cpu_spec()] * L, core_ids=list(pool_cores),
                )
                cache.set_cpu_executor(executor)

        gen = torch.Generator().manual_seed(909)
        outputs = []
        for step in range(15):
            x = torch.randn(1, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
            out = x
            with ctx.forward_batch(SimpleNamespace(is_prefill=False)):
                for l in range(L):
                    ids = torch.randperm(E, generator=gen)[:TOPK].unsqueeze(0).to(torch.int32).to(device)
                    w = torch.softmax(torch.randn(1, TOPK, generator=gen), dim=-1).to(device)
                    y = layers[l].routed_forward(out, w, ids)
                    out = x + y * 0.1
            cache.flush_evict()
            torch.cuda.synchronize(device)
            outputs.append(out.float().cpu())

        # Interleaved full-layer prefill must also match single-GPU reference!
        x_pf = torch.randn(4, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
        pf_outs = []
        with ctx.forward_batch(SimpleNamespace(is_prefill=True)):
            for l in range(L):
                ids = torch.stack([torch.randperm(E, generator=gen)[:TOPK] for _ in range(4)]).to(torch.int32).to(device)
                w = torch.softmax(torch.randn(4, TOPK, generator=gen), dim=-1).to(device)
                y = layers[l].routed_forward(x_pf.clone(), w, ids)
                pf_outs.append(y.float().cpu())
        torch.cuda.synchronize(device)
        cache.low_ram.verify_invariants(cache)

        if rank == 0:
            torch.save((outputs, pf_outs, plan.dram_total), out_path)
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def single_gpu_reference():
    from freetoken.core import Context, get_global_ctx, set_global_ctx
    from freetoken.distributed import set_tp_info
    from freetoken.distributed.info import get_tp_info
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import QuantConfig
    from freetoken.moe.expert_banks import build_expert_banks
    from freetoken.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    try:
        get_tp_info()
    except RuntimeError:
        set_tp_info(0, 1)
    try:
        ctx = get_global_ctx()
    except AssertionError:
        ctx = Context(page_size=1)
        set_global_ctx(ctx)
    qcfg = QuantConfig.from_hf(
        {"quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4", "weight_block_size": [128, 128]}}
    )
    layers = [
        OffloadMoELayer(
            l, E, TOPK, H, I, activation="swiglu_clamp", limit=10.0,
            strategy="offload", decode_target="gpu", quant_config=qcfg, prefix=f"layers.{l}.experts",
        )
        for l in range(L)
    ]
    raw = _dsfp4_raw()
    ref_banks = build_expert_banks(layers[0].quant_method, L, ((l, 0, E, raw[l]) for l in range(L)), device=device)
    ref_cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=CACHE_SIZE, device=device,
        prefill_overlap=False, quant_format=ref_banks.quant_format, decode_target="gpu",
        layout=layers[0].quant_method.layout(),
    )
    ref_cache.set_bank_sources(ref_banks.sources)
    for l in layers:
        l.offload_cache = ref_cache

    gen = torch.Generator().manual_seed(909)
    ref_dec = []
    for _ in range(15):
        x = torch.randn(1, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
        out = x
        with ctx.forward_batch(SimpleNamespace(is_prefill=False)):
            for l in range(L):
                ids = torch.randperm(E, generator=gen)[:TOPK].unsqueeze(0).to(torch.int32).to(device)
                w = torch.softmax(torch.randn(1, TOPK, generator=gen), dim=-1).to(device)
                y = layers[l].routed_forward(out, w, ids)
                out = x + y * 0.1
        torch.cuda.synchronize(device)
        ref_dec.append(out.float().cpu())

    x_pf = torch.randn(4, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
    ref_pf = []
    with ctx.forward_batch(SimpleNamespace(is_prefill=True)):
        for l in range(L):
            ids = torch.stack([torch.randperm(E, generator=gen)[:TOPK] for _ in range(4)]).to(torch.int32).to(device)
            w = torch.softmax(torch.randn(4, TOPK, generator=gen), dim=-1).to(device)
            y = layers[l].routed_forward(x_pf.clone(), w, ids)
            torch.cuda.synchronize(device)
            ref_pf.append(y.float().cpu())
    return ref_dec, ref_pf


@two_gpus
@pytest.mark.parametrize("pool_mode", ["rank", "numa"])
@pytest.mark.parametrize("strategy", ["offload", "hybrid"])
@pytest.mark.parametrize("prefill_overlap", [False, True])
def test_low_ram_tp2_matches_single_gpu(tmp_path, single_gpu_reference, pool_mode, strategy, prefill_overlap):
    ref_dec, ref_pf = single_gpu_reference
    evict_mode = "post_cpu" if (strategy == "hybrid" and prefill_overlap) else "concurrent"
    store = str(tmp_path / f"tp2_{pool_mode}_{strategy}_{int(prefill_overlap)}")
    out_path = str(tmp_path / f"out_{pool_mode}_{strategy}_{int(prefill_overlap)}.pt")
    mp.spawn(
        _tp2_low_ram_worker,
        args=(store, pool_mode, strategy, prefill_overlap, evict_mode, out_path),
        nprocs=2,
        join=True,
    )
    tp_dec, tp_pf, dram_total = torch.load(out_path, weights_only=False)
    assert dram_total < L * E

    for step in range(15):
        torch.testing.assert_close(tp_dec[step], ref_dec[step], atol=2e-2, rtol=2e-2)
    for l in range(L):
        torch.testing.assert_close(tp_pf[l], ref_pf[l], atol=2e-2, rtol=2e-2)


def _nvfp4_raw(seed: int = 73):
    g = torch.Generator().manual_seed(seed)
    raw = []
    for _ in range(L):
        raw.append({
            "gate": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, generator=g),
            "up": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, generator=g),
            "gate_scale": (torch.rand((E, I, H // 16), generator=g) * 0.5 + 0.1).to(torch.float8_e4m3fn),
            "up_scale": (torch.rand((E, I, H // 16), generator=g) * 0.5 + 0.1).to(torch.float8_e4m3fn),
            "gate_global": torch.full((E,), 0.05, dtype=torch.float32),
            "up_global": torch.full((E,), 0.05, dtype=torch.float32),
            "down": torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g),
            "down_scale": (torch.rand((E, H, I // 16), generator=g) * 0.5 + 0.1).to(torch.float8_e4m3fn),
            "down_global": torch.full((E,), 0.05, dtype=torch.float32),
        })
    return raw


def _nvfp4_qcfg():
    from freetoken.layers.quantization import QuantConfig

    return QuantConfig.from_hf({
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "type": "float", "symmetric": True, "strategy": "tensor_group", "group_size": 16},
                    "input_activations": {"num_bits": 4, "type": "float", "symmetric": True, "strategy": "tensor_group", "group_size": 16},
                }
            },
        }
    })


def _tp2_nvfp4_worker(rank: int, store_path: str, pool_mode: str, strategy: str, out_path: str):
    import torch.distributed as dist

    from freetoken.core import Context, set_global_ctx
    from freetoken.distributed import set_tp_info
    from freetoken.distributed.plan import ExpertGroup
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.moe.cpu_executor import CpuMoeExecutor, physical_core_cpus
    from freetoken.moe.low_ram import plan_low_ram
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.moe.shared_banks import load_placed_low_ram_expert_banks
    from freetoken.moe.split_experts import SplitExperts

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=f"file://{store_path}", rank=rank, world_size=2)
    try:
        set_tp_info(rank, 2)
        ctx = Context(page_size=1)
        set_global_ctx(ctx)
        cores = physical_core_cpus()
        node_cores = {0: cores[:8]} if strategy == "hybrid" else None
        placement = plan_expert_placement(
            I, [0, 0], mode=pool_mode, alignment=256, node_cores=node_cores, threads=3, reserve=1
        )
        split = SplitExperts(placement, rank)
        eg = ExpertGroup(2, I, shard=(split.shard.start, split.shard.stop))
        qcfg = _nvfp4_qcfg()
        decode_target = "hybrid" if strategy == "hybrid" else "gpu"
        layers = [
            OffloadMoELayer(
                l, E, TOPK, H, I, activation="swiglu_clamp", limit=10.0,
                strategy=strategy, decode_target=decode_target, expert_group=eg,
                quant_config=qcfg, prefix=f"layers.{l}.experts",
            )
            for l in range(L)
        ]
        method = layers[0].quant_method
        plan = plan_low_ram(
            num_layers=L, num_experts=E, cache_size=CACHE_SIZE, prefill_overlap=False,
            top_k=TOPK, decode_target=decode_target, spare_override=4,
        )
        raw = _nvfp4_raw()
        banks, load_res = load_placed_low_ram_expert_banks(
            placement, rank, method, lambda ls: ((l, 0, E, raw[l]) for l in ls), plan=plan, device=device,
        )
        source_runs = split.low_ram_source_runs(method, banks)
        cache = OffloadMoeCache(
            num_layers=L, num_experts=E, cache_size=CACHE_SIZE, device=device,
            prefill_overlap=False, quant_format=banks.quant_format,
            decode_target=decode_target, hybrid_max_fetch=2, layout=method.layout(),
        )
        cache.set_low_ram_sources(load_res, source_runs=source_runs, evict_mode="concurrent", d2h_engine="sm")
        for l in layers:
            l.offload_cache = cache
        if strategy == "hybrid":
            pool_cores = split.attach_cpu_pool(cache)
            if pool_cores is not None:
                executor = CpuMoeExecutor(
                    cache, top_k=TOPK, activation="swiglu_clamp", apply_router_weight_on_input=False,
                    num_threads=len(pool_cores), max_tokens=2, device=device, swiglu_limit=10.0,
                    layer_formats=[method.cpu_spec()] * L, core_ids=list(pool_cores),
                )
                cache.set_cpu_executor(executor)
        gen = torch.Generator().manual_seed(909)
        outs = []
        for _ in range(12):
            x = torch.randn(1, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
            out = x
            with ctx.forward_batch(SimpleNamespace(is_prefill=False)):
                for l in range(L):
                    ids = torch.randperm(E, generator=gen)[:TOPK].unsqueeze(0).to(torch.int32).to(device)
                    w = torch.softmax(torch.randn(1, TOPK, generator=gen), dim=-1).to(device)
                    out = x + layers[l].routed_forward(out, w, ids) * 0.1
            cache.flush_evict()
            torch.cuda.synchronize(device)
            outs.append(out.float().cpu())
        cache.low_ram.verify_invariants(cache)
        if rank == 0:
            torch.save((outs, plan.dram_total), out_path)
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def single_gpu_nvfp4_reference():
    from freetoken.core import Context, get_global_ctx, set_global_ctx
    from freetoken.distributed import set_tp_info
    from freetoken.distributed.info import get_tp_info
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.moe.expert_banks import build_expert_banks
    from freetoken.moe.offload_cache import OffloadMoeCache

    device = torch.device("cuda:0")
    try:
        get_tp_info()
    except RuntimeError:
        set_tp_info(0, 1)
    try:
        ctx = get_global_ctx()
    except AssertionError:
        ctx = Context(page_size=1)
        set_global_ctx(ctx)
    qcfg = _nvfp4_qcfg()
    layers = [
        OffloadMoELayer(
            l, E, TOPK, H, I, activation="swiglu_clamp", limit=10.0,
            strategy="offload", decode_target="gpu", quant_config=qcfg, prefix=f"layers.{l}.experts",
        )
        for l in range(L)
    ]
    raw = _nvfp4_raw()
    banks = build_expert_banks(layers[0].quant_method, L, ((l, 0, E, raw[l]) for l in range(L)), device=device)
    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=CACHE_SIZE, device=device,
        prefill_overlap=False, quant_format=banks.quant_format, decode_target="gpu",
        layout=layers[0].quant_method.layout(),
    )
    cache.set_bank_sources(banks.sources)
    for l in layers:
        l.offload_cache = cache
    gen = torch.Generator().manual_seed(909)
    ref = []
    for _ in range(12):
        x = torch.randn(1, H, dtype=torch.bfloat16, generator=gen).to(device) * 0.2
        out = x
        with ctx.forward_batch(SimpleNamespace(is_prefill=False)):
            for l in range(L):
                ids = torch.randperm(E, generator=gen)[:TOPK].unsqueeze(0).to(torch.int32).to(device)
                w = torch.softmax(torch.randn(1, TOPK, generator=gen), dim=-1).to(device)
                out = x + layers[l].routed_forward(out, w, ids) * 0.1
        torch.cuda.synchronize(device)
        ref.append(out.float().cpu())
    return ref


@two_gpus
@pytest.mark.parametrize("pool_mode", ["rank", "numa"])
@pytest.mark.parametrize("strategy", ["offload", "hybrid"])
def test_low_ram_tp2_nvfp4_matches_single_gpu(tmp_path, single_gpu_nvfp4_reference, pool_mode, strategy):
    store = str(tmp_path / f"nvfp4_{pool_mode}_{strategy}")
    out_path = str(tmp_path / f"nvfp4_{pool_mode}_{strategy}.pt")
    mp.spawn(_tp2_nvfp4_worker, args=(store, pool_mode, strategy, out_path), nprocs=2, join=True)
    outs, dram_total = torch.load(out_path, weights_only=False)
    assert dram_total < L * E
    for step in range(12):
        torch.testing.assert_close(outs[step], single_gpu_nvfp4_reference[step], atol=2e-2, rtol=2e-2)
