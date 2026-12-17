"""Resident ('fused') MoE support for ds_fp4 (DeepSeek-V4 and DeepSeek-V4.1) experts.

Covers:
  - Meta-model construction for DeepSeek-V4 and DeepSeek-V4.1 under fused vs offload.
  - Bit-exact forward parity between resident MoELayer and DSV4OffloadMoELayer on
    hash-routed and bias-routed DeepSeek-V4 MoE blocks across decode, sparse prefill, and
    dense grouped-GEMM prefill.
  - CUDA graph capture and replay for resident ds_fp4 decode.
  - Dummy resident bank loading and FTW load_ftw_banks_to_device round-trip loading.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from freetoken.core import Batch, Context, get_global_ctx, set_global_ctx
from freetoken.distributed import ParallelGroup, parallel_state
from freetoken.distributed.info import set_tp_info, try_get_tp_info
from freetoken.layers import MoELayer, OffloadMoELayer, iter_moe_layers, set_rope_device
from freetoken.layers.quantization import Fp8BlockConfig, QuantKind
from freetoken.layers.quantization.moe.base import is_resident
from freetoken.layers.quantization.names import NameMap
from freetoken.models import create_model
from freetoken.models.register import get_model_spec
from freetoken.models.deepseek_v4.args import DeepseekV4Args
from freetoken.models.deepseek_v4.config import model_config_from_args as dsv4_model_config
from freetoken.models.deepseek_v4.moe import DSV4OffloadMoELayer, MoE as DSV4MoE
from freetoken.models.deepseek_v41.args import DeepseekV41Args
from freetoken.models.deepseek_v41.config import model_config_from_args as dsv41_model_config
from freetoken.moe.expert_banks import ExpertBanks, attach_resident_banks, load_expert_banks
from freetoken.moe.legacy_format import legacy_bank_names
from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.utils.torch_utils import torch_dtype

E8M0 = torch.float8_e8m0fnu


def _ensure_tp():
    if try_get_tp_info() is None:
        set_tp_info(0, 1)


def _dsfp4_quant_config(block: int, *, unquantized: tuple[str, ...] = (), name_map=None) -> Fp8BlockConfig:
    return Fp8BlockConfig(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [block, block],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        name_map=name_map,
        unquantized=unquantized,
    )


def _small_dsv4_args() -> DeepseekV4Args:
    return DeepseekV4Args(
        dim=512,
        n_layers=2,
        n_hash_layers=1,
        n_heads=8,
        head_dim=128,
        rope_head_dim=32,
        q_lora_rank=128,
        o_groups=4,
        o_lora_rank=128,
        moe_inter_dim=256,
        vocab_size=64,
        compress_ratios=(0, 0),
        n_routed_experts=16,
        n_activated_experts=4,
        swiglu_limit=7.0,
    )


def _make_dsfp4_banks(num_layers: int, E: int, H: int, I: int, device: torch.device, seed: int = 0) -> dict[str, list[torch.Tensor]]:
    g = torch.Generator(device="cpu").manual_seed(seed)

    def u8(shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g).to(device)

    return {
        "gate_up": [u8((E, 2 * I, H // 2)) for _ in range(num_layers)],
        "gate_up_scale": [u8((E, 2 * I, H // 32), 118, 134).view(E8M0) for _ in range(num_layers)],
        "down": [u8((E, H, I // 2)) for _ in range(num_layers)],
        "down_scale": [u8((E, H, I // 32), 118, 134).view(E8M0) for _ in range(num_layers)],
    }


def _init_dsv4_moe_weights(moe: DSV4MoE, seed: int, device: torch.device) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)

    def fill(t: torch.Tensor, scale: float = 0.05):
        if t.dtype == torch.int64:
            vals = torch.stack([torch.randperm(moe.experts.num_experts, generator=g)[: moe.gate.topk] for _ in range(t.shape[0])])
            t.copy_(vals.to(device))
        else:
            t.copy_((torch.randn(t.shape, generator=g) * scale).to(dtype=t.dtype, device=device))

    for t in moe.state_dict().values():
        fill(t)


def _ctx():
    try:
        return get_global_ctx()
    except AssertionError:
        ctx = Context(page_size=128)
        set_global_ctx(ctx)
        return ctx


def test_dsv4_and_dsv41_fused_build_resident_mxfp4_moe_layers():
    _ensure_tp()
    set_rope_device(torch.device("cpu"))

    v4_args = _small_dsv4_args()
    v4_cfg = dsv4_model_config(v4_args, max_position=1024)
    v4_spec = get_model_spec("DeepseekV4ForCausalLM")
    v4_quant = _dsfp4_quant_config(128, unquantized=v4_spec.unquantized_modules, name_map=NameMap(v4_spec.checkpoint_roots))

    with parallel_state(tp=ParallelGroup(0, 1)), torch.device("meta"), torch_dtype(torch.bfloat16):
        v4_fused = create_model(replace(v4_cfg, moe_strategy="fused", decode_target="gpu", quant=v4_quant))
        v4_offload = create_model(replace(v4_cfg, moe_strategy="offload", decode_target="gpu", quant=v4_quant))

    fused_layers = list(iter_moe_layers(v4_fused))
    offload_layers = list(iter_moe_layers(v4_offload))
    assert len(fused_layers) == v4_args.n_layers and len(offload_layers) == v4_args.n_layers
    for i, (fl, ol) in enumerate(zip(fused_layers, offload_layers)):
        assert type(fl) is MoELayer and not isinstance(fl, OffloadMoELayer)
        assert type(ol) is DSV4OffloadMoELayer
        assert fl.layer_id == i and is_resident(fl)
        assert fl.activation == "swiglu_clamp" and fl.limit == v4_args.swiglu_limit
        assert fl.quant_method.scheme.kind is QuantKind.MXFP4
        assert fl.quant_method.kernel.name == "triton"
        assert fl.quant_method.cpu_format == "ds_fp4"
        assert fl.quant_method.cfg.act_block == 128
        assert fl.state_dict() == {}

    v41_args = DeepseekV41Args(
        dim=512,
        n_layers=2,
        n_mtp_layers=0,
        n_heads=8,
        head_dim=64,
        rope_head_dim=16,
        q_lora_rank=128,
        o_groups=2,
        o_lora_rank=64,
        moe_inter_dim=256,
        vocab_size=64,
        compress_ratios=(0, 0),
        kv_source_layers=(),
        index_source_layers=(),
        engram_layer_ids=(),
        n_routed_experts=16,
        n_activated_experts=4,
        swiglu_limit=10.0,
    )
    v41_cfg = dsv41_model_config(v41_args, max_position=1024)
    v41_spec = get_model_spec("DeepseekV41ForCausalLM")
    v41_quant = _dsfp4_quant_config(32, unquantized=v41_spec.unquantized_modules, name_map=NameMap(v41_spec.checkpoint_roots))

    with parallel_state(tp=ParallelGroup(0, 1)), torch.device("meta"), torch_dtype(torch.bfloat16):
        v41_fused = create_model(replace(v41_cfg, moe_strategy="fused", decode_target="gpu", quant=v41_quant))
        v41_offload = create_model(replace(v41_cfg, moe_strategy="offload", decode_target="gpu", quant=v41_quant))

    for i, (fl, ol) in enumerate(zip(iter_moe_layers(v41_fused), iter_moe_layers(v41_offload))):
        assert type(fl) is MoELayer and not isinstance(fl, OffloadMoELayer)
        assert type(ol) is OffloadMoELayer
        assert fl.layer_id == i and is_resident(fl)
        assert fl.quant_method.cpu_format == "ds_fp4" and fl.quant_method.cfg.act_block == 32
        assert fl.state_dict() == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dsv4_moe_fused_matches_offload_across_prefill_and_decode():
    """Both hash-routed (layer 0) and bias-routed (layer 1) DeepSeek-V4 MoE blocks match offload bit-for-bit."""
    _ensure_tp()
    device = torch.device("cuda")
    args = _small_dsv4_args()
    quant = _dsfp4_quant_config(128, unquantized=("*.shared_experts.*",))

    with parallel_state(tp=ParallelGroup(0, 1)), torch.device(device), torch_dtype(torch.bfloat16):
        fused_moes = [DSV4MoE(i, args, strategy="fused", quant_config=quant, prefix=f"model.layers.{i}.ffn") for i in range(args.n_layers)]
        offload_moes = [DSV4MoE(i, args, strategy="offload", quant_config=quant, prefix=f"model.layers.{i}.ffn") for i in range(args.n_layers)]

    for i, (fm, om) in enumerate(zip(fused_moes, offload_moes)):
        assert type(fm.experts) is MoELayer and is_resident(fm.experts)
        assert type(om.experts) is DSV4OffloadMoELayer
        _init_dsv4_moe_weights(fm, seed=10 + i, device=device)
        om.load_state_dict({k: v.clone() for k, v in fm.state_dict().items()})

    # Build identical ds_fp4 banks: resident on device vs pinned host banks in OffloadMoeCache
    host_sources = _make_dsfp4_banks(args.n_layers, args.n_routed_experts, args.dim, args.moe_inter_dim, torch.device("cpu"), seed=20)
    dev_sources = {role: [t.to(device) for t in per_layer] for role, per_layer in host_sources.items()}
    attach_resident_banks([m.experts for m in fused_moes], ExpertBanks("ds_fp4", dev_sources))

    cache = OffloadMoeCache(
        num_layers=args.n_layers,
        num_experts=args.n_routed_experts,
        cache_size=args.n_layers * args.n_routed_experts,
        device=device,
        quant_format="ds_fp4",
        layout=offload_moes[0].experts.quant_method.layout(),
    )
    cache.set_bank_sources({role: [t.pin_memory() for t in per_layer] for role, per_layer in host_sources.items()})
    for om in offload_moes:
        om.experts.offload_cache = cache

    ctx = _ctx()
    for layer_id, (fused_moe, offload_moe) in enumerate(zip(fused_moes, offload_moes)):
        g = torch.Generator(device="cpu").manual_seed(30 + layer_id)
        # Decode (T=1, T=4), sparse prefill (T=2 -> slot path on offload, GEMV fallback on fused;
        # T=16 -> streaming GEMV fallback on both), and dense prefill (T=200 -> 800 routes >= 768,
        # grouped prefill GEMM on both).
        for phase, T in (("decode", 1), ("decode", 4), ("prefill", 2), ("prefill", 16), ("prefill", 200)):
            x = (torch.randn(1, T, args.dim, generator=g) * 0.1).to(dtype=torch.bfloat16, device=device)
            input_ids = torch.randint(0, args.vocab_size, (1, T), generator=g, dtype=torch.int64).to(device)
            batch = Batch(reqs=[], phase=phase)
            with ctx.forward_batch(batch), parallel_state(tp=ParallelGroup(0, 1)):
                got = fused_moe.forward(x.clone(), input_ids)
                ref = offload_moe.forward(x.clone(), input_ids)
            torch.cuda.synchronize()
            assert torch.isfinite(got).all()
            assert torch.equal(got, ref), f"layer {layer_id} {phase} T={T}: max diff {(got - ref).abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dsv4_moe_fused_decode_is_cuda_graph_capturable():
    _ensure_tp()
    device = torch.device("cuda")
    args = replace(_small_dsv4_args(), n_layers=1, n_hash_layers=0, compress_ratios=(0,))
    quant = _dsfp4_quant_config(128, unquantized=("*.shared_experts.*",))

    with parallel_state(tp=ParallelGroup(0, 1)), torch.device(device), torch_dtype(torch.bfloat16):
        moe = DSV4MoE(0, args, strategy="fused", quant_config=quant, prefix="model.layers.0.ffn")
    _init_dsv4_moe_weights(moe, seed=42, device=device)
    banks = _make_dsfp4_banks(1, args.n_routed_experts, args.dim, args.moe_inter_dim, device, seed=43)
    attach_resident_banks([moe.experts], ExpertBanks("ds_fp4", banks))

    ctx = _ctx()
    B = 4
    x_buf = torch.randn(B, 1, args.dim, dtype=torch.bfloat16, device=device) * 0.1
    ids_buf = torch.randint(0, args.vocab_size, (B, 1), dtype=torch.int64, device=device)
    batch = Batch(reqs=[], phase="decode")

    # Warmup so Triton compiles outside capture
    with ctx.forward_batch(batch), parallel_state(tp=ParallelGroup(0, 1)):
        _ = moe.forward(x_buf, ids_buf)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with ctx.forward_batch(batch), parallel_state(tp=ParallelGroup(0, 1)):
            out_buf = moe.forward(x_buf, ids_buf)

    for step in range(3):
        x_new = (torch.randn(B, 1, args.dim, generator=torch.Generator().manual_seed(100 + step)) * 0.1).to(
            dtype=torch.bfloat16, device=device
        )
        ids_new = torch.randint(0, args.vocab_size, (B, 1), generator=torch.Generator().manual_seed(200 + step)).to(device)
        x_buf.copy_(x_new)
        ids_buf.copy_(ids_new)
        graph.replay()
        with ctx.forward_batch(batch), parallel_state(tp=ParallelGroup(0, 1)):
            eager = moe.forward(x_new, ids_new)
        torch.cuda.synchronize()
        assert torch.equal(out_buf, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("act_block", [128, 32])
def test_dsfp4_resident_banks_dummy_and_ftw_roundtrip(tmp_path, act_block):
    """load_expert_banks(..., resident=True) works for both --use-dummy-weight and FTW checkpoints."""
    from freetoken.checkpoint.ftw import FTWWriter, layer_bank_entry_name

    _ensure_tp()
    device = torch.device("cuda")
    L, E, H, I, TOP_K = 2, 8, 512, 256, 2
    quant = _dsfp4_quant_config(act_block)
    mc = SimpleNamespace(num_moe_layers=L, num_experts=E)

    with parallel_state(tp=ParallelGroup(0, 1)), torch.device("meta"), torch_dtype(torch.bfloat16):
        layers = [
            MoELayer(
                num_experts=E, top_k=TOP_K, hidden_size=H, intermediate_size=I,
                activation="swiglu_clamp", limit=7.0, layer_id=i, quant_config=quant,
                prefix=f"model.layers.{i}.ffn.experts",
            )
            for i in range(L)
        ]

    # 1) Dummy resident banks
    dummy_banks = load_expert_banks(
        "", mc, method=layers[0].quant_method, device=device, dummy=True, resident=True,
        layer_methods=[l.quant_method for l in layers],
    )
    attach_resident_banks(layers, dummy_banks)
    for l in layers:
        assert all(t.is_cuda for t in l._expert_banks.values())

    ctx = _ctx()
    x = torch.randn(4, H, dtype=torch.bfloat16, device=device) * 0.1
    w = torch.full((4, TOP_K), 0.5, dtype=torch.float32, device=device)
    ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32, device=device)
    with ctx.forward_batch(Batch(reqs=[], phase="decode")), parallel_state(tp=ParallelGroup(0, 1)):
        out = layers[0].routed_forward(x, w, ids)
    assert torch.isfinite(out).all()

    # 2) FTW round-trip via load_ftw_banks_to_device -> attach_resident_banks
    raw_sources = _make_dsfp4_banks(L, E, H, I, torch.device("cpu"), seed=55)
    ftw_dir = str(tmp_path / f"ftw-{act_block}")
    writer = FTWWriter(ftw_dir)
    names = legacy_bank_names("ds_fp4")
    for role, per_layer in raw_sources.items():
        for li, tensor in enumerate(per_layer):
            writer.add_tensor(layer_bank_entry_name(names[role], li), tensor, kind="experts_bank")
    writer.finalize({"quant_format": "ds_fp4", "expert_bank_num_layers": L})

    ftw_banks = load_expert_banks(
        ftw_dir, mc, method=layers[0].quant_method, device=device, resident=True,
        layer_methods=[l.quant_method for l in layers],
    )
    assert ftw_banks.quant_format == "ds_fp4"
    attach_resident_banks(layers, ftw_banks)
    with ctx.forward_batch(Batch(reqs=[], phase="decode")), parallel_state(tp=ParallelGroup(0, 1)):
        got = [l.routed_forward(x.clone(), w, ids) for l in layers]

    # Compare against direct device copy of raw_sources
    direct = ExpertBanks("ds_fp4", {role: [t.to(device) for t in per_layer] for role, per_layer in raw_sources.items()})
    attach_resident_banks(layers, direct)
    with ctx.forward_batch(Batch(reqs=[], phase="decode")), parallel_state(tp=ParallelGroup(0, 1)):
        want = [l.routed_forward(x.clone(), w, ids) for l in layers]

    torch.cuda.synchronize()
    for g_out, w_out in zip(got, want):
        assert torch.equal(g_out, w_out)
