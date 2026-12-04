"""Tensor parallelism tests for Qwen3.5 / Qwen3.5-MoE on ParallelGroup + ShardSpec."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from freetoken.distributed import (
    AxisShard,
    HeadShard,
    ParallelGroup,
    ParallelState,
    SegmentedShard,
    collect_shard_specs,
    parallel_state,
    shard_weights,
)
from freetoken.layers import LinearQKVMerged
from freetoken.layers.quantization.moe import Interval
from freetoken.utils.hf import RawConfigShim


@pytest.fixture(autouse=True)
def _cpu_rope_device():
    from freetoken.layers import rotary

    saved = rotary._ROPE_DEVICE
    rotary.set_rope_device(torch.device("cpu"))
    rotary.get_rope.cache_clear()
    try:
        yield
    finally:
        rotary.set_rope_device(saved)
        rotary.get_rope.cache_clear()


def _qwen3_5_hf_config(
    *,
    arch: str = "Qwen3_5MoeForConditionalGeneration",
    moe: bool = True,
    vision: bool = True,
    num_qo_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    hidden_size: int = 128,
    vocab_size: int = 256,
    linear_k_heads: int = 4,
    linear_v_heads: int = 8,
    linear_head_dim: int = 32,
    shared_intermediate: int = 128,
    moe_intermediate: int = 128,
    num_experts: int = 4,
    quantization_config: dict | None = None,
):
    text = {
        "model_type": "qwen3_5_moe_text" if moe else "qwen3_5_text",
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "hidden_act": "silu",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": num_qo_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "attn_output_gate": True,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 0.25},
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": linear_k_heads,
        "linear_num_value_heads": linear_v_heads,
        "linear_key_head_dim": linear_head_dim,
        "linear_value_head_dim": linear_head_dim,
    }
    if moe:
        text.update(
            {
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": moe_intermediate,
                "shared_expert_intermediate_size": shared_intermediate,
                "norm_topk_prob": True,
            }
        )
    else:
        text["intermediate_size"] = shared_intermediate

    cfg: dict = {"architectures": [arch], "model_type": "qwen3_5_moe" if moe else "qwen3_5"}
    if vision:
        cfg["text_config"] = text
        cfg["vision_config"] = {
            "depth": 1,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": hidden_size,
            "in_channels": 3,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        }
    else:
        cfg.update(text)
    if quantization_config is not None:
        cfg["quantization_config"] = quantization_config
    return RawConfigShim(cfg)


def test_head_shard_and_linear_qkv_merged_q_mult():
    # 2 KV heads split at tp=2 and replicate one head per rank at tp=4
    kv = torch.arange(24, dtype=torch.float32).view(4, 6)
    assert torch.equal(HeadShard(0, 2).slice(kv, 0, 2), kv[:2])
    assert torch.equal(HeadShard(0, 2).slice(kv, 1, 2), kv[2:])
    for rank in range(4):
        assert torch.equal(HeadShard(0, 2).slice(kv, rank, 4), kv[:2] if rank < 2 else kv[2:])

    # LinearQKVMerged with q_mult=2 (Qwen3.5 gated Q|K|V)
    w_q = torch.arange(1, 17, dtype=torch.float32).view(16, 1).expand(16, 4).clone()
    w_k = torch.arange(101, 105, dtype=torch.float32).view(4, 1).expand(4, 4).clone()
    w_v = torch.arange(201, 205, dtype=torch.float32).view(4, 1).expand(4, 4).clone()
    full = torch.cat([w_q, w_k, w_v], dim=0)
    for tp_size in (2, 4):
        for rank in range(tp_size):
            with parallel_state(tp=ParallelGroup(rank, tp_size)):
                qkv = LinearQKVMerged(4, head_dim=2, num_qo_heads=4, num_kv_heads=2, has_bias=False, q_mult=2)
            sharded = dict(shard_weights(qkv, [("weight", full)]))
            want_k = HeadShard(0, 2).slice(w_k, rank, tp_size)
            want_v = HeadShard(0, 2).slice(w_v, rank, tp_size)
            want = torch.cat([w_q.chunk(tp_size)[rank], want_k, want_v], dim=0)
            assert torch.equal(sharded["weight"], want)


def test_qwen3_5_moe_multimodal_meta_model_specs_keep_vision_and_routers_replicated():
    from freetoken.models.qwen3_5_moe import Qwen3_5MoeForConditionalGeneration, parse_config

    cfg = parse_config(_qwen3_5_hf_config(arch="Qwen3_5MoeForConditionalGeneration", moe=True, vision=True))
    tp = ParallelGroup(rank=1, size=2)
    shard = Interval(64, 128)
    with parallel_state(tp=tp, expert_shard=shard), torch.device("meta"):
        model = Qwen3_5MoeForConditionalGeneration(cfg)

    specs = collect_shard_specs(model)
    assert all(entry.group is tp for entry in specs.values())
    # Vision tower, routers, and norms stay replicated (not sharded)
    assert not any(k.startswith("visual.") for k in specs)
    for rep in (
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.shared_expert_gate.weight",
        "model.layers.1.self_attn.q_norm.weight",
        "model.layers.1.self_attn.k_norm.weight",
        "model.layers.0.linear_attn.norm.weight",
    ):
        assert rep not in specs

    expected = {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.linear_attn.in_proj.weight",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_up_proj.weight",
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.layers.1.self_attn.qkv_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.shared_expert.gate_up_proj.weight",
        "model.layers.1.mlp.shared_expert.down_proj.weight",
    }
    assert set(specs) == expected
    assert isinstance(specs["model.layers.0.linear_attn.in_proj.weight"].spec, SegmentedShard)
    assert isinstance(specs["model.layers.0.linear_attn.conv1d.weight"].spec, SegmentedShard)
    assert specs["model.layers.0.linear_attn.A_log"].spec == AxisShard(0)
    assert specs["model.layers.0.linear_attn.dt_bias"].spec == AxisShard(0)
    assert isinstance(specs["model.layers.1.self_attn.qkv_proj.weight"].spec, SegmentedShard)
    # Routed experts bind the rank's expert_shard interval
    for layer in model.model.layers.op_list:
        assert layer.mlp.experts.expert_shard == (shard.start, shard.stop)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_qwen3_5_dense_reader_and_shard_weights_parity(tp_size):
    """Pack checkpoint projections through _DenseReader, slice via shard_weights, and verify every
    segment bit-for-bit against slicing the individual checkpoint parts directly."""
    from freetoken.models.qwen3_5_moe import parse_config
    from freetoken.models.qwen3_5_moe.model import Qwen3_5DecoderLayer
    from freetoken.models.qwen3_5_moe.weight import _DenseReader
    from freetoken.models.register import get_model_spec

    cfg = parse_config(_qwen3_5_hf_config(arch="Qwen3_5MoeForCausalLM", moe=True, vision=False))
    spec = get_model_spec("Qwen3_5MoeForCausalLM")
    H = cfg.hidden_size
    g = cfg.linear_attention_group()
    kd, vd, nv = g.num_key_heads * g.key_head_dim, g.num_value_heads * g.value_head_dim, g.num_value_heads
    gen = torch.Generator().manual_seed(11)

    lin, attn, mlp = "model.layers.0.linear_attn", "model.layers.1.self_attn", "model.layers.0.mlp.shared_expert"
    parts = {
        "q": torch.randn(kd, H, generator=gen),
        "k": torch.randn(kd, H, generator=gen),
        "v": torch.randn(vd, H, generator=gen),
        "z": torch.randn(vd, H, generator=gen),
        "b": torch.randn(nv, H, generator=gen),
        "a": torch.randn(nv, H, generator=gen),
        "cq": torch.randn(kd, 1, 4, generator=gen),
        "ck": torch.randn(kd, 1, 4, generator=gen),
        "cv": torch.randn(vd, 1, 4, generator=gen),
        "A_log": torch.randn(nv, generator=gen),
        "dt_bias": torch.randn(nv, generator=gen),
        "aq": torch.randn(2 * cfg.num_qo_heads * cfg.head_dim, H, generator=gen),
        "ak": torch.randn(cfg.num_kv_heads * cfg.head_dim, H, generator=gen),
        "av": torch.randn(cfg.num_kv_heads * cfg.head_dim, H, generator=gen),
        "gate": torch.randn(cfg.shared_expert_intermediate_size, H, generator=gen),
        "up": torch.randn(cfg.shared_expert_intermediate_size, H, generator=gen),
    }
    ckpt = {
        f"{lin}.in_proj_qkv.weight": torch.cat([parts["q"], parts["k"], parts["v"]], dim=0),
        f"{lin}.in_proj_z.weight": parts["z"],
        f"{lin}.in_proj_b.weight": parts["b"],
        f"{lin}.in_proj_a.weight": parts["a"],
        f"{lin}.conv1d.weight": torch.cat([parts["cq"], parts["ck"], parts["cv"]], dim=0),
        f"{lin}.A_log": parts["A_log"],
        f"{lin}.dt_bias": parts["dt_bias"],
        f"{attn}.q_proj.weight": parts["aq"],
        f"{attn}.k_proj.weight": parts["ak"],
        f"{attn}.v_proj.weight": parts["av"],
        f"{mlp}.gate_proj.weight": parts["gate"],
        f"{mlp}.up_proj.weight": parts["up"],
    }
    reader = _DenseReader(None, spec)
    packed: dict[str, torch.Tensor] = {}
    for name, tensor in ckpt.items():
        emitted = reader.add(name, tensor)
        if emitted is None:
            packed[name] = tensor
        else:
            packed.update(emitted)
    assert not reader.pending

    for rank in range(tp_size):
        with parallel_state(tp=ParallelGroup(rank, tp_size)), torch.device("meta"):
            gdn_layer = Qwen3_5DecoderLayer(cfg, 0, prefix="model.layers.0")
            full_layer = Qwen3_5DecoderLayer(cfg, 1, prefix="model.layers.1")
        # Build a BaseOP wrapper matching the model.layers.* key prefix
        from freetoken.layers import BaseOP, OPList

        class _Wrap(BaseOP):
            def __init__(self):
                self.model = SimpleNamespace()

        wrap = _Wrap()
        wrap.model = BaseOP()
        wrap.model.layers = OPList([gdn_layer, full_layer])
        sliced = dict(shard_weights(wrap, packed.items()))

        op = gdn_layer.linear_attn
        got_in = torch.split(sliced[f"{lin}.in_proj.weight"], list(op._qkv_split.values()) + op._in_proj_split[1:], dim=0)
        for got, key in zip(got_in, ("q", "k", "v", "z", "b", "a")):
            assert torch.equal(got, parts[key].chunk(tp_size, dim=0)[rank])

        got_conv = torch.split(sliced[f"{lin}.conv1d.weight"], list(op._qkv_split.values()), dim=0)
        for got, key in zip(got_conv, ("cq", "ck", "cv")):
            assert torch.equal(got, parts[key].chunk(tp_size, dim=0)[rank])

        assert torch.equal(sliced[f"{lin}.A_log"], parts["A_log"].chunk(tp_size, dim=0)[rank])
        assert torch.equal(sliced[f"{lin}.dt_bias"], parts["dt_bias"].chunk(tp_size, dim=0)[rank])

        got_q, got_k, got_v = torch.split(sliced[f"{attn}.qkv_proj.weight"], full_layer.self_attn._qkv_split, dim=0)
        assert torch.equal(got_q, parts["aq"].chunk(tp_size, dim=0)[rank])
        assert torch.equal(got_k, HeadShard(0, cfg.num_kv_heads).slice(parts["ak"], rank, tp_size))
        assert torch.equal(got_v, HeadShard(0, cfg.num_kv_heads).slice(parts["av"], rank, tp_size))

        got_gate, got_up = sliced[f"{mlp}.gate_up_proj.weight"].chunk(2, dim=0)
        assert torch.equal(got_gate, parts["gate"].chunk(tp_size, dim=0)[rank])
        assert torch.equal(got_up, parts["up"].chunk(tp_size, dim=0)[rank])


def test_qwen3_5_fp8_block_split_in_proj_shards_weights_and_scales():
    from freetoken.models.qwen3_5_moe import parse_config
    from freetoken.models.qwen3_5_moe.model import Qwen3_5DecoderLayer
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    qcfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["*in_proj_b*", "*in_proj_a*", "*mlp.gate", "*shared_expert_gate"],
    }
    hf = _qwen3_5_hf_config(
        arch="Qwen3_5MoeForCausalLM",
        moe=True,
        vision=False,
        hidden_size=256,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim=256,
        linear_k_heads=4,
        linear_v_heads=8,
        linear_head_dim=128,
        shared_intermediate=512,
        moe_intermediate=256,
        quantization_config=qcfg,
    )
    cfg = parse_config(hf)
    spec = get_model_spec("Qwen3_5MoeForCausalLM")
    object.__setattr__(cfg, "quant", checkpoint_quant_config("", hf, spec))
    object.__setattr__(cfg, "moe_strategy", "offload")
    tp = ParallelGroup(0, 2)
    with parallel_state(tp=tp, expert_shard=Interval(0, 128)), torch.device("meta"):
        gdn_layer = Qwen3_5DecoderLayer(cfg, 0, prefix="model.layers.0")

    assert gdn_layer.linear_attn._split_in_proj
    gdn_specs = collect_shard_specs(gdn_layer)
    assert "linear_attn.in_proj_qkvz.weight" in gdn_specs
    assert "linear_attn.in_proj_qkvz.weight_scale_inv" in gdn_specs
    assert "linear_attn.in_proj_ba.weight" in gdn_specs
    assert "linear_attn.out_proj.weight_scale_inv" in gdn_specs

    # Verify FP8_BLOCK scale sharding with HeadShard on LinearQKVMerged at tp=4 (KV replicated)
    full_scale = torch.arange((2 * 8 * 256 + 2 * 2 * 256) // 128 * 2, dtype=torch.bfloat16).view(-1, 2)
    for rank in range(4):
        with parallel_state(tp=ParallelGroup(rank, 4), expert_shard=Interval(0, 128)), torch.device("meta"):
            layer4 = Qwen3_5DecoderLayer(cfg, 1, prefix="model.layers.1")
        sliced = dict(shard_weights(layer4, [("self_attn.qkv_proj.weight_scale_inv", full_scale)]))
        # q has 32 scale rows -> 8 per rank; k and v each have 4 scale rows (2 heads x 2) -> 2 per rank
        assert sliced["self_attn.qkv_proj.weight_scale_inv"].shape == (8 + 2 + 2, 2)
        k_part = full_scale[32:36]
        want_k = k_part[:2] if rank < 2 else k_part[2:]
        assert torch.equal(sliced["self_attn.qkv_proj.weight_scale_inv"][8:10], want_k)


def test_qwen3_5_validate_parallel(tmp_path):
    from freetoken.models.qwen3_5_moe import parse_config
    from freetoken.models.register import checkpoint_quant_config, get_model_spec, validate_parallel

    # Qwen3.5-35B-A3B geometry passes at tp=2 and tp=4 (2 KV heads replicate at tp=4)
    cfg = parse_config(
        _qwen3_5_hf_config(
            arch="Qwen3_5MoeForConditionalGeneration",
            moe=True,
            vision=True,
            num_qo_heads=16,
            num_kv_heads=2,
            head_dim=256,
            hidden_size=2048,
            vocab_size=248320,
            linear_k_heads=16,
            linear_v_heads=32,
            linear_head_dim=128,
            shared_intermediate=512,
            moe_intermediate=512,
        )
    )
    assert validate_parallel(cfg, ParallelGroup(0, 2)) is True
    assert validate_parallel(cfg, ParallelGroup(0, 4)) is True

    # Rejects non-divisible dims
    with pytest.raises(ValueError, match="query heads"):
        validate_parallel(cfg, ParallelGroup(0, 3))

    bad_gdn = parse_config(_qwen3_5_hf_config(arch="Qwen3_5MoeForCausalLM", moe=True, vision=False, linear_k_heads=2))
    with pytest.raises(ValueError, match="GatedDeltaNet key heads"):
        validate_parallel(bad_gdn, ParallelGroup(0, 4))

    # Rejects block-FP8 projections whose per-rank width is not a multiple of 128
    qcfg = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    hf_fp8 = _qwen3_5_hf_config(
        arch="Qwen3_5MoeForCausalLM",
        moe=True,
        vision=False,
        hidden_size=256,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=64,
        linear_k_heads=4,
        linear_v_heads=8,
        linear_head_dim=64,
        shared_intermediate=128,
        moe_intermediate=256,
        quantization_config=qcfg,
    )
    cfg_fp8 = parse_config(hf_fp8)
    spec = get_model_spec("Qwen3_5MoeForCausalLM")
    object.__setattr__(cfg_fp8, "quant", checkpoint_quant_config("", hf_fp8, spec))
    with pytest.raises(ValueError, match="128-wide quant blocks"):
        validate_parallel(cfg_fp8, ParallelGroup(0, 2))

    # Rejects .ftw checkpoints on MoE and GGUF checkpoints under --tp > 1
    from freetoken.checkpoint.ftw import INDEX_NAME

    ftw_dir = tmp_path / "model.ftw"
    ftw_dir.mkdir()
    (ftw_dir / INDEX_NAME).write_text("{}")
    with pytest.raises(ValueError, match="FTW checkpoint"):
        validate_parallel(cfg, ParallelGroup(0, 2), model_path=str(ftw_dir))

    gguf_cfg = SimpleNamespace(architectures=["Qwen3_5MoeGGUFForCausalLM"])
    with pytest.raises(ValueError, match="GGUF checkpoints serve --tp 1 only"):
        validate_parallel(gguf_cfg, ParallelGroup(0, 2))


def _run_qwen3_5_moe_rank(rank: int, world_size: int, rendezvous: str, ckpt_dir: str, out_path: str):
    from datetime import timedelta

    import torch.distributed as dist
    from freetoken.attention import create_attention_backend
    from freetoken.core import Batch, Context, Req, SamplingParams, set_global_ctx
    from freetoken.distributed import (
        ParallelGroup,
        ParallelState,
        TorchDistributedImpl,
        destroy_parallel_state,
        set_parallel_state,
        set_tp_info,
        shard_weights,
    )
    from freetoken.kvcache import create_kvcache_pool
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.layers import set_rope_device
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import set_quant_config
    from freetoken.layers.quantization.moe import Interval
    from freetoken.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, iter_weights, parse_config, validate_parallel
    from freetoken.models.register import checkpoint_quant_config, get_model_spec
    from freetoken.moe.expert_banks import load_expert_banks
    from freetoken.moe.offload_cache import OffloadMoeCache, attach_offload_moe_cache
    from freetoken.moe.split_experts import SplitExperts
    from freetoken.utils import torch_dtype
    from freetoken.utils.hf import cached_load_hf_config

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=120))
    cpu_group = dist.new_group(backend="gloo")
    set_tp_info(rank=rank, size=world_size)
    tp = ParallelGroup(rank, world_size, impl=TorchDistributedImpl(group=None))
    set_parallel_state(ParallelState(tp=tp))
    set_rope_device(device)

    try:
        hf_config = cached_load_hf_config(ckpt_dir)
        config = parse_config(hf_config)
        quant = checkpoint_quant_config(ckpt_dir, hf_config, get_model_spec(config.architectures[0]))
        set_quant_config(quant)
        object.__setattr__(config, "quant", quant)
        object.__setattr__(config, "moe_strategy", "offload")
        object.__setattr__(config, "decode_target", "gpu")
        validate_parallel(tp, config, ckpt_dir)

        # Build offload engine config slice for SplitExperts.place / load_banks
        eng_cfg = SimpleNamespace(
            model_path=ckpt_dir,
            model_config=config,
            tp_info=SimpleNamespace(rank=rank, size=world_size),
            moe_strategy="offload",
            moe_prefill_hit_d2d=False,
            moe_host_pool="rank",
            moe_cpu_threads=0,
            expert_load="serial",
            use_dummy_weight=False,
            cuda_graph_bs=None,
        )
        state = ParallelState(tp=tp)
        if world_size > 1:
            state.expert_shard = Interval(0, config.moe_intermediate_size)
            set_parallel_state(state)
            with torch.device("meta"), torch_dtype(torch.bfloat16):
                probe = Qwen3_5MoeForCausalLM(config)
            probe_method = probe.model.layers.op_list[0].mlp.experts.quant_method
            split = SplitExperts.place(eng_cfg, probe_method, None, device=device, cpu_group=cpu_group)
            state.expert_shard = split.shard
        else:
            split = None
            set_parallel_state(state)

        with torch.device("meta"), torch_dtype(torch.bfloat16):
            model = Qwen3_5MoeForCausalLM(config)

        dense = iter_weights(ckpt_dir, device, include_moe_experts=False, include_non_moe=True, include_vision=False)
        if world_size > 1:
            dense = shard_weights(model, dense)
        model.load_state_dict(dict(dense))

        method = model.model.layers.op_list[0].mlp.experts.quant_method
        assert method is not None
        banks = (
            split.load_banks(eng_cfg, method, device)
            if split is not None
            else load_expert_banks(ckpt_dir, config, method=method, device=device, parallel=False)
        )
        source_runs, _ = split.slot_rows(eng_cfg, method, banks) if split is not None else (None, banks.sources)
        cache = OffloadMoeCache(
            num_layers=config.num_moe_layers,
            num_experts=config.num_experts,
            cache_size=config.num_moe_layers * config.num_experts,
            device=device,
            cache_policy="lru",
            prefill_overlap=False,
            prefill_hit_d2d=False,
            quant_format=banks.quant_format,
            decode_target="gpu",
            layout=method.layout(),
            max_slots=method.slot_limit(),
        )
        cache.set_bank_sources(banks.sources, source_runs=source_runs)
        attach_offload_moe_cache(model, cache)
        assert all(isinstance(layer.mlp.experts, OffloadMoELayer) for layer in model.model.layers.op_list)

        ctx = Context(page_size=1)
        ctx.kv_cache = create_kvcache_pool(config, num_pages=64, page_size=1, dtype=torch.bfloat16, device=device)
        ctx.page_table = torch.full((4, 64), -1, dtype=torch.int32, device=device)
        ctx.page_table[1] = torch.arange(64, dtype=torch.int32, device=device)
        ctx.linear_state_pool = LinearStatePool(
            config.linear_attention_group(), num_slots=4, dtype=torch.bfloat16, device=device, tp_size=world_size
        )
        set_global_ctx(ctx)
        ctx.attn_backend = create_attention_backend("triton", config)

        torch.manual_seed(42)
        prompt = torch.randint(0, config.vocab_size, (16,)).tolist()
        req = Req(
            input_ids=torch.tensor(prompt, dtype=torch.int32),
            table_idx=1,
            cached_len=0,
            output_len=4,
            uid=1,
            sampling_params=SamplingParams(temperature=0.0),
            cache_handle=None,
        )

        # Prefill
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.input_ids = torch.tensor(prompt, dtype=torch.int32, device=device)
        batch.positions = torch.arange(len(prompt), dtype=torch.int32, device=device)
        batch.out_loc = torch.arange(len(prompt), dtype=torch.int32, device=device)
        ctx.attn_backend.prepare_metadata(batch)
        with torch.inference_mode(), ctx.forward_batch(batch):
            prefill_logits = model.forward().float().cpu()
        req.complete_one()

        # 4 greedy decode steps
        decode_logits = []
        next_tok = int(prefill_logits[-1].argmax().item())
        for step in range(4):
            req.append_host(torch.tensor([next_tok], dtype=torch.int32))
            batch = Batch(reqs=[req], phase="decode")
            batch.padded_reqs = batch.reqs
            batch.input_ids = torch.tensor([next_tok], dtype=torch.int32, device=device)
            batch.positions = torch.tensor([len(prompt) + step], dtype=torch.int32, device=device)
            batch.out_loc = torch.tensor([len(prompt) + step], dtype=torch.int32, device=device)
            ctx.attn_backend.prepare_metadata(batch)
            with torch.inference_mode(), ctx.forward_batch(batch):
                logits = model.forward().float().cpu()
            decode_logits.append(logits)
            next_tok = int(logits[-1].argmax().item())
            req.complete_one()

        if rank == 0:
            torch.save({"prefill": prefill_logits, "decode": torch.cat(decode_logits, dim=0)}, out_path)
        dist.barrier(group=cpu_group)
    finally:
        destroy_parallel_state()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs"))
        for n in (2, 4)
    ],
)
def test_qwen3_5_moe_nccl_matches_one_gpu(tmp_path, world_size):
    """Full 2-layer Qwen3.5-MoE (GatedDeltaNet + gated QKV attention + shared & split offloaded MoE)
    produces matching prefill and decode logits on 1 GPU vs N GPUs over NCCL (N=2 splits KV heads;
    N=4 replicates KV heads via HeadShard)."""
    import safetensors.torch
    import torch.multiprocessing as mp

    H, V, E, MI, SI = 256, 256, 4, 256, 256
    QH, KVH, AHD = 8, 2, 64
    KH, VH, HD = 4, 8, 128  # fla GDN kernels expect head_dim=128
    ckpt = tmp_path / "qwen35_moe_ckpt"
    ckpt.mkdir()
    cfg_dict = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe_text",
        "hidden_size": H,
        "vocab_size": V,
        "hidden_act": "silu",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": QH,
        "num_key_value_heads": KVH,
        "head_dim": AHD,
        "attn_output_gate": True,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 256,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 0.25},
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": KH,
        "linear_num_value_heads": VH,
        "linear_key_head_dim": HD,
        "linear_value_head_dim": HD,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": MI,
        "shared_expert_intermediate_size": SI,
        "norm_topk_prob": True,
    }
    (ckpt / "config.json").write_text(json.dumps(cfg_dict))

    g = torch.Generator().manual_seed(7)

    def w(*shape, scale=0.05):
        return (torch.randn(shape, generator=g) * scale).to(torch.bfloat16)

    tensors = {
        "model.embed_tokens.weight": w(V, H, scale=0.2),
        "model.norm.weight": w(H, scale=0.05),
        "lm_head.weight": w(V, H, scale=0.2),
    }
    for layer in (0, 1):
        pre = f"model.layers.{layer}"
        tensors.update(
            {
                f"{pre}.input_layernorm.weight": w(H, scale=0.05),
                f"{pre}.post_attention_layernorm.weight": w(H, scale=0.05),
                f"{pre}.mlp.gate.weight": w(E, H, scale=0.2),
                f"{pre}.mlp.shared_expert_gate.weight": w(1, H, scale=0.1),
                f"{pre}.mlp.shared_expert.gate_proj.weight": w(SI, H),
                f"{pre}.mlp.shared_expert.up_proj.weight": w(SI, H),
                f"{pre}.mlp.shared_expert.down_proj.weight": w(H, SI),
                f"{pre}.mlp.experts.gate_up_proj": w(E, 2 * MI, H),
                f"{pre}.mlp.experts.down_proj": w(E, H, MI),
            }
        )
    gdn = "model.layers.0.linear_attn"
    tensors.update(
        {
            f"{gdn}.in_proj_qkv.weight": w(2 * KH * HD + VH * HD, H),
            f"{gdn}.in_proj_z.weight": w(VH * HD, H),
            f"{gdn}.in_proj_b.weight": w(VH, H),
            f"{gdn}.in_proj_a.weight": w(VH, H),
            f"{gdn}.conv1d.weight": w(2 * KH * HD + VH * HD, 1, 4),
            f"{gdn}.A_log": torch.empty(VH).uniform_(0.05, 4.0, generator=g).log(),
            f"{gdn}.dt_bias": torch.empty(VH).uniform_(-0.5, 0.5, generator=g),
            f"{gdn}.norm.weight": (torch.ones(HD) + torch.randn(HD, generator=g) * 0.05).to(torch.bfloat16),
            f"{gdn}.out_proj.weight": w(H, VH * HD),
        }
    )
    attn = "model.layers.1.self_attn"
    tensors.update(
        {
            f"{attn}.q_proj.weight": w(2 * QH * AHD, H),
            f"{attn}.k_proj.weight": w(KVH * AHD, H),
            f"{attn}.v_proj.weight": w(KVH * AHD, H),
            f"{attn}.o_proj.weight": w(H, QH * AHD),
            f"{attn}.q_norm.weight": w(AHD, scale=0.05),
            f"{attn}.k_norm.weight": w(AHD, scale=0.05),
        }
    )
    safetensors.torch.save_file(tensors, str(ckpt / "model.safetensors"))

    one_out = str(tmp_path / "tp1.pt")
    multi_out = str(tmp_path / f"tp{world_size}.pt")
    mp.spawn(_run_qwen3_5_moe_rank, args=(1, f"file://{tmp_path}/r1", str(ckpt), one_out), nprocs=1, join=True)
    mp.spawn(
        _run_qwen3_5_moe_rank,
        args=(world_size, f"file://{tmp_path}/r{world_size}", str(ckpt), multi_out),
        nprocs=world_size,
        join=True,
    )

    ref = torch.load(one_out)
    got = torch.load(multi_out)
    for phase in ("prefill", "decode"):
        diff = (got[phase] - ref[phase]).abs().max().item()
        scale = ref[phase].abs().max().item() + 1e-8
        assert diff / scale < 3e-2, f"{phase}: max diff {diff} vs scale {scale}"
        assert torch.equal(got[phase].argmax(-1), ref[phase].argmax(-1)), f"{phase}: argmax mismatch"
