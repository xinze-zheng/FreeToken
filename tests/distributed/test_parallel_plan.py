"""Unit tests for ParallelGroup, ParallelState, ShardSpec/shard_weights, and model validators."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from freetoken.distributed import (
    SINGLE_GROUP,
    DistributedImpl,
    ParallelGroup,
    ShardSpec,
    collect_shard_specs,
    get_parallel,
    parallel_state,
    shard_weights,
)
from freetoken.layers import (
    BaseOP,
    LinearColParallel,
    LinearColParallelMerged,
    LinearRowParallel,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from freetoken.layers.quantization import QuantConfig, QuantScheme
from freetoken.layers.quantization.moe.shard import Interval
from freetoken.layers.quantization.scheme import (
    fp8_block_scheme,
    fp8_tensor_scheme,
    gguf_scheme,
    mxfp8_scheme,
    nvfp4_scheme,
)
from freetoken.models.register import validate_parallel


class _FixedSchemeConfig(QuantConfig):
    dialect = "test"
    STORAGE = {}

    def __init__(self, scheme: QuantScheme):
        super().__init__()
        self._scheme = scheme

    def scheme_for_name(self, name: str) -> QuantScheme | None:
        return self._scheme


@dataclass
class SpyImpl(DistributedImpl):
    size: int = 2
    scale: float = 1.0
    reduce_calls: list[torch.Tensor] = field(default_factory=list)
    gather_calls: list[torch.Tensor] = field(default_factory=list)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.reduce_calls.append(x.clone())
        return x * self.scale

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        self.gather_calls.append(x.clone())
        return x.repeat(self.size, *([1] * (x.dim() - 1)))


def test_parallel_group_single_and_bind_semantics():
    x = torch.randn(3, 4)
    assert SINGLE_GROUP.is_bound and SINGLE_GROUP.is_primary()
    assert SINGLE_GROUP.all_reduce(x) is x
    assert SINGLE_GROUP.all_gather(x) is x

    # Unbound size > 1 group exposes rank/size (for meta construction) and fails closed on collectives.
    g = ParallelGroup(rank=1, size=2)
    assert not g.is_bound and not g.is_primary()
    with pytest.raises(RuntimeError, match="no bound communicator"):
        g.all_reduce(x)
    with pytest.raises(RuntimeError, match="no bound communicator"):
        g.all_gather(x)

    spy = SpyImpl(size=2, scale=3.0)
    g.bind(spy)
    assert g.is_bound
    assert torch.equal(g.all_reduce(x), x * 3.0)
    assert len(spy.reduce_calls) == 1
    # Re-binding after capture/init is refused.
    with pytest.raises(RuntimeError, match="already bound"):
        g.bind(SpyImpl())

    g.close()
    assert not g.is_bound


def test_parallel_state_context_manager_restores_state():
    with parallel_state(tp=ParallelGroup(1, 2, impl=SpyImpl()), expert_shard=Interval(64, 128)) as outer:
        assert get_parallel() is outer
        assert (get_parallel().tp.rank, get_parallel().tp.size) == (1, 2)
        assert get_parallel().expert_shard == Interval(64, 128)
        with parallel_state(tp=SINGLE_GROUP):
            assert get_parallel().tp.size == 1 and get_parallel().expert_shard is None
        assert get_parallel() is outer


def test_axis_and_segmented_shard_specs():
    t = torch.arange(24, dtype=torch.float32).view(6, 4)
    s0 = ShardSpec(0).slice(t, 0, 2)
    s1 = ShardSpec(0).slice(t, 1, 2)
    assert torch.equal(torch.cat([s0, s1], dim=0), t)
    assert s0.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()

    seg = ShardSpec(0, ((2, True), (2, True), (2, False)))
    r0 = seg.slice(t, 0, 2)
    r1 = seg.slice(t, 1, 2)
    assert torch.equal(r0, torch.cat([t[0:1], t[2:3], t[4:6]], dim=0))
    assert torch.equal(r1, torch.cat([t[1:2], t[3:4], t[4:6]], dim=0))

    with pytest.raises(ValueError, match="expected 6"):
        ShardSpec(0, ((2, True), (4, True))).slice(t[:5], 0, 2)


class _TwoLayerMLP(BaseOP):
    def __init__(self, hidden: int, inter: int):
        self.up = LinearColParallel(hidden, inter, has_bias=True)
        self.down = LinearRowParallel(inter, hidden, has_bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down.forward(torch.relu(self.up.forward(x)), reduce=False)


def test_col_and_row_parallel_numerical_parity_via_shard_weights():
    g = torch.Generator().manual_seed(7)
    hidden, inter = 32, 64
    full_weights = {
        "up.weight": torch.randn(inter, hidden, generator=g),
        "up.bias": torch.randn(inter, generator=g),
        "down.weight": torch.randn(hidden, inter, generator=g),
    }
    x = torch.randn(5, hidden, generator=g)

    with parallel_state(tp=SINGLE_GROUP):
        ref = _TwoLayerMLP(hidden, inter)
    ref.load_state_dict({k: v.clone() for k, v in full_weights.items()})
    assert collect_shard_specs(ref) == {}
    y_ref = ref.forward(x)

    partials = []
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            mod = _TwoLayerMLP(hidden, inter)
        specs = collect_shard_specs(mod)
        assert set(specs) == {"up.weight", "up.bias", "down.weight"}
        sharded = dict(shard_weights(mod, full_weights.items(), tp))
        mod.load_state_dict(sharded)
        partials.append(mod.forward(x))
    torch.testing.assert_close(partials[0] + partials[1], y_ref, rtol=1e-5, atol=1e-5)


def test_col_parallel_merged_slices_each_segment_and_kda_private_subclass():
    from freetoken.models.glm5_next.kda import _KdaInProjLinear

    g = torch.Generator().manual_seed(11)
    hidden = 16
    w_a = torch.randn(8, hidden, generator=g)
    w_b = torch.randn(12, hidden, generator=g)
    w_c = torch.randn(4, hidden, generator=g)

    # Standard LinearColParallelMerged slices every segment evenly.
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            layer = LinearColParallelMerged(hidden, [8, 12], has_bias=False)
        sharded = dict(shard_weights(layer, [("weight", torch.cat([w_a, w_b], dim=0))], tp))
        want = torch.cat([w_a.chunk(2)[rank], w_b.chunk(2)[rank]], dim=0)
        assert torch.equal(sharded["weight"], want)

    # GLM-private _KdaInProjLinear keeps replicated segments whole.
    full = torch.cat([w_a, w_b, w_c], dim=0)
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            layer = _KdaInProjLinear(hidden, ((8, True), (12, True), (4, False)))
        sharded = dict(shard_weights(layer, [("weight", full)], tp))
        want = torch.cat([w_a.chunk(2)[rank], w_b.chunk(2)[rank], w_c], dim=0)
        assert torch.equal(sharded["weight"], want)


def test_shard_weights_respects_per_layer_group():
    """A layer built on a size-1 group stays whole when the rest of the model is cut across TP."""
    class _MixedGroups(BaseOP):
        def __init__(self, g_sharded: ParallelGroup, g_replicated: ParallelGroup):
            self.sharded = LinearColParallel(8, 16, has_bias=False, group=g_sharded)
            self.replicated = LinearColParallel(8, 16, has_bias=False, group=g_replicated)

    w = torch.arange(128, dtype=torch.float32).view(16, 8)
    g2 = ParallelGroup(1, 2)
    mod = _MixedGroups(g2, SINGLE_GROUP)
    assert set(collect_shard_specs(mod)) == {"sharded.weight"}
    cut = dict(shard_weights(mod, [("sharded.weight", w), ("replicated.weight", w)], g2))
    assert torch.equal(cut["sharded.weight"], w[8:])
    assert cut["replicated.weight"] is w


_SPLIT_SCHEMES = [
    pytest.param(None, id="bf16"),
    pytest.param(fp8_block_scheme("e8m0", block=128), id="fp8_block128"),
    pytest.param(fp8_block_scheme("e8m0", block=32), id="fp8_block32"),
    pytest.param(mxfp8_scheme(), id="mxfp8"),
    pytest.param(fp8_tensor_scheme("float32", input_scale=True), id="fp8_tensor"),
    pytest.param(nvfp4_scheme(input_scale=True), id="nvfp4"),
]
_KDA_PARTS = ((512, True), (256, True), (128, False))


def _kda_in_proj(q):
    from freetoken.models.glm5_next.kda import _KdaInProjLinear

    return _KdaInProjLinear(256, _KDA_PARTS, quant_config=q, prefix="x")


# builder, layer axis it splits, (size, split) parts of the layer along that axis
_SPLIT_LAYERS = {
    "col": (lambda q: LinearColParallel(256, 512, has_bias=True, quant_config=q, prefix="x"), 0, ((512, True),)),
    "merged": (lambda q: LinearColParallelMerged(256, [512, 256], has_bias=True, quant_config=q, prefix="x"), 0, ((512, True), (256, True))),
    "kda": (_kda_in_proj, 0, _KDA_PARTS),
    "lm_head": (lambda q: ParallelLMHead(512, 256, quant_config=q, prefix="x"), 0, ((512, True),)),
    "row": (lambda q: LinearRowParallel(512, 256, has_bias=True, quant_config=q, prefix="x"), 1, ((512, True),)),
}


def _rank_rows(parts: tuple[tuple[int, bool], ...], rank: int, size: int) -> torch.Tensor:
    """Layer rows (or columns) that ``rank`` holds: its even share of each split part, all of each whole part."""
    rows, start = [], 0
    for n, split in parts:
        step = n // size if split else n
        first = start + rank * step if split else start
        rows.append(torch.arange(first, first + step))
        start += n
    return torch.cat(rows)


@pytest.mark.parametrize("kind", list(_SPLIT_LAYERS))
@pytest.mark.parametrize("scheme", _SPLIT_SCHEMES)
def test_split_linear_gives_each_rank_its_rows(scheme, kind):
    """After the cut, every tensor (packed weights and block scales too) covers exactly this rank's layer rows."""
    build, axis, parts = _SPLIT_LAYERS[kind]
    quant_cfg = _FixedSchemeConfig(scheme) if scheme is not None else None
    with parallel_state(tp=SINGLE_GROUP), torch.device("meta"):
        full = build(quant_cfg).state_dict()
    span = sum(n for n, _ in parts)
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp), torch.device("meta"):
            layer = build(quant_cfg)
        local = layer.state_dict()
        assert local.keys() == full.keys()
        want = _rank_rows(parts, rank, 2)
        marked, cut_dims = {}, {}
        for key, t in full.items():
            cut = [d for d in range(t.dim()) if local[key].shape[d] != t.shape[d]]
            assert len(cut) <= 1, key
            if cut:
                # each entry holds the first layer row it covers along the cut dim
                d = cut_dims[key] = cut[0]
                idx = torch.arange(t.shape[d]) * span // t.shape[d]
                marked[key] = idx.view([-1 if i == d else 1 for i in range(t.dim())]).expand(t.shape).contiguous()
            else:
                marked[key] = torch.arange(t.numel()).view(t.shape)
        got = dict(shard_weights(layer, list(marked.items()), tp))
        for key, t in got.items():
            assert t.shape == local[key].shape, key
            if key not in cut_dims:
                assert torch.equal(t, marked[key]), key
                continue
            d = cut_dims[key]
            first = t.movedim(d, 0).reshape(t.shape[d], -1)[:, 0]
            assert torch.equal(first, want[:: len(want) // t.shape[d]]), key


def test_gguf_linear_refuses_tp_sharding():
    quant_cfg = _FixedSchemeConfig(gguf_scheme([8]))
    with parallel_state(tp=SINGLE_GROUP), torch.device("meta"):
        LinearColParallel(256, 256, has_bias=False, quant_config=quant_cfg, prefix="col")
    with parallel_state(tp=ParallelGroup(0, 2)), torch.device("meta"):
        with pytest.raises(ValueError, match="cannot shard gguf"):
            LinearColParallel(256, 256, has_bias=False, quant_config=quant_cfg, prefix="col")


def test_vocab_embedding_and_tied_vs_untied_lm_head_shard_specs():
    tp = ParallelGroup(1, 2, impl=SpyImpl(size=2))
    with parallel_state(tp=tp), torch.device("meta"):
        embed = VocabParallelEmbedding(64, 16)
        head_untied = ParallelLMHead(64, 16, tie_word_embeddings=False)
        head_tied = ParallelLMHead(64, 16, tie_word_embeddings=True, tied_embedding=embed)
    assert set(collect_shard_specs(embed)) == {"weight"}
    assert set(collect_shard_specs(head_untied)) == {"weight"}
    assert collect_shard_specs(head_tied) == {}
    assert embed._group is tp and head_untied._group is tp and head_tied._group is tp


def test_deepseek_v4_full_multimodal_meta_model_specs():
    from freetoken.models.deepseek_v4 import DeepseekV4Args, DeepseekV4ForCausalLM, DSV4VisionConfig, model_config_from_args

    args = DeepseekV4Args(
        dim=256, n_layers=1, n_heads=8, head_dim=64, rope_head_dim=32, q_lora_rank=64, o_groups=4, o_lora_rank=128,
        moe_inter_dim=512, vocab_size=64, compress_ratios=(0,), n_routed_experts=4, n_activated_experts=2,
        vision_n_layers=1, vision_dim=64, vision_n_heads=4, vision_inter_dim=128, vision_patch_size=14,
        vision_rope_theta=10000.0, vision_downsample_ratio=2, vision_max_n_token=16, vision_min_pixels=196, vision_max_wh_ratio=2,
    )
    vc = DSV4VisionConfig(1, 64, 4, 128, 14, 10000.0, 2, 16, 196, 2, 256)
    cfg = model_config_from_args(args, max_position=1024, vision_config=vc)
    tp = ParallelGroup(0, 2, impl=SpyImpl(size=2))
    assert validate_parallel(cfg, tp) is True
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")

    with parallel_state(tp=tp, expert_shard=Interval(0, 256)), torch.device("meta"):
        model = DeepseekV4ForCausalLM(cfg)
    specs = collect_shard_specs(model)
    assert not any(k.startswith("visual.") for k in specs)
    assert set(specs) == {
        "model.embed.weight",
        "model.head.weight",
        "model.layers.0.attn.attn_sink",
        "model.layers.0.attn.wo_a",
        "model.layers.0.attn.wq_b.weight",
        "model.layers.0.attn.wo_b.weight",
        "model.layers.0.ffn.shared_experts.w1.weight",
        "model.layers.0.ffn.shared_experts.w2.weight",
        "model.layers.0.ffn.shared_experts.w3.weight",
    }
    assert model.model.layers.op_list[0].ffn.experts.expert_shard == (0, 256)


def test_glm5_next_multimodal_meta_model_specs_keep_vision_replicated():
    from freetoken.models.config import ModelConfig, RotaryConfig
    from freetoken.models.glm5_next import Glm5NextForConditionalGeneration, VisionConfig
    from freetoken.models.glm5_next.args import Glm5NextArgs

    g_args = Glm5NextArgs(
        hidden_size=128, num_heads=8, q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=0,
        v_head_dim=16, mla_nope=True, norm_eps=1e-5, max_position=1024,
        index_n_heads=4, index_head_dim=16, index_topk=16, indexer_types=("none", "kpool"), indexer_rope_interleave=False,
        index_kpool=4, index_kpool_compress=True, index_kpool_always_select_tail=True,
        linear_num_heads=8, linear_head_dim=16, linear_conv_kernel_dim=4, linear_lower_bound=-5.0,
        layer_types=("linear_attention", "indexed_attention"), mlp_layer_types=("dense", "sparse"),
        mhc=True, mhc_num_residual_streams=2, hc_eps=1e-5, mhc_sinkhorn_iterations=4, mhc_tau=1.0,
        mhc_post_mult_value=2.0, mhc_no_norm_weight=False, swiglu_limit=10.0, rope_theta=10000.0,
    )
    vc = VisionConfig(
        hidden_size=64, depth=1, num_heads=4, intermediate_size=128, projection_intermediate_size=128,
        out_hidden_size=128, in_channels=3, patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
        rms_norm_eps=1e-5, swiglu_limit=10.0, attention_bias=True,
    )
    cfg = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=1, head_dim=32, hidden_size=128, vocab_size=64,
        intermediate_size=256, hidden_act="swiglu_clamp", rms_norm_eps=1e-5, tie_word_embeddings=False,
        rotary_config=RotaryConfig(head_dim=16, rotary_dim=0, max_position=1024, base=10000.0, scaling=None),
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128, norm_topk_prob=True,
        model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"], moe_enabled=True,
        first_k_dense_replace=1, n_shared_experts=1, routed_scaling_factor=1.0, n_group=1, topk_group=1,
        swiglu_limit=10.0, vision_config=vc, glm5_args=g_args,
    )
    tp = ParallelGroup(1, 2, impl=SpyImpl(size=2))
    assert validate_parallel(cfg, tp) is True
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")

    with parallel_state(tp=tp, expert_shard=Interval(64, 128)), torch.device("meta"):
        model = Glm5NextForConditionalGeneration(cfg)
    specs = collect_shard_specs(model)
    # Vision tower (including Glm5NextVisionBlock and PatchMerger with has_bias=True) must stay replicated.
    assert not any(k.startswith("visual.") for k in specs)
    assert set(specs) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.in_proj.weight",
        "model.layers.0.self_attn.f_b_proj.weight",
        "model.layers.0.self_attn.g_b_proj.weight",
        "model.layers.0.self_attn.conv1d.weight",
        "model.layers.0.self_attn.A_log",
        "model.layers.0.self_attn.dt_bias",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.q_b_proj.weight",
        "model.layers.1.self_attn.kv_b_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
    }
    assert specs["model.layers.0.self_attn.in_proj.weight"].parts is not None
    assert specs["model.layers.0.self_attn.conv1d.weight"].parts is not None
    assert model.model.layers.op_list[1].mlp.experts.expert_shard == (64, 128)


def test_register_validate_parallel_legacy_and_validators(tmp_path):
    tp2 = ParallelGroup(0, 2)
    # Legacy families without validate_parallel return False so their own weight.py TP path runs unchanged.
    legacy_cfg = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    assert validate_parallel(legacy_cfg, tp2) is False

    # GGUF GLM-5.3 refuses tp > 1 early.
    gguf_cfg = SimpleNamespace(architectures=["Glm5NextGGUFForCausalLM"], moe_enabled=True, moe_intermediate_size=128)
    with pytest.raises(ValueError, match="GGUF"):
        validate_parallel(gguf_cfg, tp2)

    # zai-org FP8 dense GLM-5.3 checkpoint is refused early before GPU allocation.
    ckpt = tmp_path / "glm5_fp8_dense"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.language_model.layers.0.self_attn.q_b_proj.weight_scale_inv": "s0.safetensors"}})
    )
    glm_cfg = SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        moe_enabled=True,
        moe_intermediate_size=128,
        n_shared_experts=1,
        intermediate_size=256,
        vocab_size=64,
        glm5_args=SimpleNamespace(num_heads=8, linear_num_heads=8),
    )
    with pytest.raises(ValueError, match="bf16 dense weights"):
        validate_parallel(glm_cfg, tp2, model_path=str(ckpt))


def _rccl_engine_rank(rank, rendezvous):
    from freetoken.engine.engine import Engine

    torch.cuda.set_device(rank)
    tp = ParallelGroup(rank, 2)
    config = SimpleNamespace(tp_info=tp, use_pynccl=True, distributed_timeout=30,
                             distributed_addr=rendezvous, max_forward_len=1, model_config=SimpleNamespace(hidden_size=8))
    try:
        with parallel_state(tp=tp):
            cpu_group = Engine._init_communication(SimpleNamespace(dtype=torch.bfloat16, device=torch.device("cuda", rank)), config)
            value = torch.tensor([rank + 1.0], device=f"cuda:{rank}")
            assert tp.all_reduce(value).item() == 3
            assert tp.all_gather(value).tolist() == [3, 3]
            count = torch.tensor([1])
            torch.distributed.all_reduce(count, group=cpu_group)
            assert count.item() == 2
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.slow
@pytest.mark.skipif(torch.version.hip is None or torch.cuda.device_count() < 2, reason="needs two ROCm GPUs")
def test_engine_routes_gpu_and_cpu_collectives_on_rocm(tmp_path):
    torch.multiprocessing.spawn(_rccl_engine_rank, args=(f"file://{tmp_path}/rdzv",), nprocs=2)


def test_is_full_nvlink(monkeypatch):
    from freetoken import gpu_select

    assert gpu_select.is_full_nvlink(["GPU-0"]) is True
    assert gpu_select.is_full_nvlink(["GPU-0", None]) is False
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-0"]) is False

    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: None)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False

    class _FakeNVML:
        def __init__(self, p2p_map, *, init_rc=0, uuid_rc=0, p2p_rc=0, use_v2=True):
            self.p2p_map = p2p_map
            self.init_rc = init_rc
            self.uuid_rc = uuid_rc
            self.p2p_rc = p2p_rc
            self.shutdown_calls = 0
            self.init_v2_calls = 0
            self.init_v1_calls = 0
            if use_v2:
                self.nvmlInit_v2 = self._init_v2

        def _init_v2(self):
            self.init_v2_calls += 1
            return self.init_rc

        def nvmlInit(self):
            self.init_v1_calls += 1
            return self.init_rc

        def nvmlShutdown(self):
            self.shutdown_calls += 1
            return 0

        def nvmlDeviceGetHandleByUUID(self, uuid_ptr, out_ptr):
            if self.uuid_rc != 0:
                return self.uuid_rc
            idx = int(uuid_ptr.value.decode().split("-")[-1]) + 1
            out_ptr._obj.value = idx
            return 0

        def nvmlDeviceGetP2PStatus(self, h1, h2, cap, status_ptr):
            assert cap.value == 2
            if self.p2p_rc != 0:
                return self.p2p_rc
            status_ptr._obj.value = self.p2p_map[(h1.value, h2.value)]
            return 0

    full = _FakeNVML({(1, 2): 0, (1, 3): 0, (2, 3): 0})
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: full)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1", "GPU-2"]) is True
    assert full.init_v2_calls == 1 and full.init_v1_calls == 0
    assert full.shutdown_calls == 1

    v1_only = _FakeNVML({(1, 2): 0}, use_v2=False)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: v1_only)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is True
    assert v1_only.init_v1_calls == 1 and v1_only.shutdown_calls == 1

    partial = _FakeNVML({(1, 2): 0, (1, 3): 5, (2, 3): 0})
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: partial)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1", "GPU-2"]) is False
    assert partial.shutdown_calls == 1

    init_fail = _FakeNVML({(1, 2): 0}, init_rc=1)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: init_fail)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False
    assert init_fail.shutdown_calls == 0

    bad_uuid = _FakeNVML({(1, 2): 0}, uuid_rc=6)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: bad_uuid)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False
    assert bad_uuid.shutdown_calls == 1

    p2p_err = _FakeNVML({(1, 2): 0}, p2p_rc=3)
    monkeypatch.setattr(gpu_select, "_load_nvml", lambda: p2p_err)
    assert gpu_select.is_full_nvlink(["GPU-0", "GPU-1"]) is False
    assert p2p_err.shutdown_calls == 1


@pytest.mark.parametrize(
    "nvlink,override,max_buf,expected_bytes",
    [
        (False, None, 1024**3, 0),
        (True, None, 1024**3, 4096),
        (False, True, 1024**3, 4096),
        (True, False, 1024**3, 0),
        (True, None, 0, 0),
    ],
)
def test_init_pynccl_symmetric_window_gating(monkeypatch, nvlink, override, max_buf, expected_bytes):
    from freetoken import gpu_select
    from freetoken.env import ENV
    from freetoken.kernel import pynccl

    captured = []

    class _FakeWrapper:
        def __init__(self, rank, size, max_bytes, uid):
            captured.append((rank, size, max_bytes, uid))

    fake_host = SimpleNamespace(load_nccl=lambda: None, create_nccl_uid=lambda: b"uid")
    monkeypatch.setattr(pynccl, "_get_pynccl_wrapper_cls", lambda: _FakeWrapper)
    monkeypatch.setattr(pynccl, "host", lambda: fake_host)
    monkeypatch.setattr(ENV.PYNCCL_SYMMETRIC, "value", override)
    monkeypatch.setattr(ENV.PYNCCL_MAX_BUFFER_SIZE, "value", max_buf)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(gpu_select, "gpu_identity", lambda idx: {"uuid": f"GPU-{idx}"})
    monkeypatch.setattr(gpu_select, "is_full_nvlink", lambda uuids: nvlink)

    gather_calls = 0

    def _fake_all_gather(out, obj, group=None):
        nonlocal gather_calls
        gather_calls += 1
        out[:] = ["GPU-0", "GPU-1"]

    bcast_state = {}

    def _fake_bcast(payload, src=0, group=None):
        if payload[0] is not None:
            bcast_state["payload"] = list(payload)
        else:
            payload[:] = bcast_state["payload"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", _fake_bcast)

    pynccl.init_pynccl(tp_rank=0, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)
    pynccl.init_pynccl(tp_rank=1, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)
    assert gather_calls == 2
    assert captured == [(0, 2, expected_bytes, b"uid"), (1, 2, expected_bytes, b"uid")]


def test_init_pynccl_broadcasts_rank0_effective_size_even_with_per_rank_mismatch(monkeypatch):
    from freetoken import gpu_select
    from freetoken.env import ENV
    from freetoken.kernel import pynccl

    captured = []

    class _FakeWrapper:
        def __init__(self, rank, size, max_bytes, uid):
            captured.append((rank, size, max_bytes, uid))

    fake_host = SimpleNamespace(load_nccl=lambda: None, create_nccl_uid=lambda: b"uid")
    monkeypatch.setattr(pynccl, "_get_pynccl_wrapper_cls", lambda: _FakeWrapper)
    monkeypatch.setattr(pynccl, "host", lambda: fake_host)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(gpu_select, "gpu_identity", lambda idx: {"uuid": f"GPU-{idx}"})
    monkeypatch.setattr(gpu_select, "is_full_nvlink", lambda uuids: False)

    gather_calls = 0

    def _fake_all_gather(out, obj, group=None):
        nonlocal gather_calls
        gather_calls += 1
        out[:] = ["GPU-0", "GPU-1"]

    bcast_state = {}

    def _fake_bcast(payload, src=0, group=None):
        if payload[0] is not None:
            bcast_state["payload"] = list(payload)
        else:
            payload[:] = bcast_state["payload"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", _fake_bcast)

    # Rank 0 forces symmetric on with 4096 bytes; rank 1 has MAX_BUFFER_SIZE=0 and no override.
    # Both ranks must still enter all_gather_object and receive rank 0's final effective size.
    monkeypatch.setattr(ENV.PYNCCL_SYMMETRIC, "value", True)
    monkeypatch.setattr(ENV.PYNCCL_MAX_BUFFER_SIZE, "value", 1024**3)
    pynccl.init_pynccl(tp_rank=0, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)

    monkeypatch.setattr(ENV.PYNCCL_SYMMETRIC, "value", None)
    monkeypatch.setattr(ENV.PYNCCL_MAX_BUFFER_SIZE, "value", 0)
    pynccl.init_pynccl(tp_rank=1, tp_size=2, tp_cpu_group=None, max_size_bytes=4096)

    assert gather_calls == 2
    assert captured == [(0, 2, 4096, b"uid"), (1, 2, 4096, b"uid")]


def test_glm_moe_dsa_meta_model_specs_and_validator():
    from freetoken.layers import set_rope_device
    from freetoken.layers.quantization.scheme import fp8_block_scheme
    from freetoken.models.config import FullAttentionGroupConfig, ModelConfig, RotaryConfig
    from freetoken.models.glm_moe_dsa import GlmMoeDsaForCausalLM
    from freetoken.models.glm_moe_dsa.args import GlmMoeDsaArgs
    from freetoken.models.glm_moe_dsa.mlp import GlmDsaGatedMLP

    args = GlmMoeDsaArgs(
        hidden_size=128, num_heads=8, q_lora_rank=32, kv_lora_rank=64, qk_nope_head_dim=64, qk_rope_head_dim=64,
        v_head_dim=64, norm_eps=1e-5, rope_theta=10000.0, rope_interleave=True, indexer_rope_interleave=True,
        max_position=1024, index_n_heads=4, index_head_dim=64, index_topk=16, indexer_types=("full", "shared"),
    )
    rc = RotaryConfig(head_dim=128, rotary_dim=64, max_position=1024, base=10000.0, scaling=None)
    cfg = ModelConfig(
        num_layers=2, num_qo_heads=8, num_kv_heads=1, head_dim=128, hidden_size=128, vocab_size=64,
        intermediate_size=256, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=False,
        rotary_config=rc,
        attention_groups=(
            FullAttentionGroupConfig(
                name="full", layer_ids=(0, 1), num_kv_heads=1, head_dim=128, rotary_config=rc,
                mla=True, index_head_dim=64, num_index_layers=1,
            ),
        ),
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128, norm_topk_prob=True,
        model_type="glm_moe_dsa", architectures=["GlmMoeDsaForCausalLM"], moe_enabled=True,
        first_k_dense_replace=1, n_shared_experts=1, routed_scaling_factor=1.0, n_group=1, topk_group=1,
        glm_dsa_args=args,
    )
    tp2 = ParallelGroup(1, 2, impl=SpyImpl(size=2))
    assert validate_parallel(cfg, tp2) is True
    assert validate_parallel(cfg, ParallelGroup(0, 1)) is True

    # Indivisible MLA heads / dense MLP / shared expert / vocab rejected early.
    with pytest.raises(ValueError, match="MLA heads"):
        validate_parallel(cfg, ParallelGroup(0, 3))
    bad_shared = SimpleNamespace(**{**cfg.__dict__, "moe_intermediate_size": 6})
    with pytest.raises(ValueError, match="shared expert"):
        validate_parallel(bad_shared, ParallelGroup(0, 4))
    bad_dense = SimpleNamespace(**{**cfg.__dict__, "intermediate_size": 6})
    with pytest.raises(ValueError, match="dense MLPs"):
        validate_parallel(bad_dense, ParallelGroup(0, 4))
    # FP8 block alignment enforced when a sharded projection carries FP8_BLOCK.
    fp8_128 = _FixedSchemeConfig(fp8_block_scheme("float", 128))
    cfg_fp8 = SimpleNamespace(**{**cfg.__dict__, "quant": fp8_128})
    with pytest.raises(ValueError, match="fp8 blocks of 128"):
        validate_parallel(cfg_fp8, ParallelGroup(0, 2))

    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")
    set_rope_device(torch.device("cpu"))
    with parallel_state(tp=tp2, expert_shard=Interval(64, 128)), torch.device("meta"):
        model = GlmMoeDsaForCausalLM(cfg)
    specs = collect_shard_specs(model)
    # Latent projections, indexer, and router stay replicated; head/MLP/vocab projections shard.
    assert not any("indexer" in k or "q_a_proj" in k or "kv_a_proj" in k or k.endswith(".gate.weight") for k in specs)
    assert set(specs) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.kv_b_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.q_b_proj.weight",
        "model.layers.1.self_attn.kv_b_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
    }
    assert model.model.layers.op_list[1].mlp.experts.expert_shard == (64, 128)

    # GlmDsaGatedMLP TP=2 partial sums match TP=1 on CPU.
    g = torch.Generator().manual_seed(17)
    x = torch.randn(3, 32, generator=g)
    full_w = {
        "gate_proj.weight": torch.randn(64, 32, generator=g),
        "up_proj.weight": torch.randn(64, 32, generator=g),
        "down_proj.weight": torch.randn(32, 64, generator=g),
    }
    with parallel_state(tp=SINGLE_GROUP):
        ref = GlmDsaGatedMLP(32, 64)
    ref.load_state_dict({k: v.clone() for k, v in full_w.items()})
    y_ref = ref.forward(x)
    partials = []
    for rank in range(2):
        tp = ParallelGroup(rank, 2)
        with parallel_state(tp=tp):
            mod = GlmDsaGatedMLP(32, 64)
        mod.load_state_dict(dict(shard_weights(mod, full_w.items(), tp)))
        partials.append(mod.forward(x, reduce=False))
    torch.testing.assert_close(partials[0] + partials[1], y_ref, rtol=1e-5, atol=1e-5)


def test_deepseek_v41_multimodal_meta_model_specs_and_validator():
    from freetoken.layers.quantization.scheme import fp8_block_scheme
    from freetoken.models.deepseek_v41 import DeepseekV41ForCausalLM
    from freetoken.models.deepseek_v41.args import DeepseekV41Args
    from freetoken.models.deepseek_v41.config import VisionConfig, model_config_from_args
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    args = DeepseekV41Args(
        vocab_size=256, dim=128, moe_inter_dim=256, n_layers=3, n_mtp_layers=0, n_heads=8,
        n_routed_experts=4, n_shared_experts=1, n_activated_experts=2,
        q_lora_rank=64, head_dim=64, rope_head_dim=16, o_groups=4, o_lora_rank=32,
        window_size=64, compress_ratios=(0, 2, 2), kv_source_layers=(1,), index_source_layers=(1,),
        index_n_heads=2, index_head_dim=32, index_topk=8, hc_mult=2, hc_sinkhorn_iters=4,
        engram_layer_ids=(0,), engram_num_embeddings=(256,), engram_max_ngram_size=3,
        engram_vocab_size=100, engram_n_heads=2, engram_head_dim=32, engram_compressed_vocab_size=256,
    )
    vc = VisionConfig(num_hidden_layers=1, hidden_size=64, num_attention_heads=4, intermediate_size=128, patch_size=14, downsample_ratio=2)
    cfg = model_config_from_args(args, max_position=1024, vision=vc, image_token_id=255)
    tp2 = ParallelGroup(0, 2, impl=SpyImpl(size=2))
    assert validate_parallel(cfg, tp2) is True
    assert validate_parallel(cfg, ParallelGroup(0, 4)) is True

    # Indivisible output groups / shared expert / vocab / GGUF rejected early.
    with pytest.raises(ValueError, match="output groups"):
        validate_parallel(cfg, ParallelGroup(0, 8))
    gguf_cfg = SimpleNamespace(architectures=["DeepseekV41GGUFForCausalLM"], moe_enabled=True, moe_intermediate_size=256)
    with pytest.raises(ValueError, match="GGUF"):
        validate_parallel(gguf_cfg, tp2)

    # Real DeepSeek-V4.1-Flash geometry (moe_inter_dim=2304, block-32 FP8) passes at TP=2, 4, 8.
    fp8_32 = fp8_block_scheme("e8m0", 32)
    hf_real = SimpleNamespace(
        architectures=["DeepseekV41ForCausalLM"],
        quantization_config={"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
    )
    quant_real = checkpoint_quant_config(None, hf_real, get_model_spec("DeepseekV41ForCausalLM"))
    real_args = DeepseekV41Args(compress_ratios=(0,) * 40)
    real_cfg = model_config_from_args(real_args, max_position=4096)
    object.__setattr__(real_cfg, "quant", quant_real)
    for ways in (2, 4, 8):
        assert validate_parallel(real_cfg, ParallelGroup(0, ways)) is True

    # Block-32 misalignment on wo_a / shared_experts is caught early.
    bad_block_args = DeepseekV41Args(
        vocab_size=256, dim=128, moe_inter_dim=64, n_layers=3, n_mtp_layers=0, n_heads=8,
        n_routed_experts=4, n_shared_experts=1, n_activated_experts=2,
        q_lora_rank=64, head_dim=64, rope_head_dim=16, o_groups=4, o_lora_rank=32,
        window_size=64, compress_ratios=(0, 2, 2), kv_source_layers=(1,), index_source_layers=(1,),
    )
    bad_block_cfg = SimpleNamespace(**{**cfg.__dict__, "dsv41_args": bad_block_args, "quant": _FixedSchemeConfig(fp8_32)})
    with pytest.raises(ValueError, match="fp8 blocks of 32"):
        validate_parallel(bad_block_cfg, ParallelGroup(0, 4))

    # Build multimodal quantized (FP8 block-32) meta model: vision, compressor, indexer, engram, mHC stay replicated.
    object.__setattr__(cfg, "quant", quant_real)
    object.__setattr__(cfg, "moe_strategy", "offload")
    object.__setattr__(cfg, "decode_target", "gpu")
    with parallel_state(tp=tp2, expert_shard=Interval(0, 128)), torch.device("meta"):
        model = DeepseekV41ForCausalLM(cfg)
    specs = collect_shard_specs(model)
    assert not any(
        k.startswith("visual.") or "compressor" in k or "indexer" in k or "engram" in k or "hc_" in k or "wq_a" in k or "wkv" in k
        for k in specs
    )
    expected = {"model.embed.weight", "head.weight"}
    for i in range(3):
        expected.update({
            f"model.layers.{i}.attn.attn_sink",
            f"model.layers.{i}.attn.wo_a",
            f"model.layers.{i}.attn.wo_a_scale",
            f"model.layers.{i}.attn.wq_b.weight",
            f"model.layers.{i}.attn.wq_b.weight_scale_inv",
            f"model.layers.{i}.attn.wo_b.weight",
            f"model.layers.{i}.attn.wo_b.weight_scale_inv",
            f"model.layers.{i}.ffn.shared_experts.w1.weight",
            f"model.layers.{i}.ffn.shared_experts.w1.weight_scale_inv",
            f"model.layers.{i}.ffn.shared_experts.w2.weight",
            f"model.layers.{i}.ffn.shared_experts.w2.weight_scale_inv",
            f"model.layers.{i}.ffn.shared_experts.w3.weight",
            f"model.layers.{i}.ffn.shared_experts.w3.weight_scale_inv",
        })
    assert set(specs) == expected
    assert model.model.layers.op_list[0].ffn.experts.expert_shard == (0, 128)


def _run_mla_engine_rank(rank, world_size, port, model_path, prompt, decode_steps, out_path, quant_backend=None):
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine

    class _PortEngineConfig(EngineConfig):
        max_extend_tokens: int = 512

        @property
        def distributed_addr(self) -> str:
            return f"tcp://127.0.0.1:{port}"

    cfg = _PortEngineConfig(
        model_path=model_path,
        tp_info=DistributedInfo(rank=rank, size=world_size),
        dtype=torch.bfloat16,
        max_running_req=2,
        moe_strategy="offload",
        moe_cache_auto=True,
        quant_backend=quant_backend,
        cuda_graph_bs=[1],
        max_seq_len_override=512,
        num_token_override=4096,
        memory_ratio=0.45,
    )
    engine = Engine(cfg)
    try:
        dev, stream = engine.device, engine.stream
        with torch.inference_mode(), torch.cuda.stream(stream):
            L = len(prompt)
            ps = engine.config.page_size
            total_slots = -(-(L + decode_steps + 1) // ps) * ps
            locs = torch.arange(total_slots, dtype=torch.int32, device=dev)
            row = engine.page_table[0]
            row[:total_slots] = locs
            if hasattr(engine.kv_cache, "alloc_swa"):
                engine.kv_cache.alloc_swa(locs)
            req = Req(
                input_ids=torch.tensor(prompt, dtype=torch.int32),
                table_idx=0, cached_len=0, output_len=decode_steps, uid=1,
                sampling_params=SamplingParams(temperature=0.0), cache_handle=None,
            )
            batch = Batch(reqs=[req], phase="prefill")
            batch.padded_reqs = batch.reqs
            batch.input_ids = torch.tensor(prompt, dtype=torch.int32, device=dev)
            batch.positions = torch.arange(L, dtype=torch.int32, device=dev)
            batch.out_loc = row[:L]
            engine.attn_backend.prepare_metadata(batch)
            prefill_logits = engine.forward_logits(batch).float().cpu()
            req.complete_one()

            decode_logits = []
            tok = int(prefill_logits[-1].argmax().item())
            for step in range(decode_steps):
                pos = L + step
                row[pos] = pos
                req.append_host(torch.tensor([tok], dtype=torch.int32))
                b = Batch(reqs=[req], phase="decode")
                b.padded_reqs = b.reqs
                b.input_ids = torch.tensor([tok], dtype=torch.int32, device=dev)
                b.positions = torch.tensor([pos], dtype=torch.int32, device=dev)
                b.out_loc = row[pos : pos + 1]
                b.active_table_idx = torch.tensor([0], dtype=torch.int32, device=dev)
                engine.attn_backend.prepare_metadata(b)
                logits = engine.forward_logits(b).float().cpu()
                decode_logits.append(logits)
                tok = int(logits[-1].argmax().item())
                req.complete_one()
        torch.cuda.synchronize(dev)
        if rank == 0:
            torch.save({"prefill": prefill_logits[-1:], "decode": torch.cat(decode_logits, dim=0)}, out_path)
    finally:
        engine.shutdown()


def _free_tcp_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_tiny_glm_moe_dsa_nvfp4(folder):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(23)
    H, I, MI, V, E, NH = 256, 512, 512, 256, 4, 8
    QL, KVL, QN, QR, VD = 64, 64, 64, 64, 64
    IH, ID, TOPK = 16, 64, 16

    def rnd(*shape, scale=0.04, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    def nvfp4_w(out_f, in_f):
        packed = torch.randint(0, 256, (out_f, in_f // 2), generator=g, dtype=torch.uint8)
        scale = (torch.rand(out_f, in_f // 16, generator=g) * 0.5 + 0.25).to(torch.float8_e4m3fn)
        scale2 = torch.tensor(0.02, dtype=torch.float32)
        return packed, scale, scale2

    cfg = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "hidden_size": H, "intermediate_size": I, "moe_intermediate_size": MI,
        "num_hidden_layers": 2, "first_k_dense_replace": 1, "vocab_size": V,
        "num_attention_heads": NH, "num_key_value_heads": NH,
        "q_lora_rank": QL, "kv_lora_rank": KVL,
        "qk_nope_head_dim": QN, "qk_rope_head_dim": QR, "v_head_dim": VD,
        "rms_norm_eps": 1e-5, "hidden_act": "silu", "tie_word_embeddings": False,
        "max_position_embeddings": 1024, "rope_theta": 10000.0,
        "rope_interleave": True, "indexer_rope_interleave": True,
        "index_n_heads": IH, "index_head_dim": ID, "index_topk": TOPK,
        "indexer_types": ["full", "shared"],
        "n_routed_experts": E, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "norm_topk_prob": True, "routed_scaling_factor": 1.0, "n_group": 1, "topk_group": 1,
        "quantization_config": {
            "quant_method": "modelopt",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}},
            "quant_algo": "NVFP4",
            "exclude_modules": ["*self_attn*", "*shared_experts*", "*layers.0.mlp*", "*.mlp.gate", "*embed*", "*lm_head*"],
        },
    }
    t = {
        "model.embed_tokens.weight": rnd(V, H, scale=0.5),
        "model.norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "lm_head.weight": rnd(V, H),
    }
    for L in range(2):
        a = f"model.layers.{L}.self_attn"
        t[f"{a}.q_a_proj.weight"] = rnd(QL, H)
        t[f"{a}.q_a_layernorm.weight"] = torch.ones(QL, dtype=torch.bfloat16)
        t[f"{a}.q_b_proj.weight"] = rnd(NH * (QN + QR), QL)
        t[f"{a}.kv_a_proj_with_mqa.weight"] = rnd(KVL + QR, H)
        t[f"{a}.kv_a_layernorm.weight"] = torch.ones(KVL, dtype=torch.bfloat16)
        t[f"{a}.kv_b_proj.weight"] = rnd(NH * (QN + VD), KVL)
        t[f"{a}.o_proj.weight"] = rnd(H, NH * VD)
        if L == 0:
            t[f"{a}.indexer.wq_b.weight"] = rnd(IH * ID, QL)
            t[f"{a}.indexer.wk.weight"] = rnd(ID, H)
            t[f"{a}.indexer.weights_proj.weight"] = rnd(IH, H)
            t[f"{a}.indexer.k_norm.weight"] = torch.ones(ID, dtype=torch.bfloat16)
            t[f"{a}.indexer.k_norm.bias"] = torch.zeros(ID, dtype=torch.bfloat16)
        t[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        t[f"model.layers.{L}.post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        m = f"model.layers.{L}.mlp"
        if L == 0:
            t[f"{m}.gate_proj.weight"] = rnd(I, H)
            t[f"{m}.up_proj.weight"] = rnd(I, H)
            t[f"{m}.down_proj.weight"] = rnd(H, I)
        else:
            t[f"{m}.gate.weight"] = rnd(E, H)
            t[f"{m}.gate.e_score_correction_bias"] = rnd(E, scale=0.1, dtype=torch.float32)
            t[f"{m}.shared_experts.gate_proj.weight"] = rnd(MI, H)
            t[f"{m}.shared_experts.up_proj.weight"] = rnd(MI, H)
            t[f"{m}.shared_experts.down_proj.weight"] = rnd(H, MI)
            for e in range(E):
                for proj, shape in (("gate_proj", (MI, H)), ("up_proj", (MI, H)), ("down_proj", (H, MI))):
                    w, s, s2 = nvfp4_w(*shape)
                    t[f"{m}.experts.{e}.{proj}.weight"] = w
                    t[f"{m}.experts.{e}.{proj}.weight_scale"] = s
                    t[f"{m}.experts.{e}.{proj}.weight_scale_2"] = s2
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg))
    save_file(t, str(folder / "model-00001-of-00001.safetensors"))
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in t}})
    )


@pytest.mark.parametrize("world_size", [
    pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs"))
    for n in (2, 4)
])
def test_glm_moe_dsa_engine_tp_matches_one_gpu(tmp_path, world_size):
    """End-to-end Engine TP parity for GLM-5.2 (dense + NVFP4 MoE + IndexShare full/shared DSA)."""
    import torch.multiprocessing as mp

    ckpt = tmp_path / "glm52_nvfp4"
    _write_tiny_glm_moe_dsa_nvfp4(ckpt)
    prompt = torch.randint(0, 256, (28,), generator=torch.Generator().manual_seed(7)).tolist()
    # triton NVFP4 expert kernel runs on every CUDA arch (sm_89 and sm_100+).
    q_be = "moe.nvfp4=triton" if torch.cuda.get_device_capability(0)[0] < 10 else None
    out1, outn = str(tmp_path / "tp1.pt"), str(tmp_path / f"tp{world_size}.pt")
    mp.spawn(_run_mla_engine_rank, args=(1, _free_tcp_port(), str(ckpt), prompt, 3, out1, q_be), nprocs=1, join=True)
    mp.spawn(_run_mla_engine_rank, args=(world_size, _free_tcp_port(), str(ckpt), prompt, 3, outn, q_be), nprocs=world_size, join=True)
    ref, got = torch.load(out1), torch.load(outn)
    for phase in ("prefill", "decode"):
        diff = (got[phase] - ref[phase]).abs().max().item()
        scale = ref[phase].abs().max().item() + 1e-8
        assert diff / scale < 3e-2, f"GLM-5.2 {phase}: diff {diff} vs scale {scale}"
        assert torch.equal(got[phase].argmax(-1), ref[phase].argmax(-1)), f"GLM-5.2 {phase}: argmax mismatch"


@pytest.mark.parametrize("world_size", [
    pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs"))
    for n in (2, 4)
])
def test_deepseek_v41_engine_tp_matches_one_gpu(tmp_path, world_size):
    """End-to-end Engine TP parity for DeepSeek-V4.1 (FP8 block-32 dense + wo_a + MXFP4 MoE + disk Engram)."""
    import torch.multiprocessing as mp
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from tests.models.deepseek_v41.common import VOCAB, write_tiny_checkpoint

    ckpt = tmp_path / "dsv41_fp8_mxfp4"
    # 1152 = 9 * 128 (mirrors DeepSeek-V4.1's 2304 = 9 * 256): exercises non-256-aligned decode K tiles at TP=2 (576) and TP=4 (288).
    write_tiny_checkpoint(str(ckpt), seed=11, quantized=True, random_gate=True, num_attention_heads=8, o_groups=4, moe_intermediate_size=1152)
    tok = Tokenizer(models.WordLevel({f"w{i}": i for i in range(VOCAB)}, unk_token="w0"))
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(str(ckpt))
    prompt = torch.randint(3, VOCAB, (160,), generator=torch.Generator().manual_seed(9)).tolist()
    out1, outn = str(tmp_path / "tp1.pt"), str(tmp_path / f"tp{world_size}.pt")
    mp.spawn(_run_mla_engine_rank, args=(1, _free_tcp_port(), str(ckpt), prompt, 3, out1, None), nprocs=1, join=True)
    mp.spawn(_run_mla_engine_rank, args=(world_size, _free_tcp_port(), str(ckpt), prompt, 3, outn, None), nprocs=world_size, join=True)
    ref, got = torch.load(out1), torch.load(outn)
    for phase in ("prefill", "decode"):
        diff = (got[phase] - ref[phase]).abs().max().item()
        scale = ref[phase].abs().max().item() + 1e-8
        assert diff / scale < 3e-2, f"DeepSeek-V4.1 {phase}: diff {diff} vs scale {scale}"
        assert torch.equal(got[phase].argmax(-1), ref[phase].argmax(-1)), f"DeepSeek-V4.1 {phase}: argmax mismatch"
