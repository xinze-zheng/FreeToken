"""--tp slices every family's fused and sharded projections via registered ShardSpecs.

Each case packs labeled checkpoint parts through the family loader's own packing code, builds the family's
ops under ``parallel_state(tp=ParallelGroup(rank, tp), ...)``, slices the packed tensors with
``shard_weights(op, ...)``, splits each cut tensor by the sizes the rank's op uses, and verifies every
piece bit-for-bit against that part cut on its own: query heads, MLP rows and GatedDeltaNet heads N ways,
KV heads to those the rank's query heads read (split at tp=2, replicated at tp=4), and replicated parts
unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.distributed import ParallelGroup, collect_shard_specs, parallel_state, shard_weights
from freetoken.layers import BaseOP, rotary
from freetoken.layers.quantization.moe.shard import Interval
from freetoken.models.loader import iter_merged_tensors
from freetoken.models.register import get_model_spec, validate_parallel
from freetoken.utils.torch_utils import torch_dtype

HIDDEN = 8
L = "model.layers"
QKV, GATE_UP = ("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")


def _hf(arch: str, text: dict | None = None, **top) -> SimpleNamespace:
    """Tiny HF config: 4 query heads of 64 over 2 KV heads (split at --tp 2, replicated at --tp 4)."""
    base = {
        "hidden_size": HIDDEN, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "intermediate_size": 16, "vocab_size": 64, "num_hidden_layers": 1, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64, "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
    }
    if text is None:
        return SimpleNamespace(**{**base, **top, "architectures": [arch]})
    return SimpleNamespace(**top, architectures=[arch], text_config=SimpleNamespace(**{**base, **text}))


class _Parts:
    """Labeled checkpoint parts: every row of every part holds its own unique bf16 bit pattern."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.how: dict[str, object] = {}
        self._next = 1

    def add(self, name: str, rows: int, how, *trailing: int) -> None:
        assert self._next + rows < 0x7F80, "patterns from 0x7f80 up are inf and NaN"
        label = torch.arange(self._next, self._next + rows, dtype=torch.int16).view(torch.bfloat16)
        self._next += rows
        self.tensors[name] = label.view(rows, *[1] * len(trailing)).expand(rows, *trailing).clone()
        self.how[name] = how

    def qkv(self, prefix: str, nq: int, nkv: int, hd: int, *, q_rows: int | None = None, bias: bool = False) -> None:
        for suffix, trailing in (("weight", (HIDDEN,)),) + ((("bias", ()),) if bias else ()):
            self.add(f"{prefix}.q_proj.{suffix}", q_rows or nq * hd, "split", *trailing)
            for leaf in QKV[1:]:
                self.add(f"{prefix}.{leaf}.{suffix}", nkv * hd, ("kv", nq, nkv), *trailing)

    def gate_up(self, prefix: str, inter: int) -> None:
        for leaf in GATE_UP:
            self.add(f"{prefix}.{leaf}.weight", inter, "split", HIDDEN)


class _Container(BaseOP):
    def __init__(self, ops: dict[str, BaseOP]):
        self._ops = ops

    def shard_specs(self, *, prefix: str = "", result=None):
        result = result if result is not None else {}
        for key, op in self._ops.items():
            full_prefix = f"{prefix}.{key}" if prefix else key
            op.shard_specs(prefix=full_prefix, result=result)
        return result


def _expect(t: torch.Tensor, how, tp: int, rank: int) -> torch.Tensor:
    if how == "whole":
        return t
    if how == "split":
        return t.chunk(tp)[rank]
    if how == "once":
        return t if rank == 0 else torch.zeros_like(t)
    _, nq, nkv = how
    group, first, last = nq // nkv, rank * nq // tp, (rank + 1) * nq // tp - 1
    return torch.cat(t.chunk(nkv)[first // group : last // group + 1])


def _split(fused: str, sizes, prefix: str, leaves, suffix: str = "weight") -> dict:
    return {fused: list(zip([f"{prefix}.{leaf}.{suffix}" for leaf in leaves], sizes, strict=True))}


def _attn(prefix: str, op, src: str | None = None, suffix: str = "weight") -> dict:
    return _split(f"{prefix}.qkv_proj.{suffix}", op.qkv_proj.output_sizes, src or prefix, QKV, suffix)


def _mlp(prefix: str, op, src: str | None = None) -> dict:
    return _split(f"{prefix}.gate_up_proj.weight", op.gate_up_proj.output_sizes, src or prefix, GATE_UP)


def _merged(rules, model_name):
    return lambda parts: iter_merged_tensors(parts.tensors.items(), rules, model_name=model_name)


def _read(reader, tensors: dict):
    for name, tensor in tensors.items():
        out = reader.add(name, tensor)
        yield from [(name, tensor)] if out is None else out


def _dense_gqa(config, rules, model_name: str, layer_cls):
    p = _Parts()
    p.qkv(f"{L}.0.self_attn", 4, 2, 64)
    p.gate_up(f"{L}.0.mlp", 16)

    def ops(cfg):
        layer = layer_cls(cfg, 0, prefix=f"{L}.0")
        return _Container({f"{L}.0": layer}), _attn(f"{L}.0.self_attn", layer.self_attn) | _mlp(f"{L}.0.mlp", layer.mlp)

    return config, p, _merged(rules, model_name), ops


def _llama():
    from freetoken.models.llama import parse_config
    from freetoken.models.llama.model import LlamaDecoderLayer
    from freetoken.models.llama.weight import _MERGE_RULES

    return _dense_gqa(parse_config(_hf("LlamaForCausalLM")), _MERGE_RULES, "llama", LlamaDecoderLayer)


def _qwen2():
    from freetoken.models.qwen2 import parse_config
    from freetoken.models.qwen2.model import Qwen2DecoderLayer
    from freetoken.models.qwen2.weight import _MERGE_RULES

    return _dense_gqa(parse_config(_hf("Qwen2ForCausalLM")), _MERGE_RULES, "qwen2", Qwen2DecoderLayer)


def _mistral():
    from freetoken.models.mistral import parse_config
    from freetoken.models.mistral.model import MistralDecoderLayer
    from freetoken.models.mistral.weight import _MERGE_RULES

    return _dense_gqa(parse_config(_hf("MistralForCausalLM")), _MERGE_RULES, "mistral", MistralDecoderLayer)


def _qwen3():
    from freetoken.models.qwen3 import parse_config
    from freetoken.models.qwen3.model import Qwen3DecoderLayer
    from freetoken.models.qwen3.weight import _MERGE_RULES

    return _dense_gqa(parse_config(_hf("Qwen3ForCausalLM")), _MERGE_RULES, "qwen3", Qwen3DecoderLayer)


def _qwen3_vl():
    from freetoken.models.qwen3.model import Qwen3DecoderLayer
    from freetoken.models.qwen3_vl import parse_config
    from freetoken.models.qwen3_vl.weight import _MERGE_RULES

    rope = {"rope_theta": 10000.0, "rope_type": "default", "mrope_section": [16, 8, 8], "mrope_interleaved": True}
    hf = _hf("Qwen3VLForConditionalGeneration", {"rope_parameters": rope, "rope_scaling": rope}, image_token_id=1,
             model_type="qwen3_vl")
    return _dense_gqa(parse_config(hf), _MERGE_RULES, "qwen3_vl", Qwen3DecoderLayer)


def _qwen3_moe():
    from freetoken.models.qwen3_moe import parse_config
    from freetoken.models.qwen3_moe.attention import Qwen3MoeAttention
    from freetoken.models.qwen3_moe.weight import _MERGE_RULES

    hf = _hf("Qwen3MoeForCausalLM", moe_intermediate_size=8, num_experts=4, num_experts_per_tok=2, norm_topk_prob=True)
    config, p = parse_config(hf), _Parts()
    p.qkv(f"{L}.0.self_attn", 4, 2, 64)

    def ops(cfg):
        op = Qwen3MoeAttention(cfg, 0, has_qk_norm=True, prefix=f"{L}.0.self_attn")
        return _Container({f"{L}.0.self_attn": op}), _attn(f"{L}.0.self_attn", op)

    return config, p, _merged(_MERGE_RULES, "qwen3_moe"), ops


def _gpt_oss():
    from freetoken.models.gpt_oss import parse_config
    from freetoken.models.gpt_oss.attention import GptOssAttention
    from freetoken.models.gpt_oss.weight import _MERGE_RULES

    hf = _hf("GptOssForCausalLM", attention_bias=True, layer_types=["sliding_attention"], sliding_window=8,
             num_local_experts=4, num_experts_per_tok=2, swiglu_limit=7.0)
    config, p = parse_config(hf), _Parts()
    attn = f"{L}.0.self_attn"
    p.qkv(attn, 4, 2, 64, bias=True)
    p.add(f"{attn}.sinks", 4, "split")
    p.add(f"{attn}.o_proj.bias", HIDDEN, "once")

    def ops(cfg):
        op = GptOssAttention(cfg, 0, prefix=attn)
        return _Container({attn: op}), (
            _attn(attn, op)
            | _attn(attn, op, suffix="bias")
            | {f"{attn}.sinks": [(f"{attn}.sinks", op.sinks.shape[0])]}
            | {f"{attn}.o_proj.bias": [(f"{attn}.o_proj.bias", HIDDEN)]}
        )

    return config, p, _merged(_MERGE_RULES, "gpt_oss"), ops


def _flint():
    from freetoken.models.flint import parse_config
    from freetoken.models.flint.model import FlintDecoderLayer
    from freetoken.models.flint.weight import _MERGE

    hf = _hf("FlintForCausalLM", num_hidden_layers=2, layer_types=["full_attention", "sliding_attention"],
             no_rope_layer_indices=[0], mlp_only_layers=[0], decoder_sparse_step=1, moe_intermediate_size=8,
             num_experts=4, num_experts_per_tok=2, shared_expert_intermediate_size=24, norm_topk_prob=True,
             router_score_function="sigmoid", sliding_window=8, softmax_type="learnable", attention_bias=False)
    config, p = parse_config(hf), _Parts()
    for layer in (0, 1):
        p.qkv(f"{L}.{layer}.self_attn", 4, 2, 64)
        p.add(f"{L}.{layer}.self_attn.softmax_offset", 4, "split")
    p.gate_up(f"{L}.0.mlp", 16)
    p.gate_up(f"{L}.1.mlp.shared_expert", 24)

    def ops(cfg):
        dense, moe = FlintDecoderLayer(cfg, 0, prefix=f"{L}.0"), FlintDecoderLayer(cfg, 1, prefix=f"{L}.1")
        return _Container({f"{L}.0": dense, f"{L}.1": moe}), (
            _attn(f"{L}.0.self_attn", dense.self_attn) | _mlp(f"{L}.0.mlp", dense.mlp)
            | _attn(f"{L}.1.self_attn", moe.self_attn) | _mlp(f"{L}.1.mlp.shared_expert", moe.mlp.shared_expert)
            | {f"{L}.0.self_attn.softmax_offset": [(f"{L}.0.self_attn.softmax_offset", dense.self_attn.softmax_offset.shape[0])]}
            | {f"{L}.1.self_attn.softmax_offset": [(f"{L}.1.self_attn.softmax_offset", moe.self_attn.softmax_offset.shape[0])]}
        )

    return config, p, _merged(_MERGE, "flint"), ops


def _minimax_m2():
    from freetoken.models.minimax_m2 import parse_config
    from freetoken.models.minimax_m2.attention import MiniMaxM2Attention
    from freetoken.models.minimax_m2.weight import _MERGE_RULES

    hf = _hf("MiniMaxM2ForCausalLM", num_local_experts=4, num_experts_per_tok=2, use_qk_norm=True, rotary_dim=64)
    config, p, attn = parse_config(hf), _Parts(), f"{L}.0.self_attn"
    p.qkv(attn, 4, 2, 64)
    p.add(f"{attn}.q_norm.weight", 4 * 64, "split")
    p.add(f"{attn}.k_norm.weight", 2 * 64, ("kv", 4, 2))

    def ops(cfg):
        op = MiniMaxM2Attention(cfg, 0, prefix=attn)
        return _Container({attn: op}), (
            _attn(attn, op)
            | _split(f"{attn}.q_norm.weight", op.q_norm.weight.shape, attn, ["q_norm"])
            | _split(f"{attn}.k_norm.weight", op.k_norm.weight.shape, attn, ["k_norm"])
        )

    return config, p, _merged(_MERGE_RULES, "minimax_m2"), ops


def _glm4_moe():
    from freetoken.models.glm4_moe import parse_config
    from freetoken.models.glm4_moe.attention import Glm4MoeAttention

    hf = _hf("Glm4MoeForCausalLM", num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8,
             first_k_dense_replace=0, n_shared_experts=1, attention_bias=True, use_qk_norm=True)
    config, p, attn = parse_config(hf), _Parts(), f"{L}.0.self_attn"
    p.qkv(attn, 4, 2, 64, bias=True)

    def ops(cfg):
        op = Glm4MoeAttention(cfg, 0, prefix=attn)
        return _Container({attn: op}), {
            f"{attn}.q_proj.weight": [(f"{attn}.q_proj.weight", op.q_proj.local_output_size)],
            f"{attn}.k_proj.weight": [(f"{attn}.k_proj.weight", op.k_proj.local_output_size)],
            f"{attn}.v_proj.weight": [(f"{attn}.v_proj.weight", op.v_proj.local_output_size)],
            f"{attn}.q_proj.bias": [(f"{attn}.q_proj.bias", op.q_proj.local_output_size)],
            f"{attn}.k_proj.bias": [(f"{attn}.k_proj.bias", op.k_proj.local_output_size)],
            f"{attn}.v_proj.bias": [(f"{attn}.v_proj.bias", op.v_proj.local_output_size)],
        }

    return config, p, lambda parts: parts.tensors.items(), ops


def _qwen3_5():
    from freetoken.models.qwen3_5_moe import parse_config
    from freetoken.models.qwen3_5_moe.model import Qwen3_5DecoderLayer
    from freetoken.models.qwen3_5_moe.weight import _DenseReader

    rope = {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 0.25}
    hf = _hf("Qwen3_5ForCausalLM", num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
             attn_output_gate=True, rope_parameters=rope, linear_conv_kernel_dim=4, linear_num_key_heads=4,
             linear_num_value_heads=8, linear_key_head_dim=8, linear_value_head_dim=8, model_type="qwen3_5_text")
    config, p, spec = parse_config(hf), _Parts(), get_model_spec("Qwen3_5ForCausalLM")
    lin, attn = f"{L}.0.linear_attn", f"{L}.1.self_attn"
    for part, rows in (("q", 32), ("k", 32), ("v", 64), ("z", 64), ("b", 8), ("a", 8)):
        p.add(f"{lin}.{part}.weight", rows, "split", HIDDEN)
    for part, rows in (("q", 32), ("k", 32), ("v", 64)):
        p.add(f"{lin}.conv1d.{part}.weight", rows, "split", 1, 4)
    p.add(f"{lin}.A_log", 8, "split")
    p.add(f"{lin}.dt_bias", 8, "split")
    p.qkv(attn, 4, 2, 64, q_rows=2 * 4 * 64)
    for layer in (0, 1):
        p.gate_up(f"{L}.{layer}.mlp", 16)

    def pack(parts):
        t = parts.tensors
        ckpt = {name: x for name, x in t.items() if not name.startswith(lin)} | {
            f"{lin}.in_proj_qkv.weight": torch.cat([t[f"{lin}.{x}.weight"] for x in "qkv"]),
            f"{lin}.conv1d.weight": torch.cat([t[f"{lin}.conv1d.{x}.weight"] for x in "qkv"]),
            f"{lin}.A_log": t[f"{lin}.A_log"],
            f"{lin}.dt_bias": t[f"{lin}.dt_bias"],
        } | {f"{lin}.in_proj_{x}.weight": t[f"{lin}.{x}.weight"] for x in "zba"}
        yield from _read(_DenseReader(None, spec), ckpt)

    def ops(cfg):
        gdn, full = Qwen3_5DecoderLayer(cfg, 0, prefix=f"{L}.0"), Qwen3_5DecoderLayer(cfg, 1, prefix=f"{L}.1")
        op = gdn.linear_attn
        conv, z, b, a = op._in_proj_split
        qkv = list(op._qkv_split)
        assert conv == sum(op._qkv_split.values())
        sizes = list(op._qkv_split.values())
        return _Container({f"{L}.0": gdn, f"{L}.1": full}), (
            _split(f"{lin}.in_proj.weight", sizes + [z, b, a], lin, qkv + ["z", "b", "a"])
            | _split(f"{lin}.conv1d.weight", sizes, f"{lin}.conv1d", qkv)
            | {f"{lin}.A_log": [(f"{lin}.A_log", op.A_log.shape[0])], f"{lin}.dt_bias": [(f"{lin}.dt_bias", op.dt_bias.shape[0])]}
            | _attn(attn, full.self_attn) | _mlp(f"{L}.0.mlp", gdn.mlp) | _mlp(f"{L}.1.mlp", full.mlp)
        )

    return config, p, pack, ops


def _minimax_m3():
    from freetoken.models.minimax_m3 import parse_config
    from freetoken.models.minimax_m3.model import MiniMaxM3DecoderLayer
    from freetoken.models.minimax_m3.weight import _FUSIONS, _emit_fused

    hf = _hf("MiniMaxM3SparseForCausalLM", {
        "num_hidden_layers": 2, "dense_intermediate_size": 16, "shared_intermediate_size": 24, "intermediate_size": 8,
        "use_gemma_norm": True, "attention_output_gate": False, "rotary_dim": 32, "partial_rotary_factor": 0.5,
        "hidden_act": "swigluoai", "swiglu_alpha": 1.702, "swiglu_limit": 7.0, "use_qk_norm": True,
        "qk_norm_type": "per_head", "num_local_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "scoring_func": "sigmoid", "use_routing_bias": True, "routed_scaling_factor": 2.0, "moe_layer_freq": [0, 1],
        "sparse_attention_config": {
            "use_sparse_attention": True, "sparse_index_dim": 64, "sparse_num_index_heads": 2, "sparse_topk_blocks": 4,
            "sparse_block_size": 128, "sparse_disable_index_value": [0, 1], "sparse_score_type": "max",
            "sparse_init_block": 0, "sparse_local_block": 1, "sparse_attention_freq": [0, 1],
        },
    }, model_type="minimax_m3_vl")
    config, p, src = parse_config(hf), _Parts(), "language_model.model.layers"
    for layer in (0, 1):
        p.qkv(f"{src}.{layer}.self_attn", 4, 2, 64)
    p.add(f"{src}.1.self_attn.index_q_proj.weight", 2 * 64, ("kv", 4, 2), HIDDEN)
    p.add(f"{src}.1.self_attn.index_k_proj.weight", 64, "whole", HIDDEN)
    p.gate_up(f"{src}.0.mlp", 16)
    p.gate_up(f"{src}.1.block_sparse_moe.shared_experts", 24)
    fused = [("0.self_attn", "qkv_proj"), ("1.self_attn", "qkv_proj"), ("1.self_attn", "index_qk_proj"),
             ("0.mlp", "gate_up_proj"), ("1.block_sparse_moe.shared_experts", "gate_up_proj")]

    def pack(parts):
        reader = SimpleNamespace(get=parts.tensors.__getitem__, has=parts.tensors.__contains__)
        for module, name in fused:
            part_keys = [f"{src}.{module}.{x}" for x in _FUSIONS[name]]
            yield from _emit_fused(reader, f"{L}.{module}.{name}", part_keys, False)

    def ops(cfg):
        dense, moe = MiniMaxM3DecoderLayer(cfg, 0, prefix=f"{L}.0"), MiniMaxM3DecoderLayer(cfg, 1, prefix=f"{L}.1")
        index = [moe.self_attn.index_q_dim, moe.self_attn.index_dim]
        return _Container({f"{L}.0": dense, f"{L}.1": moe}), (
            _attn(f"{L}.0.self_attn", dense.self_attn, f"{src}.0.self_attn")
            | _attn(f"{L}.1.self_attn", moe.self_attn, f"{src}.1.self_attn")
            | _split(f"{L}.1.self_attn.index_qk_proj.weight", index, f"{src}.1.self_attn",
                     ("index_q_proj", "index_k_proj"))
            | _mlp(f"{L}.0.mlp", dense.mlp, f"{src}.0.mlp")
            | _mlp(f"{L}.1.block_sparse_moe.shared_experts", moe.block_sparse_moe.shared_experts,
                   f"{src}.1.block_sparse_moe.shared_experts")
        )

    return config, p, pack, ops


def _gemma4():
    from freetoken.models.gemma4 import parse_config
    from freetoken.models.gemma4.model import Gemma4DecoderLayer
    from freetoken.models.gemma4.weight import _MERGE_RULES

    rope = {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}
    hf = _hf("Gemma4ForCausalLM", num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"],
             num_key_value_heads=4, num_global_key_value_heads=1, global_head_dim=128, attention_k_eq_v=True,
             hidden_activation="gelu_pytorch_tanh", rope_parameters=rope, sliding_window=8, model_type="gemma4_text",
             enable_moe_block=False, num_kv_shared_layers=0, hidden_size_per_layer_input=0)
    config, p = parse_config(hf), _Parts()
    p.qkv(f"{L}.0.self_attn", 4, 4, 64)
    p.add(f"{L}.1.self_attn.q_proj.weight", 4 * 128, "split", HIDDEN)
    p.add(f"{L}.1.self_attn.k_proj.weight", 128, ("kv", 4, 1), HIDDEN)
    full_v, full_k = f"{L}.1.self_attn.v_proj.weight", f"{L}.1.self_attn.k_proj.weight"
    p.tensors[full_v], p.how[full_v] = p.tensors[full_k], p.how[full_k]
    for layer in (0, 1):
        p.gate_up(f"{L}.{layer}.feed_forward.shared_mlp", 16)

    def ops(cfg):
        layers, out = {}, {}
        for layer in (0, 1):
            op = Gemma4DecoderLayer(cfg, layer, prefix=f"{L}.{layer}")
            layers[f"{L}.{layer}"] = op
            out |= _attn(f"{L}.{layer}.self_attn", op.self_attn)
            out |= _mlp(f"{L}.{layer}.feed_forward.shared_mlp", op.feed_forward.shared_mlp)
        return _Container(layers), out

    return config, p, _merged(_MERGE_RULES, "gemma4"), ops


def _muse_glimmer():
    from freetoken.models.loader import ct_bf16_fuse
    from freetoken.models.muse_glimmer import parse_config
    from freetoken.models.muse_glimmer.model import MuseGlimmerDecoderLayer
    from freetoken.models.muse_glimmer.weight import _FUSIONS

    hf = _hf("MuseGlimmerForConditionalGeneration", {
        "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [10000.0, 0], "sliding_window": 8, "hidden_activation": "silu",
    }, model_type="muse_glimmer")
    config, p = parse_config(hf), _Parts()
    for layer in (0, 1):
        p.qkv(f"{L}.{layer}.self_attn", 4, 2, 64)
        p.gate_up(f"{L}.{layer}.mlp", 16)

    def pack(parts):
        buf = {}
        for name, tensor in parts.tensors.items():
            out = ct_bf16_fuse(name.removesuffix(".weight"), tensor, buf, _FUSIONS)
            yield from [(name, tensor)] if out is None else out

    def ops(cfg):
        layers, out = {}, {}
        for layer in (0, 1):
            op = MuseGlimmerDecoderLayer(cfg, layer, prefix=f"{L}.{layer}")
            layers[f"{L}.{layer}"] = op
            out |= _attn(f"{L}.{layer}.self_attn", op.self_attn) | _mlp(f"{L}.{layer}.mlp", op.mlp)
        return _Container(layers), out

    return config, p, pack, ops


def _ricursive():
    from freetoken.models.ricursive import parse_config
    from freetoken.models.ricursive.model import RicursiveDecoderLayer
    from freetoken.models.ricursive.weight import _DenseReader

    hf = _hf("RicursiveForCausalLM", num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"],
             sliding_window=8, embed_scale=1.0, ffn_clamp_threshold=0.75, use_gated_attention=True,
             gate_full_precision=True, use_valres=True)
    config, p, attn = parse_config(hf), _Parts(), f"{L}.0.self_attn"
    p.qkv(attn, 4, 2, 64)
    p.gate_up(f"{L}.0.mlp", 16)

    def ops(cfg):
        op = RicursiveDecoderLayer(cfg, 0, prefix=f"{L}.0")
        return _Container({f"{L}.0": op}), (
            _split(f"{attn}.qk_proj.weight", op.self_attn.qk_proj.output_sizes, attn, QKV[:2])
            | _split(f"{attn}.v_proj.weight", op.self_attn.v_proj.output_sizes, attn, QKV[2:])
            | _mlp(f"{L}.0.mlp", op.mlp)
        )

    spec = get_model_spec("RicursiveForCausalLM")
    return config, p, lambda parts: _read(_DenseReader(None, spec.packed_modules_mapping), parts.tensors), ops


CASES = {
    "llama": _llama,
    "qwen2": _qwen2,
    "mistral": _mistral,
    "qwen3": _qwen3,
    "qwen3_vl": _qwen3_vl,
    "qwen3_moe": _qwen3_moe,
    "gpt_oss": _gpt_oss,
    "flint": _flint,
    "minimax_m2": _minimax_m2,
    "glm4_moe": _glm4_moe,
    "qwen3_5": _qwen3_5,
    "minimax_m3": _minimax_m3,
    "gemma4": _gemma4,
    "muse_glimmer": _muse_glimmer,
    "ricursive": _ricursive,
}


@pytest.mark.parametrize("tp", (2, 4))
@pytest.mark.parametrize("family", sorted(CASES))
def test_fused_projections_cut_like_their_parts(family, tp):
    config, parts, pack, ops = CASES[family]()
    packed = dict(pack(parts))
    saved = rotary._ROPE_DEVICE
    rotary.set_rope_device(torch.device("cpu"))  # get_rope refuses to build on meta
    rotary.get_rope.cache_clear()
    try:
        for rank in range(tp):
            group = ParallelGroup(rank, tp)
            assert validate_parallel(config, group) is True
            shard = Interval(0, config.moe_intermediate_size // tp) if config.is_moe and config.moe_intermediate_size else None
            with parallel_state(tp=group, expert_shard=shard), torch.device("meta"), torch_dtype(torch.bfloat16):
                container, pieces = ops(config)
            specs = collect_shard_specs(container)
            assert set(pieces) <= set(specs), (family, set(pieces) - set(specs))
            sharded = dict(shard_weights(container, packed.items()))
            for fused, layout in pieces.items():
                cut = sharded[fused]
                assert cut.shape[0] == sum(rows for _, rows in layout), (fused, rank)
                for (part, _), piece in zip(layout, cut.split([rows for _, rows in layout])):
                    expected = _expect(parts.tensors[part], parts.how[part], tp, rank)
                    assert torch.equal(piece, expected), (fused, part, rank)
    finally:
        rotary.set_rope_device(saved)
        rotary.get_rope.cache_clear()


@pytest.mark.parametrize("tp", (2, 4))
def test_deepseek_v41_and_glm_moe_dsa_and_gdn_split_in_proj(tp):
    from freetoken.layers.linear_attn import GatedDeltaNet
    from freetoken.layers.quantization import QuantConfig
    from freetoken.layers.quantization.scheme import fp8_block_scheme
    from freetoken.models.deepseek_v41.args import DeepseekV41Args
    from freetoken.models.deepseek_v41.attention import DSV41Attention
    from freetoken.models.deepseek_v41.config import model_config_from_args
    from freetoken.models.glm_moe_dsa import parse_config as parse_glm_dsa
    from freetoken.models.glm_moe_dsa.model import GlmMoeDsaDecoderLayer

    # 1. DeepSeek-V4.1: fp8 block-32 wo_a/wo_a_scale + wq_b + wo_b + attn_sink
    dsv41_args = DeepseekV41Args(
        vocab_size=64, dim=128, moe_inter_dim=256, n_layers=1, n_heads=8, n_routed_experts=4,
        n_activated_experts=2, head_dim=64, rope_head_dim=32, q_lora_rank=64, o_groups=4, o_lora_rank=128,
        window_size=64, compress_ratios=(0,), kv_source_layers=(-1,), index_source_layers=(-1,),
        engram_layer_ids=(), engram_num_embeddings=(), max_seq_len=128,
    )
    dsv41_cfg = model_config_from_args(dsv41_args, max_position=128)
    full_dsv41 = {
        "attn_sink": torch.arange(8, dtype=torch.float32),
        "wo_a": torch.arange(4 * 128 * 128, dtype=torch.bfloat16).view(4 * 128, 128),
        "wq_b.weight": torch.arange(8 * 64 * 64, dtype=torch.bfloat16).view(8 * 64, 64),
        "wo_b.weight": torch.arange(128 * 4 * 128, dtype=torch.bfloat16).view(128, 4 * 128),
    }
    for rank in range(tp):
        group = ParallelGroup(rank, tp)
        assert validate_parallel(dsv41_cfg, group) is True
        with parallel_state(tp=group), torch.device("meta"), torch_dtype(torch.bfloat16):
            attn = DSV41Attention(dsv41_args, dsv41_args.roles[0], prefix="model.layers.0.attn")
        cut = dict(shard_weights(attn, full_dsv41.items()))
        assert torch.equal(cut["attn_sink"], full_dsv41["attn_sink"].chunk(tp)[rank])
        assert torch.equal(cut["wo_a"], full_dsv41["wo_a"].chunk(tp, dim=0)[rank])
        assert torch.equal(cut["wq_b.weight"], full_dsv41["wq_b.weight"].chunk(tp, dim=0)[rank])
        assert torch.equal(cut["wo_b.weight"], full_dsv41["wo_b.weight"].chunk(tp, dim=1)[rank])

    # 2. GLM-5.2 (glm_moe_dsa): q_b_proj / kv_b_proj / o_proj + dense & shared MLP
    glm_hf = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], model_type="glm_moe_dsa",
        hidden_size=128, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=8,
        q_lora_rank=64, kv_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=64, v_head_dim=32,
        intermediate_size=128, moe_intermediate_size=64, vocab_size=64, rms_norm_eps=1e-6,
        max_position_embeddings=128, rope_theta=10000.0, hidden_act="silu", tie_word_embeddings=False,
        n_routed_experts=4, num_experts_per_tok=2, first_k_dense_replace=1, n_shared_experts=1,
        index_n_heads=4, index_head_dim=64, index_topk=64,
    )
    glm_cfg = parse_glm_dsa(glm_hf)
    saved = rotary._ROPE_DEVICE
    rotary.set_rope_device(torch.device("cpu"))
    rotary.get_rope.cache_clear()
    try:
        full_qb = torch.arange(8 * 96 * 64, dtype=torch.bfloat16).view(8 * 96, 64)
        full_kvb = torch.arange(8 * 64 * 64, dtype=torch.bfloat16).view(8 * 64, 64)
        full_o = torch.arange(128 * 8 * 32, dtype=torch.bfloat16).view(128, 8 * 32)
        for rank in range(tp):
            group = ParallelGroup(rank, tp)
            assert validate_parallel(glm_cfg, group) is True
            with parallel_state(tp=group, expert_shard=Interval(0, 64 // tp)), torch.device("meta"), torch_dtype(torch.bfloat16):
                layer = GlmMoeDsaDecoderLayer(glm_cfg, 1, prefix="model.layers.1")
            cut = dict(shard_weights(layer, [
                ("self_attn.q_b_proj.weight", full_qb),
                ("self_attn.kv_b_proj.weight", full_kvb),
                ("self_attn.o_proj.weight", full_o),
            ]))
            assert torch.equal(cut["self_attn.q_b_proj.weight"], full_qb.chunk(tp, dim=0)[rank])
            assert torch.equal(cut["self_attn.kv_b_proj.weight"], full_kvb.chunk(tp, dim=0)[rank])
            assert torch.equal(cut["self_attn.o_proj.weight"], full_o.chunk(tp, dim=1)[rank])
    finally:
        rotary.set_rope_device(saved)
        rotary.get_rope.cache_clear()

    # 3. GatedDeltaNet quantized split in_proj_qkvz (FP8_BLOCK) + in_proj_ba (bf16)
    class _GdnQuant(QuantConfig):
        dialect = "test"
        STORAGE = {}

        def scheme_for_name(self, name: str):
            if name.endswith(("in_proj_qkvz", "out_proj")):
                return fp8_block_scheme(128)
            return None

    g = torch.Generator().manual_seed(23)
    q_part = torch.randint(0, 120, (512, 128), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    k_part = torch.randint(0, 120, (512, 128), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    v_part = torch.randint(0, 120, (1024, 128), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    z_part = torch.randint(0, 120, (1024, 128), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    full_qkvz = torch.cat([q_part, k_part, v_part, z_part], dim=0)
    full_qkvz_s = torch.arange(24, dtype=torch.bfloat16).view(24, 1)
    b_part = torch.arange(8, dtype=torch.bfloat16).view(8, 1).expand(8, 128).clone()
    a_part = torch.arange(100, 108, dtype=torch.bfloat16).view(8, 1).expand(8, 128).clone()
    full_ba = torch.cat([b_part, a_part], dim=0)
    for rank in range(tp):
        with parallel_state(tp=ParallelGroup(rank, tp)), torch.device("meta"), torch_dtype(torch.bfloat16):
            gdn = GatedDeltaNet(128, 4, 8, 128, 128, 4, 1e-6, 0, quant_config=_GdnQuant(), prefix="gdn")
        assert gdn._split_in_proj
        cut = dict(shard_weights(gdn, [
            ("in_proj_qkvz.weight", full_qkvz),
            ("in_proj_qkvz.weight_scale_inv", full_qkvz_s),
            ("in_proj_ba.weight", full_ba),
        ]))
        want_qkvz = torch.cat([x.chunk(tp)[rank] for x in (q_part, k_part, v_part, z_part)], dim=0)
        want_qkvz_s = torch.cat([x.chunk(tp)[rank] for x in full_qkvz_s.split([4, 4, 8, 8])], dim=0)
        want_ba = torch.cat([b_part.chunk(tp)[rank], a_part.chunk(tp)[rank]], dim=0)
        assert torch.equal(cut["in_proj_qkvz.weight"].view(torch.uint8), want_qkvz.view(torch.uint8))
        assert torch.equal(cut["in_proj_qkvz.weight_scale_inv"], want_qkvz_s)
        assert torch.equal(cut["in_proj_ba.weight"], want_ba)
