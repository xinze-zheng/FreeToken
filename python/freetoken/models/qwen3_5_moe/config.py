from __future__ import annotations

from typing import TYPE_CHECKING, Any

from freetoken.layers.quantization import QuantConfig, QuantKind
from freetoken.models.config import (
    FullAttentionGroupConfig,
    LinearGatedDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
    mrope_layout_from_rope_params,
)
from freetoken.models.qwen3_vl.config import parse_vision_config

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup


def _expert_quant(hf_config: Any, text: Any) -> tuple[str, tuple[int, int] | None]:
    """The routed experts' quant kind as the engine's format tag, with the scale block of block-fp8."""
    if not (getattr(text, "num_experts", 0) or 0):
        return "none", None
    # the engine reads this tag for its MoE strategy decisions; every module takes its own scheme from the QuantConfig when it is built
    scheme = QuantConfig.from_hf(hf_config).scheme_for_name("model.language_model.layers.0.mlp.experts.0.gate_proj")
    if scheme is None:
        return "none", None
    return str(scheme.kind), scheme.weight.group if scheme.kind is QuantKind.FP8_BLOCK else None


def _layer_types(text: Any) -> list[str]:
    layer_types = getattr(text, "layer_types", None)
    if layer_types is not None:
        return list(layer_types)
    # Fall back to full_attention_interval: every Nth layer (1-indexed) is full.
    interval = int(getattr(text, "full_attention_interval", 4))
    n = int(text.num_hidden_layers)
    return [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(n)
    ]


def parse_config(hf_config: Any) -> ModelConfig:
    text = getattr(hf_config, "text_config", hf_config)

    head_dim = (
        getattr(text, "head_dim", None)
        or text.hidden_size // text.num_attention_heads
    )
    num_kv_heads = getattr(text, "num_key_value_heads", text.num_attention_heads)

    rope_params = getattr(text, "rope_parameters", None) or {}
    rope_theta = rope_params.get("rope_theta", getattr(text, "rope_theta", None))
    partial = (
        rope_params.get("partial_rotary_factor")
        or getattr(text, "partial_rotary_factor", None)
        or 1.0
    )
    rotary_dim = int(head_dim * partial)

    # For text-only with the default rope type, partial NeoX rope needs no scaling dict
    # (the mRoPE params reduce to standard partial rope for text). Avoid carrying the
    # unhashable ``mrope_section`` list into get_rope's cache key.
    rope_type = rope_params.get("rope_type", "default")
    rope_scaling = (
        None
        if rope_type in (None, "default")
        else {k: v for k, v in rope_params.items() if not isinstance(v, (list, dict))}
    )

    expert_quant, weight_block_size = _expert_quant(hf_config, text)

    # Dense variants (e.g. Qwen3.6-27B) report num_experts==0: route the decoder MLP through
    # the dense Qwen3_5DenseMLP instead of the MoE block.
    num_experts = getattr(text, "num_experts", 0) or 0
    moe_enabled = num_experts > 0

    layer_types = _layer_types(text)
    full_ids = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
    linear_ids = tuple(i for i, t in enumerate(layer_types) if t == "linear_attention")

    # 3-axis rope only with vision; text-only serving keeps the 1-D partial rope and the decode-graph layout
    vision_config = parse_vision_config(hf_config)
    full_rotary = RotaryConfig(
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        max_position=text.max_position_embeddings,
        base=rope_theta,
        scaling=rope_scaling,
        mrope_section=(
            list(rope_params["mrope_section"])
            if vision_config is not None and "mrope_section" in rope_params
            else None
        ),
        mrope_layout=mrope_layout_from_rope_params(rope_params),
    )
    full_group = FullAttentionGroupConfig(
        name="full",
        layer_ids=full_ids,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_config=full_rotary,
    )
    linear_group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=linear_ids,
        num_key_heads=text.linear_num_key_heads,
        num_value_heads=text.linear_num_value_heads,
        key_head_dim=text.linear_key_head_dim,
        value_head_dim=text.linear_value_head_dim,
        conv_kernel_dim=text.linear_conv_kernel_dim,
        output_gate="silu",
    )
    # Order groups by their first layer id for deterministic iteration.
    groups = tuple(
        sorted(
            (full_group, linear_group),
            key=lambda g: g.layer_ids[0] if g.layer_ids else 1 << 30,
        )
    )

    return ModelConfig(
        num_layers=text.num_hidden_layers,
        num_qo_heads=text.num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=text.hidden_size,
        vocab_size=text.vocab_size,
        intermediate_size=getattr(text, "intermediate_size", 0),
        hidden_act=text.hidden_act,
        rms_norm_eps=text.rms_norm_eps,
        tie_word_embeddings=bool(getattr(text, "tie_word_embeddings", False)),
        rotary_config=full_rotary,
        num_experts=num_experts,
        num_experts_per_tok=getattr(text, "num_experts_per_tok", 0),
        moe_intermediate_size=getattr(text, "moe_intermediate_size", 0),
        shared_expert_intermediate_size=getattr(text, "shared_expert_intermediate_size", 0),
        norm_topk_prob=True,
        moe_enabled=moe_enabled,
        use_qk_norm=True,
        model_type=getattr(hf_config, "model_type", "qwen3_5_moe"),
        architectures=getattr(hf_config, "architectures", ["Qwen3_5MoeForConditionalGeneration"]),
        vision_config=vision_config,
        image_token_id=getattr(hf_config, "image_token_id", None),
        attention_groups=groups,
        expert_quant=expert_quant,
        weight_block_size=weight_block_size,
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate Qwen3.5 / Qwen3.8-Flash-Next geometry and checkpoint compatibility under ``tp``."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits, validate_split_expert_checkpoint

    c = model_config
    arch = c.architectures[0]
    family = "Qwen3.8-Flash-Next" if arch.startswith("Qwen4Exp") else "Qwen3.5"
    hd, nq, nkv = c.head_dim, c.num_qo_heads, c.num_kv_heads
    g = c.linear_attention_group()
    ffn = c.shared_expert_intermediate_size if c.moe_enabled else c.intermediate_size
    mlp = "mlp.shared_expert" if c.moe_enabled else "mlp"
    linear = [layer for layer in range(c.num_layers) if c.is_linear_layer(layer)]
    full = [layer for layer in range(c.num_layers) if not c.is_linear_layer(layer)]
    splits = {
        f"{nq} query heads": nq % n == 0,
        f"{nkv} KV heads": nkv % n == 0 or n % nkv == 0,
        f"the {ffn}-wide {'shared expert' if c.moe_enabled else 'MLP'}": ffn % n == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
    }
    quantized = [
        ("self_attn.qkv_proj", 0, full, (2 * nq * hd // n, max(nkv // n, 1) * hd)),
        ("self_attn.o_proj", 1, full, (nq * hd // n,)),
        (f"{mlp}.gate_up_proj", 0, range(c.num_layers), (ffn // n,)),
        (f"{mlp}.down_proj", 1, range(c.num_layers), (ffn // n,)),
    ]
    if g is not None:
        k, v, nv = g.num_key_heads * g.key_head_dim, g.num_value_heads * g.value_head_dim, g.num_value_heads
        splits[f"{g.num_key_heads} GatedDeltaNet key heads"] = g.num_key_heads % n == 0
        splits[f"{nv} GatedDeltaNet value heads"] = nv % n == 0
        quantized += [
            ("linear_attn.in_proj_qkvz", 0, linear, (k // n, v // n)),
            ("linear_attn.in_proj_ba", 0, linear, (nv // n,)),
            ("linear_attn.out_proj", 1, linear, (v // n,)),
        ]
    check_splits(family, n, {**splits, **quant_block_splits(c, quantized)})
    if model_path is not None and c.is_moe:
        validate_split_expert_checkpoint(model_path)


__all__ = ["parse_config", "validate_parallel"]
