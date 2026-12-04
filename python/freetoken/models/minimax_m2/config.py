from __future__ import annotations

from typing import TYPE_CHECKING, Any

from freetoken.models.config import ModelConfig, RotaryConfig, detect_expert_quant

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup


def _rope_params(hf_config: Any) -> dict:
    """transformers>=5 nests rope settings in ``rope_parameters``; older configs use
    flat ``rope_theta`` / ``rope_scaling``."""
    params = getattr(hf_config, "rope_parameters", None)
    if isinstance(params, dict) and params:
        return dict(params)
    params = {"rope_theta": getattr(hf_config, "rope_theta", 10000.0)}
    scaling = getattr(hf_config, "rope_scaling", None)
    if isinstance(scaling, dict):
        params.update(scaling)
    return params


def parse_config(hf_config: Any) -> ModelConfig:
    head_dim = (
        getattr(hf_config, "head_dim", None)
        or hf_config.hidden_size // hf_config.num_attention_heads
    )
    num_kv_heads = getattr(hf_config, "num_key_value_heads", hf_config.num_attention_heads)

    rope = _rope_params(hf_config)
    rope_theta = rope.get("rope_theta", 10000.0)
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    rope_scaling = None if rope_type in (None, "default") else rope

    # Partial RoPE: MiniMax-M2 rotates only the first ``rotary_dim`` dims of each head.
    rotary_dim = getattr(hf_config, "rotary_dim", None)
    if rotary_dim is None:
        partial = rope.get("partial_rotary_factor", getattr(hf_config, "partial_rotary_factor", 1.0))
        rotary_dim = int(head_dim * partial)

    # Experts use the dense ``intermediate_size`` (there is no separate moe size key).
    moe_intermediate_size = getattr(hf_config, "moe_intermediate_size", 0) or hf_config.intermediate_size

    return ModelConfig(
        num_layers=hf_config.num_hidden_layers,
        num_qo_heads=hf_config.num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=hf_config.hidden_size,
        vocab_size=hf_config.vocab_size,
        intermediate_size=hf_config.intermediate_size,
        hidden_act=hf_config.hidden_act,
        rms_norm_eps=hf_config.rms_norm_eps,
        tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
        rotary_config=RotaryConfig(
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            max_position=hf_config.max_position_embeddings,
            base=rope_theta,
            scaling=rope_scaling,
        ),
        num_experts=getattr(hf_config, "num_local_experts", getattr(hf_config, "num_experts", 0)),
        num_experts_per_tok=hf_config.num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        norm_topk_prob=True,  # MiniMax always renormalizes the selected expert weights
        model_type=getattr(hf_config, "model_type", "minimax_m2"),
        architectures=getattr(hf_config, "architectures", ["MiniMaxM2ForCausalLM"]),
        moe_enabled=True,
        use_qk_norm=bool(getattr(hf_config, "use_qk_norm", False)),
        expert_quant=detect_expert_quant(hf_config),
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate MiniMax-M2's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits, validate_split_expert_checkpoint

    c = model_config
    nq, nkv, hd = c.num_qo_heads, c.num_kv_heads, c.head_dim
    q, kv = nq * hd // n, max(1, nkv // n) * hd
    layers = range(c.num_layers)
    quantized = [("self_attn.qkv_proj", 0, layers, (q, kv)), ("self_attn.o_proj", 1, layers, (q,))]
    check_splits("MiniMax-M2", n, {
        f"{nq} query heads": nq % n == 0,
        f"{nkv} KV heads": nkv % n == 0 or n % nkv == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
        **quant_block_splits(c, quantized),
    })
    if model_path is not None:
        validate_split_expert_checkpoint(model_path)


__all__ = ["parse_config", "validate_parallel"]
