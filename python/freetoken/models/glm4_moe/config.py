from __future__ import annotations

from typing import TYPE_CHECKING, Any

from freetoken.models.config import ModelConfig, RotaryConfig, detect_expert_quant

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup


def _rope_params(hf_config: Any) -> dict:
    params = getattr(hf_config, "rope_parameters", None)
    if isinstance(params, dict) and params:
        return dict(params)
    params = {"rope_theta": getattr(hf_config, "rope_theta", 10000.0)}
    scaling = getattr(hf_config, "rope_scaling", None)
    if isinstance(scaling, dict):
        params.update(scaling)
    return params


def parse_config(hf_config: Any) -> ModelConfig:
    """Parse a HuggingFace ``Glm4MoeConfig`` (GLM-4.5/4.6/4.7) into FreeToken's
    :class:`ModelConfig`.

    GLM-4 MoE specifics handled here:
    - ``first_k_dense_replace`` leading dense MLP layers, then sparse MoE layers each with
      a shared expert (``n_shared_experts``) and a sigmoid + bias router scaled by
      ``routed_scaling_factor``.
    - Partial RoPE (``partial_rotary_factor`` 0.5 -> rotary_dim 64) and per-head qk-norm.
    - The trailing MTP layer (``num_nextn_predict_layers``) is dropped (we only run the
      ``num_hidden_layers`` main layers), so ``num_layers`` excludes it implicitly because
      HF counts it separately.
    """
    head_dim = (
        getattr(hf_config, "head_dim", None)
        or hf_config.hidden_size // hf_config.num_attention_heads
    )
    num_kv_heads = getattr(hf_config, "num_key_value_heads", hf_config.num_attention_heads)

    rope = _rope_params(hf_config)
    rope_theta = rope.get("rope_theta", 10000.0)
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    rope_scaling = None if rope_type in (None, "default") else rope

    partial = rope.get(
        "partial_rotary_factor", getattr(hf_config, "partial_rotary_factor", 1.0)
    )
    rotary_dim = int(head_dim * partial)

    num_experts = (
        getattr(hf_config, "n_routed_experts", None)
        or getattr(hf_config, "num_local_experts", None)
        or getattr(hf_config, "num_experts", 0)
    )
    moe_intermediate_size = (
        getattr(hf_config, "moe_intermediate_size", 0) or hf_config.intermediate_size
    )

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
        num_experts=num_experts,
        num_experts_per_tok=hf_config.num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        norm_topk_prob=bool(getattr(hf_config, "norm_topk_prob", True)),
        model_type=getattr(hf_config, "model_type", "glm4_moe"),
        architectures=getattr(hf_config, "architectures", ["Glm4MoeForCausalLM"]),
        moe_enabled=True,
        use_qk_norm=bool(getattr(hf_config, "use_qk_norm", False)),
        expert_quant=detect_expert_quant(hf_config),
        first_k_dense_replace=int(getattr(hf_config, "first_k_dense_replace", 0)),
        n_shared_experts=int(getattr(hf_config, "n_shared_experts", 0)),
        routed_scaling_factor=float(getattr(hf_config, "routed_scaling_factor", 1.0)),
        n_group=int(getattr(hf_config, "n_group", 1)),
        topk_group=int(getattr(hf_config, "topk_group", 1)),
        has_attn_bias=bool(getattr(hf_config, "attention_bias", False)),
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate GLM-4 MoE's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits, validate_split_expert_checkpoint

    c = model_config
    nq, nkv, hd = c.num_qo_heads, c.num_kv_heads, c.head_dim
    shared = c.moe_intermediate_size * max(1, c.n_shared_experts)
    k, layers = c.first_k_dense_replace, range(c.num_layers)
    q, kv = nq * hd // n, max(1, nkv // n) * hd
    splits = {
        f"{nq} query heads": nq % n == 0,
        f"{nkv} KV heads": nkv % n == 0 or n % nkv == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
    }
    quantized = [
        ("self_attn.q_proj", 0, layers, (q,)),
        ("self_attn.k_proj", 0, layers, (kv,)),
        ("self_attn.v_proj", 0, layers, (kv,)),
        ("self_attn.o_proj", 1, layers, (q,)),
    ]
    for what, width, mlp, where in (("dense MLPs", c.intermediate_size, "mlp", layers[:k]), ("shared expert", shared, "mlp.shared_experts", layers[k:])):
        if where:
            splits[f"the {width}-wide {what}"] = width % n == 0
            quantized += [
                (f"{mlp}.gate_proj", 0, where, (width // n,)),
                (f"{mlp}.up_proj", 0, where, (width // n,)),
                (f"{mlp}.down_proj", 1, where, (width // n,)),
            ]
    check_splits("GLM-4 MoE", n, {**splits, **quant_block_splits(c, quantized)})
    if model_path is not None:
        validate_split_expert_checkpoint(model_path)


__all__ = ["parse_config", "validate_parallel"]
