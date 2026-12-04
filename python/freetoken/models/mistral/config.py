from __future__ import annotations

from typing import TYPE_CHECKING, Any

from freetoken.models.config import ModelConfig, RotaryConfig

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup


def parse_config(hf_config: Any) -> ModelConfig:
    num_kv_heads = getattr(hf_config, "num_key_value_heads", hf_config.num_attention_heads)
    head_dim = (
        getattr(hf_config, "head_dim", None)
        or hf_config.hidden_size // hf_config.num_attention_heads
    )
    rope_scaling = getattr(hf_config, "rope_scaling", None)
    rope_theta = getattr(hf_config, "rope_theta", None)
    if rope_theta is None and rope_scaling is not None:
        rope_theta = rope_scaling.get("rope_theta")
    if rope_theta is None:
        rope_theta = 10_000.0

    return ModelConfig(
        num_layers=hf_config.num_hidden_layers,
        num_qo_heads=hf_config.num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=hf_config.hidden_size,
        vocab_size=hf_config.vocab_size,
        intermediate_size=hf_config.intermediate_size,
        rms_norm_eps=hf_config.rms_norm_eps,
        rotary_config=RotaryConfig(
            head_dim=head_dim,
            rotary_dim=head_dim,
            max_position=hf_config.max_position_embeddings,
            base=rope_theta,
            scaling=rope_scaling,
        ),
        hidden_act=hf_config.hidden_act,
        tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type=getattr(hf_config, "model_type", "mistral"),
        architectures=getattr(hf_config, "architectures", ["MistralForCausalLM"]),
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate Mistral's geometry and quant block alignment under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits

    c = model_config
    nq, nkv, hd, inter = c.num_qo_heads, c.num_kv_heads, c.head_dim, c.intermediate_size
    q, kv, mlp = nq * hd // n, max(1, nkv // n) * hd, inter // n
    layers = range(c.num_layers)
    quantized = [
        ("self_attn.qkv_proj", 0, layers, (q, kv)), ("self_attn.o_proj", 1, layers, (q,)),
        ("mlp.gate_up_proj", 0, layers, (mlp,)), ("mlp.down_proj", 1, layers, (mlp,)),
    ]
    check_splits("Mistral", n, {
        f"{nq} query heads": nq % n == 0,
        f"{nkv} KV heads": nkv % n == 0 or n % nkv == 0,
        f"the {inter}-wide MLP": inter % n == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
        **quant_block_splits(c, quantized),
    })


__all__ = ["parse_config", "validate_parallel"]
