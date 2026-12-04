"""Engine-facing config for GLM-5.2 (``glm_moe_dsa``).

MLA runs latent-KV: the MLA/DSA pool (``kvcache/dsa_pool.py``) stores a single
``kv_lora_rank + qk_rope_head_dim`` latent row per token (the model absorbs ``kv_b``
into Q and onto the output; the attention group carries ``mla=True`` plus the DSA
index dims, and the pool factory / KV cost model / engine gate all key off that
spec), and the all-Triton ``dsa`` backend attends over it (gathered-KV sparse MLA
kernel, identity selection for the dense regimes).
MoE routing knobs mirror the glm4_moe path (sigmoid ``noaux_tc`` router, shared
expert, routed scaling). The DSA indexer geometry rides in ``glm_dsa_args``.

Every resident projection is built from the QuantConfig, so the served precision is whatever the checkpoint's quantization_config declares.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from freetoken.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    detect_expert_quant,
)

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup

from .args import load_args



def _dsa_on(args, num_layers: int) -> bool:
    """DSA serving switch, resolved ONCE here into the attention-group spec (the pool
    factory, the KV cost model, and the backend all read the spec, never the env)."""
    return (
        bool(args.indexer_types[:num_layers])
        and args.index_topk > 0
        and args.index_head_dim > 0
        and os.getenv("FREETOKEN_GLM_DSA", "1") != "0"
    )


def parse_config(hf_config: Any) -> ModelConfig:
    args = load_args(hf_config)
    # Latent-KV MLA: the paged pool stores a single "head" = ckv (kv_lora_rank) | kpe
    # (qk_rope_head_dim); the model absorbs kv_b into Q/O and attends with flashinfer MLA.
    latent_dim = args.kv_lora_rank + args.qk_rope_head_dim  # 576

    # Dev/testing only: cap the layer count (e.g. FREETOKEN_GLM_DSA_MAX_LAYERS=5 -> 3 dense
    # + 2 MoE layers) so the forward path / KV / offload cache can be exercised without
    # pinning the full ~407 GB of experts. Unset in normal use.
    num_layers = hf_config.num_hidden_layers
    _cap = os.environ.get("FREETOKEN_GLM_DSA_MAX_LAYERS")
    if _cap:
        num_layers = min(num_layers, int(_cap))

    rotary_config = RotaryConfig(
        head_dim=args.qk_head_dim,
        rotary_dim=args.qk_rope_head_dim,
        max_position=args.max_position,
        base=args.rope_theta,
        scaling=None,  # rope_type "default"; interleaved rope applied inside the model
    )
    return ModelConfig(
        num_layers=num_layers,
        num_qo_heads=args.num_heads,
        num_kv_heads=1,  # single shared MLA latent
        head_dim=latent_dim,
        hidden_size=hf_config.hidden_size,
        vocab_size=hf_config.vocab_size,
        intermediate_size=hf_config.intermediate_size,
        hidden_act=hf_config.hidden_act,
        rms_norm_eps=hf_config.rms_norm_eps,
        tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
        rotary_config=rotary_config,
        # MLA stores one latent per token (mla=True: single-slab latent pool, 1x cost
        # model). The DSA index dims ride the same spec: the pool factory sizes the
        # index-key slab and the cost model budgets its bytes/token from these fields,
        # so they can never disagree. FREETOKEN_GLM_DSA=0 zeroes them (dense ablation:
        # plain MLAKVCache, no index slab; the backend serves everything through the
        # Triton kernel's identity-selection path).
        attention_groups=(
            FullAttentionGroupConfig(
                name="full",
                layer_ids=tuple(range(num_layers)),
                num_kv_heads=1,
                head_dim=latent_dim,
                rotary_config=rotary_config,
                mla=True,
                index_head_dim=args.index_head_dim if _dsa_on(args, num_layers) else 0,
                num_index_layers=(
                    sum(1 for t in args.indexer_types[:num_layers] if t == "full")
                    if _dsa_on(args, num_layers)
                    else 0
                ),
            ),
        ),
        num_experts=(
            getattr(hf_config, "n_routed_experts", None)
            or getattr(hf_config, "num_experts", 0)
        ),
        num_experts_per_tok=hf_config.num_experts_per_tok,
        moe_intermediate_size=getattr(hf_config, "moe_intermediate_size", 0)
        or hf_config.intermediate_size,
        norm_topk_prob=bool(getattr(hf_config, "norm_topk_prob", True)),
        model_type=getattr(hf_config, "model_type", "glm_moe_dsa"),
        architectures=getattr(hf_config, "architectures", ["GlmMoeDsaForCausalLM"]),
        moe_enabled=True,
        expert_quant=detect_expert_quant(hf_config),
        first_k_dense_replace=int(getattr(hf_config, "first_k_dense_replace", 0)),
        n_shared_experts=int(getattr(hf_config, "n_shared_experts", 0)),
        routed_scaling_factor=float(getattr(hf_config, "routed_scaling_factor", 1.0)),
        n_group=int(getattr(hf_config, "n_group", 1)),
        topk_group=int(getattr(hf_config, "topk_group", 1)),
        attn_sm_scale=args.qk_head_dim**-0.5,
        has_attn_bias=bool(getattr(hf_config, "attention_bias", False)),
        glm_dsa_args=args,
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate GLM-5.2's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits, validate_split_expert_checkpoint

    c, a = model_config, model_config.glm_dsa_args
    shared = c.moe_intermediate_size * max(1, c.n_shared_experts)
    k, layers = c.first_k_dense_replace, range(c.num_layers)
    splits = {
        f"{a.num_heads} MLA heads": a.num_heads % n == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
    }
    quantized = [
        ("self_attn.q_b_proj", 0, layers, (a.num_heads * a.qk_head_dim // n,)),
        ("self_attn.kv_b_proj", 0, layers, (a.num_heads * (a.qk_nope_head_dim + a.v_head_dim) // n,)),
        ("self_attn.o_proj", 1, layers, (a.num_heads * a.v_head_dim // n,)),
    ]
    for what, width, mlp, where in (("dense MLPs", c.intermediate_size, "mlp", layers[:k]), ("shared expert", shared, "mlp.shared_experts", layers[k:])):
        if where:
            splits[f"the {width}-wide {what}"] = width % n == 0
            quantized += [
                (f"{mlp}.gate_proj", 0, where, (width // n,)),
                (f"{mlp}.up_proj", 0, where, (width // n,)),
                (f"{mlp}.down_proj", 1, where, (width // n,)),
            ]
    check_splits("GLM-5.2", n, {**splits, **quant_block_splits(c, quantized)})
    if model_path is not None:
        validate_split_expert_checkpoint(model_path)


__all__ = ["parse_config", "validate_parallel"]
