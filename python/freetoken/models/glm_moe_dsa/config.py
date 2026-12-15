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
from typing import Any

from freetoken.distributed import ParallelGroup
from freetoken.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    detect_expert_quant,
)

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


def validate_parallel(tp: ParallelGroup, model_config: Any, model_path: str | None = None) -> None:
    """Validate GLM-5.2's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    a, n = model_config.glm_dsa_args, tp.size
    if n == 1:
        return
    shared = model_config.moe_intermediate_size * max(1, model_config.n_shared_experts)
    splits = {
        f"{a.num_heads} MLA heads": a.num_heads % n == 0,
        f"the {shared}-wide shared expert": shared % n == 0,
        f"a {model_config.vocab_size}-token vocab": model_config.vocab_size % n == 0,
    }
    if model_config.first_k_dense_replace > 0:
        splits[f"the {model_config.intermediate_size}-wide dense MLPs"] = model_config.intermediate_size % n == 0
    for what, ok in splits.items():
        if not ok:
            raise ValueError(f"GLM-5.2 cannot split {what} {n} ways; pass a --tp that does")
    quant = getattr(model_config, "quant", None)
    if quant is not None:
        from freetoken.layers.quantization.scheme import QuantKind, fp8_block_size

        checked = [
            ("model.layers.0.self_attn.q_b_proj", a.num_heads * a.qk_head_dim),
            ("model.layers.0.self_attn.o_proj", a.num_heads * a.v_head_dim),
        ]
        if model_config.first_k_dense_replace > 0:
            checked.extend([
                ("model.layers.0.mlp.gate_proj", model_config.intermediate_size),
                ("model.layers.0.mlp.down_proj", model_config.intermediate_size),
            ])
        moe_layer = model_config.first_k_dense_replace
        if moe_layer < model_config.num_layers:
            checked.extend([
                (f"model.layers.{moe_layer}.mlp.shared_experts.gate_proj", shared),
                (f"model.layers.{moe_layer}.mlp.shared_experts.down_proj", shared),
            ])
        for name, dim in checked:
            scheme = quant.scheme_for(name)
            if scheme is not None and scheme.kind is QuantKind.FP8_BLOCK:
                block = fp8_block_size(scheme)
                if (dim // n) % block:
                    raise ValueError(
                        f"GLM-5.2 cannot split {name} ({dim}) {n} ways into fp8 blocks of {block}; pass a --tp that does"
                    )
    if model_path is not None:
        from freetoken.distributed.plan import validate_split_expert_checkpoint

        validate_split_expert_checkpoint(model_path)


__all__ = ["parse_config", "validate_parallel"]
