"""Engine-facing config for DeepSeek-V4.1-Flash.

``parse_config`` maps the standard transformer fields into :class:`ModelConfig`, carries the full
:class:`DeepseekV41Args` in ``ModelConfig.dsv41_args`` for the model module and the KV pool (which
sizes its tiers from it), and declares the ``v41`` variant of the DSV4 attention group.
The engine reconciles the runtime knobs (``max_seq_len``, ``swa_decoder_replay``) onto ``dsv41_args``
at config resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from freetoken.distributed import ParallelGroup
from freetoken.models.config import DSV4AttentionGroupConfig, ModelConfig, RotaryConfig

from .args import DeepseekV41Args


@dataclass(frozen=True)
class VisionConfig:
    num_hidden_layers: int = 32
    hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 2816
    patch_size: int = 14
    rope_theta: float = 10000.0
    downsample_ratio: int = 3
    max_image_tokens: int = 1024
    min_pixels: int = 544 * 544
    max_wh_ratio: float | None = None


def model_config_from_args(args: DeepseekV41Args, *, max_position: int, vision: VisionConfig | None = None, image_token_id: int | None = None) -> ModelConfig:
    """The ModelConfig of a DeepSeek-V4.1 text tower, from the HF config or a GGUF's metadata."""
    return ModelConfig(
        num_layers=args.n_layers,
        num_qo_heads=args.n_heads,
        num_kv_heads=1,  # one shared latent KV head (K == V)
        head_dim=args.head_dim,
        hidden_size=args.dim,
        vocab_size=args.vocab_size,
        intermediate_size=args.moe_inter_dim,
        hidden_act="silu",
        rms_norm_eps=args.norm_eps,
        tie_word_embeddings=False,
        rotary_config=RotaryConfig(
            head_dim=args.head_dim,
            rotary_dim=args.rope_head_dim,
            max_position=max_position,
            base=args.rope_theta,
            scaling={
                "rope_type": "yarn",
                "factor": args.rope_factor,
                "beta_fast": args.beta_fast,
                "beta_slow": args.beta_slow,
                "original_max_position_embeddings": args.original_seq_len,
            },
        ),
        num_experts=args.n_routed_experts,
        num_experts_per_tok=args.n_activated_experts,
        moe_intermediate_size=args.moe_inter_dim,
        norm_topk_prob=args.norm_topk_prob,
        n_shared_experts=args.n_shared_experts,
        routed_scaling_factor=args.route_scale,
        swiglu_limit=args.swiglu_limit,
        model_type="deepseek_v41",
        architectures=["DeepseekV41ForCausalLM"],
        moe_enabled=True,
        expert_quant="ds_fp4",
        attn_sm_scale=args.head_dim**-0.5,
        dsv41_args=args,
        vision_config=vision,
        image_token_id=image_token_id,
        attention_groups=(
            DSV4AttentionGroupConfig(
                name="dsv41",
                layer_ids=tuple(range(args.n_layers)),
                num_kv_heads=1,
                head_dim=args.head_dim,
                sliding_window=args.window_size,
                variant="v41",
            ),
        ),
    )


def parse_config(hf_config: Any) -> ModelConfig:
    args = DeepseekV41Args.from_hf(hf_config)
    text = getattr(hf_config, "text_config", None) or hf_config
    max_position = int(getattr(text, "max_position_embeddings", 0) or getattr(hf_config, "max_position_embeddings", 0) or 0)
    if max_position <= 0:
        max_position = int(args.original_seq_len * args.rope_factor)
    vc = getattr(hf_config, "vision_config", None)
    vision = VisionConfig(**{f.name: getattr(vc, f.name, f.default) for f in fields(VisionConfig)}) if vc is not None else None
    return model_config_from_args(args, max_position=max_position, vision=vision, image_token_id=getattr(hf_config, "image_token_id", None))


def validate_parallel(tp: ParallelGroup, model_config: Any, model_path: str | None = None) -> None:
    """Validate DeepSeek-V4.1's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    a, n = model_config.dsv41_args, tp.size
    if n == 1:
        return
    splits = {
        f"{a.o_groups} output groups (of {a.n_heads // a.o_groups} heads)": a.o_groups % n == 0 and a.n_heads % n == 0,
        f"the {a.moe_inter_dim}-wide shared expert": a.moe_inter_dim % n == 0,
        f"a {a.vocab_size}-token vocab": a.vocab_size % n == 0,
    }
    for what, ok in splits.items():
        if not ok:
            raise ValueError(f"DeepSeek-V4.1 cannot split {what} {n} ways; pass a --tp that does")
    quant = getattr(model_config, "quant", None)
    if quant is not None:
        from freetoken.layers.quantization.scheme import QuantKind, fp8_block_size

        for name, dim in (
            ("model.layers.0.attn.wq_b", a.n_heads * a.head_dim),
            ("model.layers.0.attn.wo_a", a.o_groups * a.o_lora_rank),
            ("model.layers.0.attn.wo_b", a.o_groups * a.o_lora_rank),
            ("model.layers.0.ffn.shared_experts.w1", a.moe_inter_dim),
            ("model.layers.0.ffn.shared_experts.w2", a.moe_inter_dim),
            ("model.layers.0.ffn.shared_experts.w3", a.moe_inter_dim),
        ):
            scheme = quant.scheme_for(name)
            if scheme is not None and scheme.kind is QuantKind.FP8_BLOCK:
                block = fp8_block_size(scheme)
                if (dim // n) % block:
                    raise ValueError(
                        f"DeepSeek-V4.1 cannot split {name} ({dim}) {n} ways into fp8 blocks of {block}; pass a --tp that does"
                    )
    if model_path is not None:
        from freetoken.distributed.plan import validate_split_expert_checkpoint

        validate_split_expert_checkpoint(model_path)


def validate_gguf_parallel(tp: ParallelGroup, model_config: Any, model_path: str | None = None) -> None:
    if tp.size > 1:
        raise ValueError("DeepSeek-V4.1 GGUF files serve --tp 1 only: their ggml experts cannot be sliced across GPUs")


__all__ = ["model_config_from_args", "parse_config", "validate_parallel", "validate_gguf_parallel"]
