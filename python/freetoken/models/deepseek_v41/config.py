"""Engine-facing config for DeepSeek-V4.1-Flash.

``parse_config`` maps the standard transformer fields into :class:`ModelConfig`, carries the full
:class:`DeepseekV41Args` in ``ModelConfig.dsv41_args`` for the model module and the KV pool (which
sizes its tiers from it), and declares the ``v41`` variant of the DSV4 attention group.
The engine reconciles the runtime knobs (``max_seq_len``, ``swa_decoder_replay``) onto ``dsv41_args``
at config resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from freetoken.models.config import DSV4AttentionGroupConfig, ModelConfig, RotaryConfig

from .args import DeepseekV41Args

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup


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


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate DeepSeek-V4.1's geometry and checkpoint compatibility under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits, validate_split_expert_checkpoint

    a = model_config.dsv41_args
    splits = {
        f"{a.o_groups} output groups (of {a.n_heads // a.o_groups} heads)": a.o_groups % n == 0,
        f"the {a.moe_inter_dim}-wide shared expert": a.moe_inter_dim % n == 0,
        f"a {a.vocab_size}-token vocab": a.vocab_size % n == 0,
    }
    heads, groups, inter = a.n_heads * a.head_dim // n, a.o_groups * a.o_lora_rank // n, a.moe_inter_dim // n
    layers = range(a.n_layers)
    check_splits("DeepSeek-V4.1", n, {**splits, **quant_block_splits(model_config, [
        ("attn.wq_b", 0, layers, (heads,)),
        ("attn.wo_a", 0, layers, (groups,)),
        ("attn.wo_b", 1, layers, (groups,)),
        ("ffn.shared_experts.w1", 0, layers, (inter,)),
        ("ffn.shared_experts.w3", 0, layers, (inter,)),
        ("ffn.shared_experts.w2", 1, layers, (inter,)),
    ])})
    if model_path is not None:
        validate_split_expert_checkpoint(model_path)


__all__ = ["model_config_from_args", "parse_config", "validate_parallel"]
