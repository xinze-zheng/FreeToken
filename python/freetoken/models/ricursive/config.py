from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from freetoken.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
)

if TYPE_CHECKING:
    from freetoken.distributed import ParallelGroup

# The model card serves up to 1M tokens; the config's 2M rows would pin 1 GiB of VRAM in the fp32 cos/sin table.
_MAX_POSITION = 1 << 20


def parse_config(hf: Any) -> ModelConfig:
    layers = int(hf.num_hidden_layers)
    types = tuple(hf.layer_types)
    if len(types) != layers or set(types) != {"full_attention", "sliding_attention"}:
        raise ValueError("Ricursive requires one full_attention/sliding_attention type per layer")
    if hf.hidden_act != "silu" or not (hf.use_gated_attention and hf.gate_full_precision and hf.use_valres):
        raise ValueError("Ricursive requires SwiGLU, fp32 attention gates and value residuals")
    head_dim, num_kv_heads = int(hf.head_dim), int(hf.num_key_value_heads)
    rope = RotaryConfig(
        head_dim=head_dim, rotary_dim=head_dim,
        max_position=min(int(hf.max_position_embeddings), _MAX_POSITION), base=float(hf.rope_theta), scaling=None,
    )
    return ModelConfig(
        num_layers=layers, num_qo_heads=int(hf.num_attention_heads), num_kv_heads=num_kv_heads,
        head_dim=head_dim, hidden_size=int(hf.hidden_size), vocab_size=int(hf.vocab_size),
        intermediate_size=int(hf.intermediate_size), hidden_act="silu",
        rms_norm_eps=float(hf.rms_norm_eps), tie_word_embeddings=bool(hf.tie_word_embeddings),
        rotary_config=rope, num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0,
        norm_topk_prob=False, model_type="ricursive", architectures=list(hf.architectures),
        use_qk_norm=True, embedding_scale=hf.embed_scale, swiglu_limit=float(hf.ffn_clamp_threshold or 0) or None,
        attention_groups=(
            SWAAttentionGroupConfig(
                name="swa", layer_ids=tuple(i for i, kind in enumerate(types) if kind == "sliding_attention"),
                num_kv_heads=num_kv_heads, head_dim=head_dim, rotary_config=rope,
                sliding_window=int(hf.sliding_window),
            ),
            FullAttentionGroupConfig(
                name="full", layer_ids=tuple(i for i, kind in enumerate(types) if kind == "full_attention"),
                num_kv_heads=num_kv_heads, head_dim=head_dim, rotary_config=replace(rope, rotary_dim=0),
            ),
        ),
    )


def validate_parallel(tp: ParallelGroup, model_config: ModelConfig, model_path: str | None = None) -> None:
    """Validate Ripple's geometry and quant block alignment under ``tp`` before GPU allocation."""
    n = tp.size
    if n == 1:
        return
    from freetoken.distributed.plan import check_splits, quant_block_splits

    c = model_config
    nq, nkv, hd, inter = c.num_qo_heads, c.num_kv_heads, c.head_dim, c.intermediate_size
    splits = {
        f"{nq} query heads": nq % n == 0,
        f"{nkv} KV heads": nkv % n == 0 or n % nkv == 0,
        f"the {inter}-wide MLP": inter % n == 0,
        f"a {c.vocab_size}-token vocab": c.vocab_size % n == 0,
    }
    q, kv_rows, layers = nq * hd // n, max(nkv // n, 1) * hd, range(c.num_layers)
    check_splits("Ripple", n, {**splits, **quant_block_splits(c, [
        ("self_attn.qk_proj", 0, layers, (q, kv_rows)),
        ("self_attn.v_proj", 0, layers, (kv_rows,)),
        ("self_attn.g_proj", 0, layers, (q,)),
        ("self_attn.o_proj", 1, layers, (q,)),
        ("mlp.gate_up_proj", 0, layers, (inter // n,)),
        ("mlp.down_proj", 1, layers, (inter // n,)),
    ])})
