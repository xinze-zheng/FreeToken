from __future__ import annotations

import torch

from freetoken.attention import AttentionSpec
from freetoken.core import get_global_ctx
from freetoken.distributed import HeadShard, ParallelGroup, get_parallel
from freetoken.layers import BaseOP, LinearColParallel, LinearColParallelMerged, LinearRowParallel, RMSNorm
from freetoken.layers.rotary import get_rope
from freetoken.models.config import ModelConfig, SWAAttentionGroupConfig
from freetoken.utils import div_even, nvtx_annotate


class _QKLinear(LinearColParallelMerged):
    """Fused [q | k] projection: q splits evenly by query head, k splits/replicates by KV head."""

    def __init__(
        self,
        input_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        *,
        quant_config=None,
        prefix: str = "",
        group: ParallelGroup | None = None,
    ):
        from freetoken.layers.linear import _LinearTPImpl, _register_linear_shards

        group = group or get_parallel().tp
        local_qo = div_even(num_qo_heads, group.size)
        local_kv = div_even(num_kv_heads, group.size, allow_replicate=True)
        full_q, full_k = num_qo_heads * head_dim, num_kv_heads * head_dim
        local_q, local_k = local_qo * head_dim, local_kv * head_dim
        self._group = group
        _LinearTPImpl.__init__(
            self,
            input_size,
            full_q + full_k,
            input_size,
            local_q + local_k,
            has_bias=False,
            output_sizes=[local_q, local_k],
            quant_config=quant_config,
            prefix=prefix,
        )
        if group.size > 1:
            _register_linear_shards(
                self,
                axis=0,
                group=group,
                segments=((full_q, True), (full_k, HeadShard(0, num_kv_heads))),
            )


class RicursiveAttention(BaseOP):
    """Gated GQA for one sliding-window or full-attention (NoPE) layer.

        q, k = split(qk_proj(x));  v = v_proj(lerp(value_residual, x, blend))
        q = q_norm(q);  k = k_norm(k)            # per-head RMSNorm
        q, k = rope(q, k)                        # sliding layers only
        out = o_proj(attn(q, k, v) * sigmoid(g_proj(x)))

    ``value_res_blend`` is the reference's ``sigmoid(value_res_lambda)``, a constant the loader folds.
    """

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        self.layer_id = layer_id
        group = config.attention_group_for_layer(layer_id)
        tp = get_parallel().tp
        self.num_qo_heads = div_even(config.num_qo_heads, tp.size)
        self.head_dim = config.head_dim
        self.q_dim = self.num_qo_heads * config.head_dim
        self.kv_dim = div_even(config.num_kv_heads, tp.size, allow_replicate=True) * config.head_dim
        H = config.hidden_size
        full_q = config.num_qo_heads * config.head_dim
        full_kv = config.num_kv_heads * config.head_dim
        self.qk_proj = _QKLinear(
            H, self.head_dim, config.num_qo_heads, config.num_kv_heads,
            quant_config=config.quant, prefix=f"{prefix}.qk_proj",
        )
        self.v_proj = LinearColParallel(
            H, full_kv, has_bias=False, num_heads=config.num_kv_heads, quant_config=config.quant, prefix=f"{prefix}.v_proj",
        )
        self.g_proj = LinearColParallel(H, full_q, has_bias=False, quant_config=config.quant, prefix=f"{prefix}.g_proj")
        self.o_proj = LinearRowParallel(full_q, H, has_bias=False, quant_config=config.quant, prefix=f"{prefix}.o_proj")
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.value_res_blend = torch.empty(1)
        self.attn_spec = AttentionSpec(
            sliding_window=group.sliding_window if isinstance(group, SWAAttentionGroupConfig) else None,
        )
        rope = group.rotary_config
        self.rotary = get_rope(
            head_dim=self.head_dim, rotary_dim=rope.rotary_dim, max_position=rope.max_position, base=rope.base,
        ) if rope.rotary_dim else None

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor, value_residual: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q, k = self.qk_proj.forward(x).split((self.q_dim, self.kv_dim), dim=-1)
        v = self.v_proj.forward(torch.lerp(value_residual, x, self.value_res_blend))
        # The reference's gate_full_precision needs no cast: bf16 sigmoid already computes in fp32 and rounds once.
        gate = torch.sigmoid(self.g_proj.forward(x))
        # Flatten heads for FlashInfer's 2D CUDA norm.
        q = self.q_norm.forward(q.reshape(-1, self.head_dim)).reshape(-1, self.q_dim)
        k = self.k_norm.forward(k.reshape(-1, self.head_dim)).reshape(-1, self.kv_dim)
        if self.rotary is not None:
            q, k = self.rotary.forward(ctx.batch.get_attn_positions(), q, k)
        out = ctx.attn_backend.forward(
            q.view(-1, self.num_qo_heads, self.head_dim), k, v, self.layer_id, ctx.batch, attn_spec=self.attn_spec,
        )
        return self.o_proj.forward(out.reshape(-1, self.q_dim) * gate)
