"""SwiGLU MLP for GLM-5.2's leading dense layers and per-layer shared experts.

Every projection is built from the QuantConfig, so it serves whatever precision the checkpoint stores (bf16 under NVIDIA's NVFP4 recipe, which only quantizes the routed experts).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn.functional as F
from freetoken.distributed import ParallelGroup, get_parallel
from freetoken.layers import BaseOP, LinearColParallel, LinearRowParallel
from freetoken.utils import nvtx_annotate

if TYPE_CHECKING:
    import torch


class GlmDsaGatedMLP(BaseOP):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        group: ParallelGroup | None = None,
        quant_config=None,
        prefix: str = "",
    ):
        group = group or get_parallel().tp
        self.gate_proj = LinearColParallel(hidden_size, intermediate_size, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.gate_proj", group=group)
        self.up_proj = LinearColParallel(hidden_size, intermediate_size, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.up_proj", group=group)
        self.down_proj = LinearRowParallel(intermediate_size, hidden_size, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.down_proj", group=group)

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """``reduce=False`` returns this rank's partial sum, for a caller that folds it into a later all-reduce."""
        gate = self.gate_proj.forward(x)
        up = self.up_proj.forward(x)
        del x
        return self.down_proj.forward(F.silu(gate) * up, reduce=reduce)


__all__ = ["GlmDsaGatedMLP"]
