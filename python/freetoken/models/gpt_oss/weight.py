from __future__ import annotations

from typing import Iterator

import safetensors
import torch
from freetoken.layers.quantization import QuantKind
from freetoken.distributed import DistributedInfo
from freetoken.models.loader import (
    MergeRule,
    iter_merged_tensors,
    iter_root_safetensor_files_from_index,
)

_MERGE_RULES = {
    ".q_proj": MergeRule(".qkv_proj", "q", ("q", "k", "v")),
    ".k_proj": MergeRule(".qkv_proj", "k", ("q", "k", "v")),
    ".v_proj": MergeRule(".qkv_proj", "v", ("q", "k", "v")),
}


def local_mxfp4_intermediate_range(
    intermediate_size: int,
    *,
    rank: int,
    world_size: int,
) -> tuple[int, int, int]:
    if intermediate_size % 32 != 0:
        raise ValueError("GPT-OSS MXFP4 intermediate size must be divisible by 32")
    blocks = intermediate_size // 32
    blocks_per_rank = (blocks + world_size - 1) // world_size
    local_intermediate = blocks_per_rank * 32
    start = rank * local_intermediate
    end = min((rank + 1) * local_intermediate, intermediate_size)
    return start, end, local_intermediate


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    def tensors() -> Iterator[tuple[str, torch.Tensor]]:
        for file in iter_root_safetensor_files_from_index(model_path):
            with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
                for raw_name in f.keys():
                    is_expert = ".mlp.experts." in raw_name
                    if is_expert and not include_moe_experts:
                        continue
                    if not is_expert and not include_non_moe:
                        continue
                    yield raw_name, f.get_tensor(raw_name)

    yield from iter_merged_tensors(
        tensors(),
        _MERGE_RULES,
        model_name="gpt_oss",
    )


def _expert_layer_and_name(key: str) -> tuple[int, str] | None:
    parts = key.split(".")
    if len(parts) < 6 or parts[0] != "model" or parts[1] != "layers":
        return None
    if parts[4] != "experts":
        return None
    try:
        layer_id = int(parts[2])
    except ValueError:
        return None
    return layer_id, parts[5]


def _read_safetensor_slice(
    f,
    name: str,
    slices: tuple[slice, ...],
) -> torch.Tensor:
    if all(s == slice(None) for s in slices):
        return f.get_tensor(name)
    return f.get_slice(name)[slices]


_EXPERT_SOURCES = (
    "gate_up_proj_blocks", "gate_up_proj_scales", "gate_up_proj_bias",
    "down_proj_blocks", "down_proj_scales", "down_proj_bias",
)


def _source_slices(config, tp_info) -> dict[str, tuple[str, tuple[slice, ...]]]:
    """HF expert tensor -> (piece role, this rank's slice of the intermediate axis)."""
    tp_start, tp_end, _ = local_mxfp4_intermediate_range(
        config.moe_intermediate_size, rank=tp_info.rank, world_size=tp_info.size
    )
    tp_end = max(tp_start, tp_end)
    rows = slice(2 * tp_start, 2 * tp_end)
    cols = slice(tp_start // 32, tp_end // 32)
    return {
        "gate_up_proj_blocks": ("gate_up", (slice(None), rows, slice(None), slice(None))),
        "gate_up_proj_scales": ("gate_up_scale", (slice(None), rows, slice(None))),
        "gate_up_proj_bias": ("gate_up_bias", (slice(None), rows)),
        "down_proj_blocks": ("down", (slice(None), slice(None), cols, slice(None))),
        "down_proj_scales": ("down_scale", (slice(None), slice(None), cols)),
        "down_proj_bias": ("down_bias", (slice(None), slice(None))),
    }


def iter_expert_pieces(model_path: str, config, kind: QuantKind, *, layers=None, parallel: bool = False, workers: int = 8, chunk: int = 8 << 20):
    """gpt-oss experts as HF ships them, one piece per layer: stacked ``[E, ...]`` mxfp4
    ``_blocks`` / ``_scales`` / ``_bias`` tensors sliced to this rank's intermediate range."""
    if kind is not QuantKind.MXFP4:
        return None
    if config.moe_weight_format != "mxfp4":
        raise ValueError("GPT-OSS offload requires MXFP4 expert weights")
    slices = _source_slices(config, DistributedInfo(rank=0, size=1))
    num_layers, num_experts = config.num_layers, config.num_experts
    keep = None if layers is None else set(layers)

    def _is_expert(name: str) -> bool:
        info = _expert_layer_and_name(name)
        return info is not None and 0 <= info[0] < num_layers and (keep is None or info[0] in keep)

    def _tensors():
        if parallel:
            from freetoken.models.weight import iter_expert_tensors_parallel

            for name, whole in iter_expert_tensors_parallel(model_path, _is_expert, workers=workers, chunk=chunk):
                _, source = _expert_layer_and_name(name)
                yield name, whole[slices[source][1]]
            return
        for file in iter_root_safetensor_files_from_index(model_path):
            with safetensors.safe_open(file, framework="pt", device="cpu") as f:
                for name in f.keys():
                    info = _expert_layer_and_name(name)
                    if info is None:
                        continue
                    layer_id, source = info
                    if not 0 <= layer_id < num_layers:
                        raise ValueError(f"Unexpected GPT-OSS expert layer in checkpoint: {name}")
                    if keep is not None and layer_id not in keep:
                        continue
                    if source not in slices:
                        raise ValueError(f"Unexpected GPT-OSS expert source: {name}")
                    yield name, _read_safetensor_slice(f, name, slices[source][1])

    def _pieces():
        pending: dict[int, dict[str, torch.Tensor]] = {}
        for name, tensor in _tensors():
            layer_id, source = _expert_layer_and_name(name)
            role = slices[source][0]
            if role == "down_bias" and tp_info.rank != 0:
                tensor = torch.zeros_like(tensor)  # the TP reduction adds the bias once, on rank 0
            piece = pending.setdefault(layer_id, {})
            piece[role] = tensor
            if len(piece) == len(_EXPERT_SOURCES):
                del pending[layer_id]
                yield layer_id, 0, num_experts, piece
        if pending:
            raise ValueError(f"Missing GPT-OSS expert tensors for layers {sorted(pending)[:8]}")

    return _pieces()


__all__ = [
    "iter_weights",
    "iter_expert_pieces",
    "local_mxfp4_intermediate_range",
    "shard_gpt_oss_tensor",
]
