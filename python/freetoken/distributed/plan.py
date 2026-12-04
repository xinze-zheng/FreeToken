"""Process-group abstraction (``ParallelGroup`` / ``ParallelState``) and meta-model weight ``ShardSpec``s.

A ``ParallelGroup`` owns both its logical geometry (``rank``, ``size``, known before CUDA/NCCL initialization) and its
bound ``DistributedImpl`` (bound once after communication setup). Layers read ``get_parallel().tp`` at construction,
register load-time ``ShardSpec`` entries paired with the same group, and call collectives on that group directly. The
engine slices dense weights uniformly with ``shard_weights(model, weights)`` while keeping ``weight.py`` single-rank.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Protocol, Union

import torch

from .impl import DistributedImpl

if TYPE_CHECKING:
    from freetoken.layers.quantization.moe.shard import Interval


class ParallelGroup:
    """One process group: logical rank/size known before CUDA, collective impl bound once after comm init."""

    def __init__(self, rank: int = 0, size: int = 1, *, impl: DistributedImpl | None = None):
        if not 0 <= rank < size:
            raise ValueError(f"rank {rank} is outside a parallel group of size {size}")
        self.rank = rank
        self.size = size
        self._impl: DistributedImpl | None = None
        if impl is not None:
            self.bind(impl)

    @property
    def is_bound(self) -> bool:
        return self.size == 1 or self._impl is not None

    def is_primary(self) -> bool:
        return self.rank == 0

    def bind(self, impl: DistributedImpl) -> None:
        if self.size == 1:
            return
        if self._impl is not None:
            raise RuntimeError("ParallelGroup communicator is already bound")
        self._impl = impl

    def close(self) -> None:
        self._impl = None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if self._impl is None:
            raise RuntimeError(f"ParallelGroup(rank={self.rank}, size={self.size}) has no bound communicator")
        return self._impl.all_reduce(x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if self._impl is None:
            raise RuntimeError(f"ParallelGroup(rank={self.rank}, size={self.size}) has no bound communicator")
        return self._impl.all_gather(x)

    def __repr__(self) -> str:
        return f"ParallelGroup(rank={self.rank}, size={self.size}, bound={self.is_bound})"


SINGLE_GROUP = ParallelGroup(0, 1)


@dataclass
class ParallelState:
    """Active process groups (and split-expert interval, when routed experts split) for this rank."""

    tp: ParallelGroup
    # [start, stop) of each routed expert's intermediate dim this rank computes; None when unsplit
    expert_shard: Interval | None = None


_PARALLEL_STATE: ParallelState | None = None


def set_parallel_state(state: ParallelState | None) -> None:
    global _PARALLEL_STATE
    _PARALLEL_STATE = state


def try_get_parallel() -> ParallelState | None:
    return _PARALLEL_STATE


def get_parallel() -> ParallelState:
    if _PARALLEL_STATE is not None:
        return _PARALLEL_STATE
    # Bridge for standalone single-GPU tools/tests that only called set_tp_info(0, 1).
    from .info import try_get_tp_info

    info = try_get_tp_info()
    if info is not None and info.size == 1:
        return ParallelState(tp=SINGLE_GROUP)
    raise RuntimeError("ParallelState has not been set")


def destroy_parallel_state() -> None:
    global _PARALLEL_STATE
    if _PARALLEL_STATE is not None:
        _PARALLEL_STATE.tp.close()
        _PARALLEL_STATE = None


@contextlib.contextmanager
def parallel_state(
    *,
    tp: ParallelGroup | None = None,
    expert_shard: Interval | None = None,
):
    """Temporarily install a ``ParallelState`` (for unit tests) and restore the prior state on exit."""
    global _PARALLEL_STATE
    prev = _PARALLEL_STATE
    _PARALLEL_STATE = ParallelState(tp=tp or SINGLE_GROUP, expert_shard=expert_shard)
    try:
        yield _PARALLEL_STATE
    finally:
        _PARALLEL_STATE = prev


@dataclass(frozen=True)
class TensorPartition:
    """One axis of a tensor cut into ``size`` equal contiguous parts; rank ``rank`` keeps its part."""

    axis: int
    rank: int
    size: int

    def slice(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return tensor
        n = tensor.shape[self.axis]
        if n % self.size:
            raise ValueError(f"cannot split axis {self.axis} of a {tuple(tensor.shape)} tensor {self.size} ways")
        step = n // self.size
        # a copy, so the whole tensor's storage is not kept alive by this rank's part
        return tensor.narrow(self.axis, self.rank * step, step).clone()


class ShardSpec(Protocol):
    """Load-time slicing rule attached to a meta-model tensor parameter by the layer that owns it."""

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor: ...


@dataclass(frozen=True)
class ShardEntry:
    """A ``ShardSpec`` paired with the ``ParallelGroup`` whose rank/size slices it."""

    spec: ShardSpec
    group: ParallelGroup


@dataclass(frozen=True)
class AxisShard:
    """Shard a tensor evenly along ``axis`` across a group."""

    axis: int

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if size == 1:
            return tensor
        return TensorPartition(self.axis, rank, size).slice(tensor)


@dataclass(frozen=True)
class OnceShard:
    """Rank 0 keeps the tensor; other ranks receive zeros of the same shape/dtype (e.g. row-parallel bias)."""

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if size == 1 or rank == 0:
            return tensor
        return torch.zeros_like(tensor)


@dataclass(frozen=True)
class HeadShard:
    """Shard ``num_heads`` heads along ``axis``: evenly when ``num_heads >= size``, else replicate one head per rank."""

    axis: int
    num_heads: int

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if size == 1:
            return tensor
        if self.num_heads >= size:
            if self.num_heads % size:
                raise ValueError(f"cannot split {self.num_heads} heads {size} ways")
            return TensorPartition(self.axis, rank, size).slice(tensor)
        if size % self.num_heads:
            raise ValueError(f"cannot replicate {self.num_heads} heads across {size} ranks")
        n = tensor.shape[self.axis]
        if n % self.num_heads:
            raise ValueError(
                f"cannot slice {self.num_heads} heads along axis {self.axis} of a {tuple(tensor.shape)} tensor"
            )
        step = n // self.num_heads
        head = rank * self.num_heads // size
        return tensor.narrow(self.axis, head * step, step).clone()


SegmentRule = Union[bool, ShardSpec]


@dataclass(frozen=True)
class SegmentedShard:
    """Shard a concatenated tensor along ``axis``, slicing each ``(size, rule)`` segment independently.

    ``rule`` is ``True`` (even split along ``axis``), ``False`` (keep whole), or a :class:`ShardSpec`
    (such as :class:`HeadShard` for KV heads that may replicate when ``num_heads < size``).
    """

    axis: int
    segments: tuple[tuple[int, SegmentRule], ...]

    def slice(self, tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
        if size == 1:
            return tensor
        expected = sum(seg_size for seg_size, _ in self.segments)
        if expected != tensor.shape[self.axis]:
            raise ValueError(
                f"tensor has size {tensor.shape[self.axis]} along axis {self.axis}, "
                f"expected {expected} from segments {self.segments}"
            )
        part = TensorPartition(self.axis, rank, size)
        chunks = tensor.split([seg_size for seg_size, _ in self.segments], dim=self.axis)
        out = []
        for chunk, (_, rule) in zip(chunks, self.segments):
            if isinstance(rule, bool):
                out.append(part.slice(chunk) if rule else chunk)
            else:
                out.append(rule.slice(chunk, rank, size))
        return torch.cat(out, dim=self.axis)


def collect_shard_specs(model: Any) -> dict[str, ShardEntry]:
    """Collect ``state_dict``-keyed ``ShardEntry`` declarations on a meta-built model."""
    return model.shard_specs()


def shard_weights(
    model: Any,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Slice loaded dense weights using each parameter's registered ``(ShardSpec, ParallelGroup)``."""
    specs = collect_shard_specs(model)
    if not specs:
        yield from weights
        return
    for name, tensor in weights:
        entry = specs.get(name)
        if entry is not None and entry.group.size > 1:
            yield name, entry.spec.slice(tensor, entry.group.rank, entry.group.size)
        else:
            yield name, tensor


def validate_split_expert_checkpoint(model_path: str) -> None:
    """Reject checkpoints whose routed experts cannot be sliced across ranks (e.g. FTW whole-expert banks)."""
    from freetoken.checkpoint.ftw import is_ftw_checkpoint

    if is_ftw_checkpoint(model_path):
        raise ValueError(
            f"{model_path} is an FTW checkpoint, whose banks hold whole experts; tensor parallelism slices them from "
            "the original checkpoint, so serve that instead"
        )


def split_align(config: Any, prefix: str, axis: int) -> int:
    """Alignment a split of the projection at ``prefix`` along ``axis`` (0: output rows, 1: input cols) must keep
    under its quant scheme: block-fp8 splits on block edges both ways, NVFP4 and MX formats on input-group edges."""
    from freetoken.layers.quantization import QuantKind
    from freetoken.layers.quantization.scheme import MX_GROUP, NVFP4_GROUP, fp8_block_size

    quant = getattr(config, "quant", None)
    scheme = quant.scheme_for(prefix) if quant is not None else None
    if scheme is None:
        return 1
    if scheme.kind is QuantKind.FP8_BLOCK:
        return fp8_block_size(scheme)
    if axis == 0:
        return 1
    if scheme.kind is QuantKind.NVFP4:
        return NVFP4_GROUP
    if scheme.kind in (QuantKind.MXFP8, QuantKind.MXFP4):
        return MX_GROUP
    return 1


def quant_block_splits(
    config: Any,
    quantized: Iterable[tuple[str, int, Iterable[int], Iterable[int]]],
) -> dict[str, bool]:
    """``check_splits`` entries for split quantized projections: each ``(leaf, axis, layers, per-rank widths)`` names
    ``model.layers.{layer}.{leaf}`` and the per-rank widths along ``axis`` (0: output rows, 1: input cols)."""
    out: dict[str, bool] = {}
    for leaf, axis, layers, widths in quantized:
        widths = tuple(widths)
        align = math.lcm(1, *(split_align(config, f"model.layers.{layer}.{leaf}", axis) for layer in layers))
        if align > 1:
            per_rank = f"{'/'.join(map(str, widths))} {('rows', 'columns')[axis]} per rank"
            out[f"{leaf} ({per_rank}) into {align}-wide quant blocks"] = all(w % align == 0 for w in widths)
    return out


def check_splits(family: str, tp_size: int, splits: dict[str, bool]) -> None:
    """Validate that every sharded dimension in ``splits`` divides cleanly for ``tp_size``."""
    for what, ok in splits.items():
        if not ok:
            raise ValueError(f"{family} cannot split {what} {tp_size} ways; pass a --tp that does")


__all__ = [
    "ParallelGroup",
    "ParallelState",
    "SINGLE_GROUP",
    "set_parallel_state",
    "get_parallel",
    "try_get_parallel",
    "destroy_parallel_state",
    "parallel_state",
    "AxisShard",
    "HeadShard",
    "OnceShard",
    "SegmentedShard",
    "ShardEntry",
    "ShardSpec",
    "TensorPartition",
    "check_splits",
    "collect_shard_specs",
    "quant_block_splits",
    "shard_weights",
    "split_align",
    "validate_split_expert_checkpoint",
]
