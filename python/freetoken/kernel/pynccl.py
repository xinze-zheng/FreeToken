from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Literal

from freetoken.env import ENV

from .jit import host

if TYPE_CHECKING:
    from abc import abstractmethod

    import torch

    class PyNCCLCommunicator:
        @abstractmethod
        def all_reduce(self, input: torch.Tensor, op: Literal["sum"]) -> None: ...
        @abstractmethod
        def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None: ...
        @abstractmethod
        def get_buffer(self) -> int: ...

else:
    PyNCCLCommunicator = Any


@functools.cache
def _get_pynccl_wrapper_cls():
    import tvm_ffi

    host()  # loading _host registers freetoken.NCCLWrapper
    try:

        @tvm_ffi.register_object("freetoken.NCCLWrapper")
        class PyNCCLImpl(tvm_ffi.Object):
            def __init__(self, *args):
                self.__ffi_init__(*args)

    except ValueError as e:
        # TODO(ROCm): NCCL -> RCCL migration for multi-GPU tensor parallelism on AMD.
        raise RuntimeError("this build of freetoken has no PyNCCL; run with --disable-pynccl") from e

    return PyNCCLImpl


def _use_symmetric_window(
    *,
    tp_rank: int,
    tp_size: int,
    tp_cpu_group: torch.distributed.ProcessGroup,
    max_size_bytes: int,
) -> bool:
    if max_size_bytes <= 0 or tp_size <= 1:
        return False
    override = ENV.PYNCCL_SYMMETRIC.value
    if override is not None:
        return bool(override)
    import torch
    from freetoken.gpu_select import gpu_identity, is_full_nvlink

    local_uuid = gpu_identity(torch.cuda.current_device())["uuid"]
    uuids: list[str | None] = [None] * tp_size
    torch.distributed.all_gather_object(uuids, local_uuid, group=tp_cpu_group)
    return is_full_nvlink(uuids) if tp_rank == 0 else False


def init_pynccl(
    *,
    tp_rank: int,
    tp_size: int,
    tp_cpu_group: torch.distributed.ProcessGroup,
    max_size_bytes: int = 0,
) -> PyNCCLCommunicator:
    import torch

    max_size_bytes = min(max_size_bytes, ENV.PYNCCL_MAX_BUFFER_SIZE.value)

    cls = _get_pynccl_wrapper_cls()
    host().load_nccl()  # open libnccl on every rank before the broadcast, so a bad NCCL fails all ranks the same way

    use_sym = _use_symmetric_window(
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_cpu_group=tp_cpu_group,
        max_size_bytes=max_size_bytes,
    )
    if tp_rank == 0:
        payload: list[Any] = [host().create_nccl_uid(), use_sym]
    else:
        payload = [None, None]
    torch.distributed.broadcast_object_list(
        payload,
        src=0,
        group=tp_cpu_group,
    )

    nccl_id, use_sym = payload
    assert not nccl_id is None, f"Failed to get NCCL unique ID on {tp_rank = }"
    if not use_sym:
        max_size_bytes = 0

    # bypass type checking for the FFI object
    return cls(tp_rank, tp_size, max_size_bytes, nccl_id)  # type: ignore
