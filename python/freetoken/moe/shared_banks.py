"""Host expert banks of placed expert shards, each loaded once and shared by the ranks that use it.

Every bank of an ``ExpertPlacement`` is a ``memfd`` region whose pages are bound to its NUMA node.
All ranks map all banks while loading: each rank reads one disjoint range of MoE layers from the
checkpoint and packs every bank's slice of those layers, so the checkpoint is read once whatever
the placement. Afterwards a rank keeps serving from one bank: under ``numa`` placement the ranks
of a node share their node's bank (one copy per node, which the node's CPU pool also reads);
under ``rank`` placement each rank has its own.
"""

from __future__ import annotations

import ctypes
import gc
import math
import mmap
import os
import platform
from typing import Callable

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

_PAGE = 4096
_MPOL_BIND = 2
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}

# mappings and fds live as long as the process: the offload cache and the CPU pool read the banks forever
_LIVE: list = []


def bind_to_node(addr: int, nbytes: int, node: int | None) -> bool:
    """Bind ``[addr, addr + nbytes)``'s future pages to NUMA ``node`` (MPOL_BIND); False if the kernel refused.

    Must run before the pages are first touched. On a shared mapping the policy belongs to the
    shared object, so whichever process faults a page in, it lands on ``node``."""
    if node is None:
        return True
    nr = _SYS_MBIND.get(platform.machine())
    if nr is None:
        return False
    bits = 8 * ctypes.sizeof(ctypes.c_ulong)
    mask = (ctypes.c_ulong * (node // bits + 1))()
    mask[node // bits] = 1 << (node % bits)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    ok = libc.syscall(nr, ctypes.c_void_p(addr), ctypes.c_ulong(nbytes), _MPOL_BIND, mask, ctypes.c_ulong(len(mask) * bits + 1), 0) == 0
    if not ok:
        err = ctypes.get_errno()
        logger.warning(f"mbind of {nbytes / 2**30:.1f} GiB of expert banks to NUMA node {node} failed: {os.strerror(err)}; leaving them unbound")
    return ok


def _round_page(n: int) -> int:
    return -(-n // _PAGE) * _PAGE


class SharedBank:
    """One bank carved out of a :class:`SharedBankArena`; quacks like ``host_banks.HostBank`` for the bank builder."""

    __slots__ = ("tensor", "addr", "nbytes", "offset", "_span", "_pinned")

    def __init__(self, arena: "SharedBankArena", offset: int, shape: tuple[int, ...], dtype: torch.dtype):
        self.nbytes = math.prod(shape) * dtype.itemsize
        self.offset = offset
        self._span = _round_page(self.nbytes)
        self.addr = arena.addr + offset
        self.tensor = torch.frombuffer(arena.buffer, dtype=dtype, count=self.nbytes // dtype.itemsize, offset=offset).view(*shape)
        self._pinned = False

    @property
    def residency(self):
        from freetoken.moe.host_banks import HostResidency

        return HostResidency.PINNED if self._pinned else HostResidency.PAGEABLE

    def pin(self) -> None:
        if self._pinned:
            return
        from freetoken.kernel.pinned import host_register

        if self._span:
            host_register(self.addr, self._span)
        self._pinned = True

    def lock(self) -> None:
        raise ValueError("shared NUMA expert banks are always pinned; they do not combine with OS-locked layers")


class SharedBankArena:
    """A ``memfd`` region bound to one NUMA node, handed out as page-aligned banks."""

    def __init__(self, nbytes: int, node: int | None, *, keep_alive: bool = True):
        self.size = _round_page(max(nbytes, 1))
        self.node = node
        self.fd = os.memfd_create("freetoken-expert-banks", 0)
        try:
            os.ftruncate(self.fd, self.size)
            self.buffer = mmap.mmap(self.fd, self.size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
        self.bound = bind_to_node(self.addr, self.size, node)
        self._next = 0
        self.banks: list[SharedBank] = []
        if keep_alive:
            _LIVE.extend((self.buffer, self.fd))

    def close_fd(self) -> None:
        """Close the backing memfd descriptor once peers have mapped it; the mmap keeps the pages alive."""
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def close(self) -> None:
        """Unmap this arena and close its backing descriptor (only safe once no tensor views remain)."""
        self.banks.clear()
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None
        self.close_fd()

    def allocate(self, shape: tuple[int, ...], dtype: torch.dtype) -> SharedBank:
        bank = SharedBank(self, self._next, tuple(shape), dtype)
        if self._next + bank._span > self.size:
            raise ValueError(f"shared expert banks overflow their {self.size} byte arena")
        self._next += bank._span
        self.banks.append(bank)
        return bank

    def handle(self) -> dict:
        """What a peer on the same host needs to map this arena."""
        return {"path": f"/proc/{os.getpid()}/fd/{self.fd}", "size": self.size, "node": self.node}


def attach_arena(handle: dict, *, keep_alive: bool = True) -> tuple[mmap.mmap, int]:
    """Map a peer's arena; returns the mapping and its address. The pages are the owner's, not a copy."""
    fd = os.open(handle["path"], os.O_RDWR)
    try:
        buffer = mmap.mmap(fd, handle["size"], flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        os.close(fd)
    if keep_alive:
        _LIVE.append(buffer)
    return buffer, ctypes.addressof(ctypes.c_char.from_buffer(buffer))


def arena_bytes(layout: dict, num_experts: int, num_layers: int) -> int:
    """Bytes an arena needs for ``num_layers`` layers of banks in ``layout`` (page-aligned per bank)."""
    return num_layers * sum(
        _round_page(num_experts * math.prod(spec.shape) * spec.dtype.itemsize) for spec in layout.values() if not spec.resident
    )


def low_ram_arena_bytes(layout: dict, dram_total: int) -> int:
    """Bytes a unified low-ram DRAM arena needs for dram_total rows in layout (page-aligned per bank)."""
    return sum(
        _round_page(dram_total * math.prod(spec.shape) * spec.dtype.itemsize)
        for spec in layout.values()
        if not spec.resident
    )


class _TempSharedArena:
    """Temporary memfd staging arena for wave-loading multi-GPU VRAM experts; closed immediately after load."""

    def __init__(self, nbytes: int, node: int | None):
        self.size = _round_page(max(nbytes, 1))
        self.node = node
        self.fd = os.memfd_create("freetoken-lowram-stage", 0)
        os.ftruncate(self.fd, self.size)
        self.buffer = mmap.mmap(self.fd, self.size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
        bind_to_node(self.addr, self.size, node)
        self._next = 0

    def allocate_offset(self, shape: tuple[int, ...], dtype: torch.dtype) -> int:
        nbytes = math.prod(shape) * dtype.itemsize
        span = _round_page(nbytes)
        off = self._next
        if off + span > self.size:
            raise ValueError(f"temp staging arena overflow ({off + span} > {self.size})")
        self._next += span
        return off

    def handle(self) -> dict:
        return {"path": f"/proc/{os.getpid()}/fd/{self.fd}", "size": self.size, "node": self.node}

    def close(self) -> None:
        try:
            self.buffer.close()
        finally:
            os.close(self.fd)


def _attach_temp_arena(handle: dict) -> mmap.mmap:
    fd = os.open(handle["path"], os.O_RDWR)
    try:
        return mmap.mmap(fd, handle["size"], flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        os.close(fd)


def _gather(group, value) -> list:
    import torch.distributed as dist

    out: list = [None] * dist.get_world_size(group)
    dist.all_gather_object(out, value, group=group)
    return out


def _raise_any(group, failure: BaseException | None) -> None:
    """Every rank reaches this; all of them raise if one failed, so none waits out the timeout."""
    errors = [e for e in _gather(group, None if failure is None else f"{type(failure).__name__}: {failure}") if e]
    if failure is not None:
        raise failure
    if errors:
        raise RuntimeError(f"another rank's expert bank load failed: {errors[0]}")


def check_node_memory(placement, bank_bytes: list[int], node_bytes: Callable[[int], int | None] | None = None) -> None:
    """Refuse banks that outgrow their NUMA node's RAM. They are bound to it (MPOL_BIND), so instead of spilling to
    another node the kernel would kill a rank partway through the load."""
    from freetoken.moe.placement import node_memory_bytes

    need: dict[int, int] = {}
    ranks: dict[int, list[int]] = {}
    for bank, nbytes in zip(placement.banks, bank_bytes, strict=True):
        if bank.node is not None:
            need[bank.node] = need.get(bank.node, 0) + nbytes
            ranks.setdefault(bank.node, []).extend(bank.ranks)
    for node in sorted(need):
        room = (node_bytes or node_memory_bytes)(node)
        if room is not None and need[node] > room:
            raise ValueError(
                f"--moe-host-pool {placement.mode} binds {need[node] / 2**30:.1f} GiB of expert banks to NUMA node {node}, "
                f"the node of ranks {sorted(ranks[node])}'s GPUs, but the node has {room / 2**30:.1f} GiB of RAM; each node "
                "holds the expert slices of its own GPUs, so serve from GPUs on several NUMA nodes or from more GPUs"
            )


def load_placed_expert_banks(placement, rank: int, method, read_pieces: Callable | None, *, num_experts: int, num_layers: int,
                             device: torch.device, timeout: float = 3 * 3600):
    """This rank's host banks under ``placement``; a collective over the default process group.

    Every bank is a ``memfd`` arena bound to its NUMA node, created by its owner and mapped by all
    ranks. Each rank reads one disjoint range of MoE layers, ``read_pieces(layers)`` (expert pieces
    of just those layers; None fabricates dummy rows), and packs every bank's slice of them, so the
    checkpoint is read once in total for any placement and the reads spread over all ranks. Each
    rank then pins the bank it serves from: its own (``rank``), or its node's (``numa``). The ranks
    wait for each other on a gloo group of their own with ``timeout`` seconds, since the load takes
    minutes, far past the engine's collective timeout.
    """
    from datetime import timedelta

    import torch.distributed as dist

    from freetoken.kernel.pinned import host_register, host_unregister
    from freetoken.moe.expert_banks import ExpertBanks, _dummy_fill
    from freetoken.moe.host_banks import PinFailed
    from freetoken.moe.legacy_format import legacy_format_for

    group = dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout))
    created: dict[int, tuple[SharedBankArena, dict]] = {}
    attached: dict[int, mmap.mmap] = {}
    targets: list[dict] = []
    owned_target: dict | None = None
    owned_buffer: mmap.mmap | None = None
    owned_addr = 0
    pinned = False
    succeeded = False
    try:
        slicing, kernel = method.expert_slicing(), method.kernel
        # the banks are packed for one kernel and the collectives below follow its layout; every rank raises on a mismatch
        kernels = _gather(group, kernel.name)
        if len(set(kernels)) != 1:
            raise ValueError(f"the ranks would pack the shared expert banks for different kernels: {kernels} (by rank)")
        E, L, world = num_experts, num_layers, placement.world_size
        configs = [slicing.config_at(bank.interval.width) for bank in placement.banks]
        layouts = [{role: spec for role, spec in kernel.layout(cfg).items() if not spec.resident} for cfg in configs]
        check_node_memory(placement, [arena_bytes(layout, E, L) for layout in layouts])  # every rank, before any bank exists

        failure = None
        try:
            for i, bank in enumerate(placement.banks):
                if bank.owner == rank:
                    arena = SharedBankArena(arena_bytes(layouts[i], E, L), bank.node, keep_alive=False)
                    offsets = {role: [arena.allocate((E, *spec.shape), spec.dtype).offset for _ in range(L)] for role, spec in layouts[i].items()}
                    created[i] = (arena, offsets)
        except BaseException as exc:
            failure = exc
        handles = {i: (arena.handle(), offsets) for i, (arena, offsets) in created.items()}
        published = {i: h for part in _gather(group, handles) for i, h in part.items()}
        _raise_any(group, failure)

        mappings = []
        try:
            for i, bank in enumerate(placement.banks):
                if i in created:
                    buffer, addr = created[i][0].buffer, created[i][0].addr
                else:
                    buffer, addr = attach_arena(published[i][0], keep_alive=False)
                    attached[i] = buffer
                mappings.append((buffer, addr, published[i][0]["size"]))
                offsets = published[i][1]
                targets.append({
                    role: [
                        torch.frombuffer(buffer, dtype=spec.dtype, count=E * math.prod(spec.shape), offset=o).view(E, *spec.shape)
                        for o in offsets[role]
                    ]
                    for role, spec in layouts[i].items()
                })
        except BaseException as exc:
            failure = exc
        _raise_any(group, failure)

        mine = list(range(rank * L // world, (rank + 1) * L // world))
        resident = {role: spec for role, spec in kernel.layout(configs[0]).items() if spec.resident}
        alphas = {role: torch.zeros(L * E, dtype=torch.float32) for role in resident}

        def _fill_targets() -> None:
            banks = out = per_layer = None
            try:
                if read_pieces is None:
                    for banks in targets:
                        for role, per_layer in banks.items():
                            for layer in mine:
                                _dummy_fill(role, per_layer[layer])
                    for a in alphas.values():
                        a.view(L, E)[mine] = 1.0
                else:
                    written = torch.zeros(L, E, dtype=torch.int32)
                    for layer, e0, e1, piece in read_pieces(mine):
                        if layer not in mine or not 0 <= e0 < e1 <= E or written[layer, e0:e1].any():
                            raise ValueError(f"expert piece out of this rank's layers or repeated: layer {layer}, experts {e0}:{e1}")
                        written[layer, e0:e1] = 1
                        for bank, cfg, banks in zip(placement.banks, configs, targets):
                            out = {role: per_layer[layer][e0:e1] for role, per_layer in banks.items()}
                            got = kernel.pack(slicing.slice_pieces(piece, bank.interval), cfg, out)
                        for role, values in got.items():
                            alphas[role][layer * E + e0 : layer * E + e1] = values.float()
                    missing = (written[mine] == 0).nonzero().tolist()
                    if missing:
                        raise ValueError(f"expert banks were not filled: {len(missing)} (layer, expert) rows missing (first {missing[:4]})")
            finally:
                # Clear tensor views into mmap targets before traceback frames can retain them on error.
                banks = out = per_layer = None

        # every rank packs at once on one host: each takes its share of the cores, or the intra-op pools oversubscribe them (5x slower)
        threads = torch.get_num_threads()
        torch.set_num_threads(max(1, threads // world))
        try:
            _fill_targets()
        except BaseException as exc:
            failure = exc
        finally:
            torch.set_num_threads(threads)
        _raise_any(group, failure)
        for a in alphas.values():  # each row came from one rank, zeros elsewhere: the sum is exact
            dist.all_reduce(a, group=group)

        bank = placement.bank_of(rank)
        owned_idx = placement.banks.index(bank)
        owned_target = targets[owned_idx]
        owned_buffer, owned_addr, size = mappings[owned_idx]
        # Drop peer tensor views and unmap peer banks now that every rank has finished filling; also close memfd fds
        # (all peers have already mapped them and the active mmap keeps the pages alive).
        targets.clear()
        for j in list(attached):
            if j != owned_idx:
                attached.pop(j).close()
        for j, (arena, _) in created.items():
            arena.close_fd()
            if j != owned_idx:
                arena.close()

        # pin after fill, ranks sharing a bank (numa) one at a time: concurrent cudaHostRegister of the same pages
        # fails now and then with "invalid argument". Each turn ends in _raise_any, so a refused pin fails every rank.
        for turn in range(max(len(b.ranks) for b in placement.banks)):
            failure = None
            if bank.ranks.index(rank) == turn:
                try:
                    host_register(owned_addr, size)
                    pinned = True
                except RuntimeError as exc:
                    failure = PinFailed(f"cudaHostRegister failed for {size / 2**30:.1f} GiB")
                    failure.__cause__ = exc
                except BaseException as exc:
                    failure = exc
            _raise_any(group, failure)
        _LIVE.append(owned_buffer)
        succeeded = True
        logger.info(
            f"expert banks: rank {rank} read MoE layers {mine[0] if mine else '-'}..{mine[-1] if mine else '-'} of {L} once into "
            f"{len(placement.banks)} bank(s); serving slice [{bank.interval.start}, {bank.interval.stop}) from NUMA node {bank.node}"
        )
        dtypes = {role: spec.dtype for role, spec in resident.items()}
        return ExpertBanks(
            legacy_format_for(method.kind, kernel.name), owned_target,
            gate_up_alpha=alphas["gate_up_alpha"].to(device, dtypes["gate_up_alpha"]) if "gate_up_alpha" in alphas else None,
            down_alpha=alphas["down_alpha"].to(device, dtypes["down_alpha"]) if "down_alpha" in alphas else None,
            kind=method.kind, kernel=kernel.name, layout=kernel.layout(configs[owned_idx]),
            stored=bank.interval if bank.interval.width != slicing.intermediate else None,
        )
    finally:
        if not succeeded:
            targets.clear()
            owned_target = None
            if pinned:
                try:
                    host_unregister(owned_addr)
                except Exception:
                    pass
            for buf in attached.values():
                buf.close()
            for arena, _ in created.values():
                arena.close()
        dist.destroy_process_group(group)


def load_placed_low_ram_expert_banks(
    placement,
    rank: int,
    method,
    read_pieces: Callable | None,
    *,
    plan,
    device: torch.device,
    timeout: float = 3 * 3600,
):
    """Wave-load routed experts once across all TP ranks directly into GPU VRAM + reduced NUMA DRAM banks.

    Supports both --moe-host-pool rank (one reduced bank per rank) and --moe-host-pool numa (one reduced
    wide bank per NUMA node shared by its GPUs). Temporary per-wave staging memfds are unmapped and closed
    before returning so peak host RAM stays tightly bounded by plan.dram_total.
    """
    from datetime import timedelta

    import torch.distributed as dist

    from freetoken.kernel.pinned import host_register
    from freetoken.moe.expert_banks import ExpertBanks, _dummy_fill
    from freetoken.moe.legacy_format import legacy_format_for
    from freetoken.moe.low_ram import LowRamLoadResult

    group = dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout))
    slicing, kernel = method.expert_slicing(), method.kernel
    kernels = _gather(group, kernel.name)
    if len(set(kernels)) != 1:
        raise ValueError(f"the ranks would pack the shared expert banks for different kernels: {kernels} (by rank)")
    plans = _gather(group, (plan.cache_size, plan.stage_slots, plan.ring_cap, plan.vram_resident, plan.dram_total))
    if len(set(plans)) != 1:
        raise ValueError(f"--moe-low-ram plans differ across TP ranks: {plans}")

    E, L, world = plan.num_experts, plan.num_layers, placement.world_size
    bank_configs = [slicing.config_at(bank.interval.width) for bank in placement.banks]
    bank_layouts = [{role: spec for role, spec in kernel.layout(cfg).items() if not spec.resident} for cfg in bank_configs]
    dram_arena_sizes = [low_ram_arena_bytes(lay, plan.dram_total) for lay in bank_layouts]
    check_node_memory(placement, dram_arena_sizes)

    gpu_configs = [slicing.config_at(iv.width) for iv in placement.gpu]
    gpu_layouts = [{role: spec for role, spec in kernel.layout(cfg).items() if not spec.resident} for cfg in gpu_configs]

    # 1. Allocate reduced permanent DRAM arenas (one per placement bank).
    created_dram, failure = {}, None
    try:
        for i, bank in enumerate(placement.banks):
            if bank.owner == rank:
                arena = SharedBankArena(dram_arena_sizes[i], bank.node)
                offsets = {
                    role: arena.allocate((plan.dram_total, *spec.shape), spec.dtype).offset
                    for role, spec in bank_layouts[i].items()
                }
                created_dram[i] = (arena, offsets)
    except BaseException as exc:
        failure = exc
    dram_handles = {i: (arena.handle(), offsets) for i, (arena, offsets) in created_dram.items()}
    pub_dram = {i: h for part in _gather(group, dram_handles) for i, h in part.items()}
    _raise_any(group, failure)

    dram_mappings, dram_targets = [], []
    for i in range(len(placement.banks)):
        if i in created_dram:
            buf, addr = created_dram[i][0].buffer, created_dram[i][0].addr
        else:
            buf, addr = attach_arena(pub_dram[i][0])
        dram_mappings.append((buf, addr, pub_dram[i][0]["size"]))
        offsets = pub_dram[i][1]
        dram_targets.append({
            role: torch.frombuffer(buf, dtype=spec.dtype, count=plan.dram_total * math.prod(spec.shape), offset=offsets[role]).view(
                plan.dram_total, *spec.shape
            )
            for role, spec in bank_layouts[i].items()
        })

    # 2. Allocate this rank's GPU VRAM caches at its exact GPU slice width.
    vram_caches = {
        role: torch.zeros((plan.cache_size, *spec.shape), dtype=spec.dtype, device=device)
        for role, spec in gpu_layouts[rank].items()
    }

    # 3. Allocate tiny temporary wave-staging memfds (one per GPU rank, world * v_max rows) and map across ranks.
    v_max = max(plan.vram_per_layer) if plan.vram_per_layer else 0
    my_temp_arena: _TempSharedArena | None = None
    attached_temp_bufs: list[mmap.mmap] = []
    stage_targets: list[dict[str, torch.Tensor]] = []
    if v_max > 0:
        failure = None
        try:
            stage_bytes = low_ram_arena_bytes(gpu_layouts[rank], world * v_max)
            my_temp_arena = _TempSharedArena(stage_bytes, placement.bank_of(rank).node)
            my_stage_offsets = {
                role: my_temp_arena.allocate_offset((world, v_max, *spec.shape), spec.dtype)
                for role, spec in gpu_layouts[rank].items()
            }
        except BaseException as exc:
            failure = exc
        pub_stage = _gather(group, None if my_temp_arena is None else (my_temp_arena.handle(), my_stage_offsets))
        _raise_any(group, failure)
        for r in range(world):
            h, offs = pub_stage[r]
            if r == rank:
                sbuf = my_temp_arena.buffer
            else:
                sbuf = _attach_temp_arena(h)
                attached_temp_bufs.append(sbuf)
            stage_targets.append({
                role: torch.frombuffer(
                    sbuf, dtype=spec.dtype, count=world * v_max * math.prod(spec.shape), offset=offs[role]
                ).view(world, v_max, *spec.shape)
                for role, spec in gpu_layouts[r].items()
            })

    # 4. Wave load: each wave processes up to world layers (one per rank), reading the checkpoint once.
    resident = {role: spec for role, spec in kernel.layout(bank_configs[0]).items() if spec.resident}
    alphas = {role: torch.zeros(L * E, dtype=torch.float32) for role in resident}
    threads = torch.get_num_threads()
    torch.set_num_threads(max(1, threads // world))

    def _run_waves() -> None:
        # Keep temporary tensor views scoped inside this helper so mmap.close() sees zero exported pointers.
        num_waves = (L + world - 1) // world
        for w in range(num_waves):
            my_layer = w * world + rank
            wave_failure = None
            try:
                if my_layer < L:
                    v_cnt = plan.vram_per_layer[my_layer]
                    d_base = plan.dram_layer_base[my_layer]
                    d_cnt = E - v_cnt
                    if read_pieces is None:
                        if d_cnt > 0:
                            for dt in dram_targets:
                                for role, t in dt.items():
                                    _dummy_fill(role, t[d_base : d_base + d_cnt])
                        if v_cnt > 0:
                            for st in stage_targets:
                                for role, t in st.items():
                                    _dummy_fill(role, t[rank, :v_cnt])
                        for a in alphas.values():
                            a.view(L, E)[my_layer] = 1.0
                    else:
                        written = torch.zeros(E, dtype=torch.int32)
                        for layer, e0, e1, piece in read_pieces([my_layer]):
                            if layer != my_layer or not 0 <= e0 < e1 <= E or written[e0:e1].any():
                                raise ValueError(
                                    f"expert piece out of wave layer or repeated: layer {layer} (want {my_layer}), experts {e0}:{e1}"
                                )
                            written[e0:e1] = 1
                            v_hi = min(e1, v_cnt)
                            if e0 < v_hi:
                                sub = piece if (e0 == 0 and v_hi == e1) else {k: v[: v_hi - e0] for k, v in piece.items()}
                                got = {}
                                for r in range(world):
                                    out = {role: t[rank, e0:v_hi] for role, t in stage_targets[r].items()}
                                    got = kernel.pack(slicing.slice_pieces(sub, placement.gpu[r]), gpu_configs[r], out)
                                for role, values in got.items():
                                    alphas[role][my_layer * E + e0 : my_layer * E + v_hi] = values.float()
                            d_lo = max(e0, v_cnt)
                            if d_lo < e1:
                                off = d_lo - e0
                                sub = piece if off == 0 else {k: v[off:] for k, v in piece.items()}
                                d0 = d_base + (d_lo - v_cnt)
                                d1 = d_base + (e1 - v_cnt)
                                got = {}
                                for bank, bcfg, dt in zip(placement.banks, bank_configs, dram_targets):
                                    out = {role: t[d0:d1] for role, t in dt.items()}
                                    got = kernel.pack(slicing.slice_pieces(sub, bank.interval), bcfg, out)
                                for role, values in got.items():
                                    alphas[role][my_layer * E + d_lo : my_layer * E + e1] = values.float()
                        missing = (written == 0).nonzero().flatten().tolist()
                        if missing:
                            raise ValueError(f"wave layer {my_layer} missing {len(missing)} experts (first {missing[:4]})")
            except BaseException as exc:
                wave_failure = exc
            _raise_any(group, wave_failure)

            # Copy this wave's VRAM-destined experts H2D into this rank's GPU slots.
            if v_max > 0:
                my_stage = stage_targets[rank]
                for k in range(world):
                    wl = w * world + k
                    if wl >= L:
                        break
                    vc = plan.vram_per_layer[wl]
                    if vc <= 0:
                        continue
                    vb = plan.vram_layer_base[wl]
                    for role, vt in vram_caches.items():
                        vt[vb : vb + vc].copy_(my_stage[role][k, :vc])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dist.barrier(group)

    try:
        _run_waves()
    finally:
        torch.set_num_threads(threads)
        stage_targets.clear()
        gc.collect()
        for b in attached_temp_bufs:
            b.close()
        if my_temp_arena is not None:
            my_temp_arena.close()

    for a in alphas.values():
        dist.all_reduce(a, group=group)

    # 5. Pin this rank's reduced DRAM arena (turn-taking when ranks share a NUMA bank).
    bank = placement.bank_of(rank)
    i = placement.banks.index(bank)
    buf, addr, size = dram_mappings[i]
    for turn in range(max(len(b.ranks) for b in placement.banks)):
        failure = None
        if bank.ranks.index(rank) == turn:
            try:
                host_register(addr, size)
            except BaseException as exc:
                failure = exc
        _raise_any(group, failure)

    logger.info(
        f"low-ram expert banks: rank {rank} wave-loaded {L} layers into {len(placement.banks)} reduced DRAM bank(s) "
        f"({size / 2**30:.2f} GiB on NUMA node {bank.node}, {plan.dram_ratio:.1%} of full) + {plan.vram_resident} VRAM slots"
    )
    dtypes = {role: spec.dtype for role, spec in resident.items()}
    dram_tensors = dram_targets[i]
    sources = {role: [dram_tensors[role]] * L for role in dram_tensors}
    banks = ExpertBanks(
        legacy_format_for(method.kind, kernel.name),
        sources,
        gate_up_alpha=alphas["gate_up_alpha"].to(device, dtypes["gate_up_alpha"]) if "gate_up_alpha" in alphas else None,
        down_alpha=alphas["down_alpha"].to(device, dtypes["down_alpha"]) if "down_alpha" in alphas else None,
        kind=method.kind,
        kernel=kernel.name,
        layout=kernel.layout(bank_configs[i]),
        stored=bank.interval if bank.interval.width != slicing.intermediate else None,
    )
    load_result = LowRamLoadResult(
        plan=plan,
        vram_caches=vram_caches,
        dram_banks=dram_tensors,
        dram_host_banks={},
    )
    return banks, load_result


__all__ = [
    "SharedBank", "SharedBankArena", "arena_bytes", "attach_arena", "bind_to_node", "check_node_memory",
    "load_placed_expert_banks", "load_placed_low_ram_expert_banks", "low_ram_arena_bytes",
]
