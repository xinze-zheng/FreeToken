"""Low-RAM exclusive DRAM+VRAM expert cache component (--moe-low-ram).

Instead of duplicating every routed expert in host DRAM, splits the total expert population
exclusively across GPU VRAM [stage_slots, cache_size) and a reduced unified pinned DRAM bank
[0, dram_total). Evictions from exclusive VRAM write back asynchronously over the hardware
DMA Copy Engine (DmaEvictor) into spare DRAM slots; decode hits and prefills never lose an
expert and peak load-time host RAM stays bounded by dram_total.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from freetoken.utils import init_logger

from .host_banks import HostBank, pin_banks

logger = init_logger(__name__)

_INF_USAGE = (1 << 63) - 1


def evict_mode_from_env(decode_target: str) -> str:
    """Resolve DtoH writeback scheduling: auto -> concurrent (overlaps HtoD, CPU GEMV, GPU GEMM, and Attention)."""
    raw = os.environ.get("FREETOKEN_LOW_RAM_EVICT_MODE", "auto").strip().lower()
    if raw not in ("auto", "concurrent", "post_cpu", "sync"):
        raise ValueError(f"FREETOKEN_LOW_RAM_EVICT_MODE={raw!r}: expected auto, concurrent, post_cpu, or sync")
    if raw == "auto":
        return "concurrent"
    return raw


def d2h_engine_from_env() -> str:
    """Resolve DtoH transfer engine: sm (default, deadlock-free async GPU stream) or dma (experimental)."""
    raw = os.environ.get("FREETOKEN_LOW_RAM_D2H_ENGINE", "sm").strip().lower()
    if raw not in ("dma", "sm"):
        raise ValueError(f"FREETOKEN_LOW_RAM_D2H_ENGINE={raw!r}: expected dma or sm")
    return raw


def evict_bpb_from_env() -> int:
    raw = os.environ.get("FREETOKEN_LOW_RAM_EVICT_BPB", "").strip()
    if not raw:
        return 1
    val = int(raw)
    if val < 1:
        raise ValueError(f"FREETOKEN_LOW_RAM_EVICT_BPB={val} must be >= 1")
    return val


def spare_slots_override_from_env() -> int | None:
    raw = os.environ.get("FREETOKEN_LOW_RAM_SPARE_SLOTS", "").strip()
    if not raw:
        return None
    val = int(raw)
    if val < 1:
        raise ValueError(f"FREETOKEN_LOW_RAM_SPARE_SLOTS={val} must be >= 1")
    return val


@dataclass(frozen=True)
class LowRamPlan:
    """Pure geometry and initial VRAM/DRAM placement for --moe-low-ram (unit-testable without GPU)."""

    num_layers: int
    num_experts: int
    cache_size: int
    prefill_overlap: bool
    stage_slots: int
    exclusive_slots: int
    ring_cap: int
    vram_resident: int
    dram_resident: int
    dram_total: int
    # Per-layer initial VRAM count: experts [0, vram_per_layer[l]) start in VRAM, rest in DRAM.
    vram_per_layer: tuple[int, ...]
    # Starting VRAM slot for layer l's initial VRAM experts (contiguous in [stage_slots, stage_slots + vram_resident)).
    vram_layer_base: tuple[int, ...]
    # Starting DRAM slot for layer l's initial DRAM experts (contiguous in [0, dram_resident)).
    dram_layer_base: tuple[int, ...]

    @property
    def total_experts(self) -> int:
        return self.num_layers * self.num_experts

    @property
    def dram_ratio(self) -> float:
        return self.dram_total / max(1, self.total_experts)

    def describe(self) -> str:
        return (
            f"low-ram plan: total={self.total_experts} experts ({self.num_layers}x{self.num_experts}), "
            f"VRAM={self.cache_size} slots (stage={self.stage_slots}, exclusive={self.vram_resident}, "
            f"spare={self.ring_cap}, prefill_overlap={self.prefill_overlap}), "
            f"DRAM={self.dram_total} slots ({self.dram_resident} resident + {self.ring_cap} spare, "
            f"{self.dram_ratio:.1%} of full banks)"
        )


def plan_low_ram(
    *,
    num_layers: int,
    num_experts: int,
    cache_size: int,
    prefill_overlap: bool,
    top_k: int,
    max_decode_tokens: int = 4,
    decode_target: str = "gpu",
    spare_override: int | None = None,
) -> LowRamPlan:
    """Compute the exclusive VRAM/DRAM partition and balanced initial per-layer placement."""
    total = num_layers * num_experts
    if cache_size <= num_experts:
        raise ValueError(
            f"--moe-low-ram requires moe_cache_size ({cache_size}) > num_experts ({num_experts}) "
            "so exclusive VRAM slots exist beyond prefill staging"
        )
    # Tight VRAM: drop prefill overlap (2*E -> E) if keeping 2*E leaves fewer than E exclusive slots.
    overlap = prefill_overlap
    if overlap and cache_size < 3 * num_experts:
        overlap = False
    stage_slots = 2 * num_experts if overlap else num_experts
    exclusive_slots = cache_size - stage_slots
    if exclusive_slots < 2:
        raise ValueError(
            f"--moe-low-ram: moe_cache_size={cache_size} with stage_slots={stage_slots} leaves only "
            f"{exclusive_slots} exclusive slot(s); increase --moe-cache-size or disable --moe-prefill-overlap"
        )

    if spare_override is not None:
        ring_cap = min(spare_override, exclusive_slots - 1)
    else:
        # Keep spare ring compact so effective VRAM hit capacity stays close to cache_size.
        want = max(top_k, 4) if decode_target == "hybrid" else max(min(max_decode_tokens * top_k, 16), top_k, 8)
        want = min(want, num_experts, 16)
        ring_cap = max(1, min(want, exclusive_slots // 4 if exclusive_slots >= 8 else exclusive_slots - 1))

    # Never allocate more exclusive VRAM resident slots than total experts.
    vram_resident = min(exclusive_slots - ring_cap, total)
    dram_resident = total - vram_resident
    dram_total = dram_resident + ring_cap

    # Distribute initial VRAM-resident experts evenly across layers so hit rate and multi-GPU waves balance.
    base_cnt = vram_resident // num_layers
    rem = vram_resident % num_layers
    vram_per_layer = tuple(min(num_experts, base_cnt + (1 if l < rem else 0)) for l in range(num_layers))
    assert sum(vram_per_layer) == vram_resident, (sum(vram_per_layer), vram_resident)

    vram_bases: list[int] = []
    dram_bases: list[int] = []
    v_cur = stage_slots
    d_cur = 0
    for cnt in vram_per_layer:
        vram_bases.append(v_cur)
        dram_bases.append(d_cur)
        v_cur += cnt
        d_cur += num_experts - cnt
    assert v_cur == stage_slots + vram_resident
    assert d_cur == dram_resident

    return LowRamPlan(
        num_layers=num_layers,
        num_experts=num_experts,
        cache_size=cache_size,
        prefill_overlap=overlap,
        stage_slots=stage_slots,
        exclusive_slots=exclusive_slots,
        ring_cap=ring_cap,
        vram_resident=vram_resident,
        dram_resident=dram_resident,
        dram_total=dram_total,
        vram_per_layer=vram_per_layer,
        vram_layer_base=tuple(vram_bases),
        dram_layer_base=tuple(dram_bases),
    )


@dataclass
class LowRamLoadResult:
    """Pre-populated GPU caches and unified pinned DRAM banks produced by the streaming loader."""

    plan: LowRamPlan
    vram_caches: dict[str, torch.Tensor]
    dram_banks: dict[str, torch.Tensor]
    dram_host_banks: dict[str, Any]


def build_low_ram_expert_banks(
    method,
    plan: LowRamPlan,
    pieces,
    *,
    device: torch.device,
    dummy: bool = False,
):
    """Stream expert pieces directly into GPU VRAM [stage_slots, +vram_resident) and reduced DRAM [0, dram_total).

    Peak host RAM stays at dram_total * expert_bytes (never allocates full L*E DRAM banks).
    Returns (ExpertBanks, LowRamLoadResult).
    """
    from freetoken.moe.expert_banks import ExpertBanks, _dummy_fill
    from freetoken.moe.legacy_format import legacy_format_for

    kernel = method.kernel
    pack, layout = method.pack, method.layout()
    L, E = plan.num_layers, plan.num_experts
    specs = {role: (spec.shape, spec.dtype) for role, spec in layout.items() if not spec.resident}

    vram_caches = {
        role: torch.zeros((plan.cache_size, *shape), dtype=dtype, device=device)
        for role, (shape, dtype) in specs.items()
    }
    hb = {
        role: HostBank((plan.dram_total, *shape), dtype)
        for role, (shape, dtype) in specs.items()
    }
    dram_tensors = {role: b.tensor for role, b in hb.items()}
    alphas = {
        role: torch.empty(L * E, dtype=spec.dtype, device=device)
        for role, spec in layout.items()
        if spec.resident
    }

    if dummy:
        for role, t in dram_tensors.items():
            _dummy_fill(role, t)
        for role, t in vram_caches.items():
            _dummy_fill(role, t[plan.stage_slots : plan.stage_slots + plan.vram_resident])
        for a in alphas.values():
            a.fill_(1.0)
        if torch.cuda.is_available():
            pin_banks(hb)
    else:
        written = torch.zeros(L, E, dtype=torch.int32)
        for layer_id, e0, e1, piece in pieces:
            if not (0 <= layer_id < L and 0 <= e0 < e1 <= E):
                raise ValueError(f"expert piece out of range: layer {layer_id}, experts {e0}:{e1} of {L} x {E}")
            if written[layer_id, e0:e1].any():
                raise ValueError(f"expert rows written more than once: layer {layer_id}, experts {e0}:{e1}")
            written[layer_id, e0:e1] = 1

            v_cnt = plan.vram_per_layer[layer_id]
            v_base = plan.vram_layer_base[layer_id]
            d_base = plan.dram_layer_base[layer_id]

            # Sub-span 1: experts < v_cnt stream straight into contiguous GPU VRAM slots.
            v_hi = min(e1, v_cnt)
            if e0 < v_hi:
                sub = piece if (e0 == 0 and v_hi == e1) else {k: v[: v_hi - e0] for k, v in piece.items()}
                out = {role: vram_caches[role][v_base + e0 : v_base + v_hi] for role in specs}
                got = pack(sub, out)
                for role, values in got.items():
                    alphas[role][layer_id * E + e0 : layer_id * E + v_hi] = values.to(alphas[role].dtype)

            # Sub-span 2: experts >= v_cnt pack directly into contiguous unified DRAM rows.
            d_lo = max(e0, v_cnt)
            if d_lo < e1:
                off = d_lo - e0
                sub = piece if off == 0 else {k: v[off:] for k, v in piece.items()}
                d0 = d_base + (d_lo - v_cnt)
                d1 = d_base + (e1 - v_cnt)
                out = {role: dram_tensors[role][d0:d1] for role in specs}
                got = pack(sub, out)
                for role, values in got.items():
                    alphas[role][layer_id * E + d_lo : layer_id * E + e1] = values.to(alphas[role].dtype)

        missing = (written == 0).nonzero().tolist()
        if missing:
            raise ValueError(f"expert banks were not filled: {len(missing)} (layer, expert) rows missing (first {missing[:4]})")
        if torch.cuda.is_available():
            pin_banks(hb)

    sources = {role: [dram_tensors[role]] * L for role in specs}
    banks = ExpertBanks(
        legacy_format_for(method.kind, kernel.name),
        sources,
        gate_up_alpha=alphas.get("gate_up_alpha"),
        down_alpha=alphas.get("down_alpha"),
        kind=method.kind,
        kernel=kernel.name,
        layout=layout,
    )
    result = LowRamLoadResult(plan=plan, vram_caches=vram_caches, dram_banks=dram_tensors, dram_host_banks=hb)
    return banks, result


def _low_ram_fits_parallel(model_path: str, dram_ratio: float, readers: int = 1) -> bool:
    """Best-effort check whether free RAM fits the reduced DRAM banks plus one shard per reader."""
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if avail is None:
        return True
    try:
        from freetoken.models.loader import iter_weight_files

        sizes = [os.path.getsize(p) for p in iter_weight_files(model_path)]
    except Exception:  # noqa: BLE001
        return True
    if not sizes:
        return True
    return avail > int(sum(sizes) * dram_ratio) + readers * max(sizes)


def load_low_ram_expert_banks(
    model_path: str,
    model_config,
    *,
    method,
    plan: LowRamPlan,
    device: torch.device,
    dummy: bool = False,
    parallel: bool | None = None,
    workers: int = 8,
    chunk: int = 8 << 20,
):
    """Load a raw checkpoint directly into exclusive GPU VRAM and reduced unified DRAM banks."""
    from freetoken.checkpoint.ftw import is_ftw_checkpoint
    from freetoken.moe.expert_banks import _PARALLEL_READER_SUPPORTED
    from freetoken.moe.expert_pieces import iter_expert_pieces

    if model_path and is_ftw_checkpoint(model_path) and not dummy:
        raise ValueError(
            "--moe-low-ram does not support FTW checkpoints yet; serve the raw safetensors checkpoint instead"
        )
    if dummy:
        return build_low_ram_expert_banks(method, plan, None, device=device, dummy=True)

    if parallel and not _PARALLEL_READER_SUPPORTED:
        logger.warning_rank0("low-ram expert banks: O_DIRECT/preadv unsupported -> serial build")
        parallel = False
    if parallel is None:
        from freetoken.models.weight import experts_scattered

        parallel = _PARALLEL_READER_SUPPORTED and experts_scattered(model_path)
        if parallel and not _low_ram_fits_parallel(model_path, plan.dram_ratio):
            logger.warning_rank0(
                "low-ram expert banks: low free RAM -> serial build (override with --expert-load parallel)"
            )
            parallel = False
    logger.info_rank0(f"low-ram expert banks: {'parallel' if parallel else 'serial'} streaming load")
    try:
        pieces = iter_expert_pieces(model_path, model_config, method.kind, parallel=parallel, workers=workers, chunk=chunk)
        return build_low_ram_expert_banks(method, plan, pieces, device=device, dummy=False)
    except NotImplementedError as exc:
        if not parallel:
            raise
        logger.warning_rank0(f"low-ram parallel reader unavailable ({exc}); falling back to serial build")
        pieces = iter_expert_pieces(model_path, model_config, method.kind, parallel=False, workers=workers, chunk=chunk)
        return build_low_ram_expert_banks(method, plan, pieces, device=device, dummy=False)


class LowRamDramState:
    """Runtime state for an exclusive DRAM+VRAM OffloadMoeCache."""

    def __init__(
        self,
        cache,
        plan: LowRamPlan,
        dram_banks: dict[str, torch.Tensor],
        *,
        decode_target: str,
        source_runs: dict | None = None,
        evict_mode: str | None = None,
        d2h_engine: str | None = None,
    ) -> None:
        from freetoken.kernel.pinned import device_ptr
        from freetoken.moe.legacy_format import canonical_role

        self.plan = plan
        self.stage_slots = plan.stage_slots
        self.ring_cap = plan.ring_cap
        self.dram_total = plan.dram_total
        self.device = cache.device
        self.evict_mode = evict_mode or evict_mode_from_env(decode_target)
        self.d2h_engine = d2h_engine or d2h_engine_from_env()
        self.evict_bpb = evict_bpb_from_env()
        self.source_runs = source_runs

        # Keep strong references to unified host tensors ordered by cache.bank_schema.
        by_role = {canonical_role(k): v for k, v in dram_banks.items()}
        self.dram_tensors: list[torch.Tensor] = [by_role[canonical_role(name)] for name in cache.bank_schema]
        self.vram_tensors: list[torch.Tensor] = [cache.bank_caches[name] for name in cache.bank_schema]
        self.vram_row_bytes: list[int] = [t[0].numel() * t[0].element_size() for t in self.vram_tensors]
        self.dram_row_bytes: list[int] = [t[0].numel() * t[0].element_size() for t in self.dram_tensors]

        L, E = plan.num_layers, plan.num_experts
        C = plan.cache_size

        slot_for_id = torch.full((L, E), -1, dtype=torch.int32)
        dram_slot_for_id = torch.full((L, E), -1, dtype=torch.int32)
        id_of_slot = torch.full((C,), -1, dtype=torch.int32)
        usage = torch.zeros((C,), dtype=torch.int64)

        for l in range(L):
            v_cnt = plan.vram_per_layer[l]
            v_base = plan.vram_layer_base[l]
            d_base = plan.dram_layer_base[l]
            if v_cnt > 0:
                v_slots = torch.arange(v_base, v_base + v_cnt, dtype=torch.int32)
                eids = torch.arange(l * E, l * E + v_cnt, dtype=torch.int32)
                slot_for_id[l, :v_cnt] = v_slots
                id_of_slot[v_base : v_base + v_cnt] = eids
                usage[v_base : v_base + v_cnt] = 1
            d_cnt = E - v_cnt
            if d_cnt > 0:
                dram_slot_for_id[l, v_cnt:] = torch.arange(d_base, d_base + d_cnt, dtype=torch.int32)

        free_vram_start = plan.stage_slots + plan.vram_resident
        vram_free_init = torch.arange(free_vram_start, free_vram_start + plan.ring_cap, dtype=torch.int32)
        usage[free_vram_start : free_vram_start + plan.ring_cap] = _INF_USAGE
        dram_free_init = torch.arange(plan.dram_resident, plan.dram_total, dtype=torch.int32)

        cache.slot_for_id.copy_(slot_for_id.to(self.device))
        cache.id_of_slot.copy_(id_of_slot.to(self.device))
        cache.usage.copy_(usage.to(self.device))
        cache.step.fill_(1)

        self.dram_slot_for_id = dram_slot_for_id.to(self.device)
        self.vram_free_ring = vram_free_init.to(self.device)
        self.vram_ring_head = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.dram_free_ring = dram_free_init.to(self.device)
        self.dram_ring_head = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.dtoh_vram_slots = torch.empty((plan.ring_cap,), dtype=torch.int32, device=self.device)
        self.dtoh_dram_slots = torch.empty((plan.ring_cap,), dtype=torch.int32, device=self.device)
        self.num_dtoh = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.stat_evictions = torch.zeros((L,), dtype=torch.int64, device=self.device)

        self.prefill_vram_dst = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_vram_src = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_vram_num = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.prefill_dram_dst = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_dram_src = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_dram_num = torch.zeros((1,), dtype=torch.int64, device=self.device)

        self.dram_dev_ptrs = torch.tensor(
            [device_ptr(t) for t in self.dram_tensors], dtype=torch.int64, device=self.device
        )
        self.vram_dev_ptrs = torch.tensor(
            [t.data_ptr() for t in self.vram_tensors], dtype=torch.int64, device=self.device
        )
        self.feat_bytes = torch.tensor(self.vram_row_bytes, dtype=torch.int64, device=self.device)
        self.stage_dev_ptrs = [
            torch.tensor(
                [t.data_ptr() + b * stage_b for t, stage_b in zip(self.vram_tensors, cache._stage_bytes)],
                dtype=torch.int64,
                device=self.device,
            )
            for b in range(2)
        ]
        self._aligned_16 = (
            all(r % 16 == 0 for r in self.vram_row_bytes)
            and all(t.data_ptr() % 16 == 0 for t in self.vram_tensors)
            and all(device_ptr(t) % 16 == 0 for t in self.dram_tensors)
        )

        self._dma_evictor = None
        self._evict_stream: torch.cuda.Stream | None = None
        self._evict_start_event: torch.cuda.Event | None = None
        self._evict_done_event: torch.cuda.Event | None = None
        self._sm_evict_pending = False
        self._dtoh_deferred = False

        if self.device.type == "cuda":
            self._init_evictor()

    def _init_evictor(self) -> None:
        if self.d2h_engine == "dma":
            try:
                from freetoken.kernel import _cpu_moe

                if hasattr(_cpu_moe, "DmaEvictor") and _cpu_moe.memops_probe(
                    torch.cuda.current_stream(self.device).cuda_stream
                ):
                    if self.source_runs is None:
                        run_offset = [0] * len(self.vram_tensors)
                        run_length = list(self.vram_row_bytes)
                        run_stride = list(self.dram_row_bytes)
                        run_count = [1] * len(self.vram_tensors)
                        run_zero = [0] * len(self.vram_tensors)
                    else:
                        runs = list(self.source_runs.values())
                        run_offset = [r.offset for r in runs]
                        run_length = [r.length for r in runs]
                        run_stride = [r.stride for r in runs]
                        run_count = [r.count for r in runs]
                        run_zero = [int(r.zero) for r in runs]
                    self._dma_evictor = _cpu_moe.DmaEvictor(
                        device_id=self.device.index,
                        vram_ptrs=[t.data_ptr() for t in self.vram_tensors],
                        dram_ptrs=[t.data_ptr() for t in self.dram_tensors],
                        vram_row_bytes=self.vram_row_bytes,
                        dram_row_bytes=self.dram_row_bytes,
                        run_offset=run_offset,
                        run_length=run_length,
                        run_stride=run_stride,
                        run_count=run_count,
                        run_zero=run_zero,
                        max_rows=self.ring_cap,
                        pin_cpu=-1,
                    )
                    logger.info_rank0(
                        f"low-ram DtoH evictor: hardware DMA Copy Engine (mode={self.evict_mode}, ring={self.ring_cap})"
                    )
                    return
            except Exception as exc:  # noqa: BLE001
                logger.warning_rank0(f"low-ram DMA evictor unavailable ({exc}); falling back to SM DtoH stream")

        self.d2h_engine = "sm"
        self._evict_stream = torch.cuda.Stream(device=self.device)
        self._evict_start_event = torch.cuda.Event()
        self._evict_done_event = torch.cuda.Event()
        logger.info_rank0(
            f"low-ram DtoH evictor: SM stream copy (mode={self.evict_mode}, bpb={self.evict_bpb}, ring={self.ring_cap})"
        )

    def wait_evict(self, stream: torch.cuda.Stream | None = None) -> None:
        """Fence prior layer's DtoH writeback onto stream (0 host sync, CUDA-graph safe)."""
        st = stream or torch.cuda.current_stream(self.device)
        if self._dma_evictor is not None:
            self._dma_evictor.wait(st.cuda_stream)
            return
        if self._sm_evict_pending and self._evict_done_event is not None:
            st.wait_event(self._evict_done_event)
            self._sm_evict_pending = False

    def launch_evict(self, cache, stream: torch.cuda.Stream | None = None) -> None:
        """Dispatch staged DtoH writebacks (DMA Copy Engine or SM stream)."""
        st = stream or torch.cuda.current_stream(self.device)
        self._dtoh_deferred = False
        if self._dma_evictor is not None:
            self._dma_evictor.publish(
                st.cuda_stream,
                self.num_dtoh.data_ptr(),
                self.dtoh_vram_slots.data_ptr(),
                self.dtoh_dram_slots.data_ptr(),
            )
            if self.evict_mode == "sync":
                self._dma_evictor.wait(st.cuda_stream)
            return

        if self.evict_mode == "sync":
            self._run_sm_dtoh(cache)
            return

        self._evict_start_event.record(st)
        with torch.cuda.stream(self._evict_stream):
            self._evict_stream.wait_event(self._evict_start_event)
            self._run_sm_dtoh(cache)
            self._evict_done_event.record(self._evict_stream)
        self._sm_evict_pending = True

    def _run_sm_dtoh(self, cache) -> None:
        if self.source_runs is not None:
            from freetoken.kernel.triton.shard_copy import shard_copy_scatter

            shard_copy_scatter(
                self.dram_dev_ptrs,
                self.vram_dev_ptrs,
                cache._shard_runs,
                self.dtoh_dram_slots,
                self.dtoh_vram_slots,
                self.num_dtoh,
                word=cache._shard_word,
                programs=max(2, self.evict_bpb),
            )
            return
        if self._aligned_16:
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            fast_index_copy_multi_jit(
                self.dram_dev_ptrs,
                self.vram_dev_ptrs,
                self.feat_bytes,
                self.dtoh_dram_slots,
                self.dtoh_vram_slots,
                self.num_dtoh,
                blocks_per_bank=self.evict_bpb,
            )
            return
        from freetoken.kernel import fast_index_copy_jit

        for dram_t, vram_t in zip(self.dram_tensors, self.vram_tensors):
            if vram_t.numel() == 0:
                continue
            fast_index_copy_jit(dram_t, self.dtoh_dram_slots, vram_t, self.dtoh_vram_slots, self.num_dtoh)

    def flush_evict(self, cache=None, stream: torch.cuda.Stream | None = None) -> None:
        """Launch any deferred DtoH and join in-flight eviction onto stream."""
        if self._dtoh_deferred and cache is not None:
            self.launch_evict(cache, stream=stream)
        self.wait_evict(stream=stream)

    def raise_if_error(self) -> None:
        if self._dma_evictor is not None:
            self._dma_evictor.raise_if_error()

    def verify_invariants(self, cache) -> None:
        """Host-side exact invariant check for tests and debugging."""
        if self.device.type == "cuda":
            self.flush_evict(cache)
            torch.cuda.synchronize(self.device)
        self.raise_if_error()
        L, E, C = self.plan.num_layers, self.plan.num_experts, self.plan.cache_size
        S, K = self.stage_slots, self.ring_cap
        slot = cache.slot_for_id.cpu().view(-1).tolist()
        dram = self.dram_slot_for_id.cpu().view(-1).tolist()
        id_of = cache.id_of_slot.cpu().tolist()
        usage = cache.usage.cpu().tolist()
        vring = self.vram_free_ring.cpu().tolist()
        dring = self.dram_free_ring.cpu().tolist()

        seen_vram: set[int] = set()
        seen_dram: set[int] = set()
        ex_count = 0
        for eid in range(L * E):
            g, d = slot[eid], dram[eid]
            if g >= S:
                assert d == -1, f"eid={eid} in exclusive VRAM slot {g} must have dram=-1, got {d}"
                assert S <= g < C, f"eid={eid} slot {g} out of range [{S}, {C})"
                assert g not in seen_vram, f"duplicate VRAM slot {g}"
                assert id_of[g] == eid, f"id_of_slot[{g}]={id_of[g]} != {eid}"
                assert usage[g] < _INF_USAGE, f"occupied slot {g} has INF usage"
                seen_vram.add(g)
                ex_count += 1
            else:
                assert 0 <= d < self.dram_total, f"eid={eid} not in exclusive VRAM (g={g}) must have valid dram slot, got {d}"
                assert d not in seen_dram, f"duplicate DRAM slot {d}"
                seen_dram.add(d)
                if g >= 0:
                    assert 0 <= g < S, f"volatile slot {g} out of [0, {S})"
                    assert g not in seen_vram, f"duplicate volatile VRAM slot {g}"
                    assert id_of[g] == eid, f"id_of_slot[{g}]={id_of[g]} != {eid}"
                    seen_vram.add(g)

        assert ex_count == self.plan.vram_resident, (ex_count, self.plan.vram_resident)
        assert len(seen_dram) == self.plan.dram_resident, (len(seen_dram), self.plan.dram_resident)
        assert len(vring) == K and len(set(vring)) == K, f"vram_free_ring has duplicates: {vring}"
        assert len(dring) == K and len(set(dring)) == K, f"dram_free_ring has duplicates: {dring}"
        for v in vring:
            assert S <= v < C, f"free vram slot {v} outside [{S}, {C})"
            assert v not in seen_vram, f"free vram slot {v} aliases live expert"
            assert id_of[v] == -1 and usage[v] == _INF_USAGE, (v, id_of[v], usage[v])
        for d in dring:
            assert 0 <= d < self.dram_total, f"free dram slot {d} outside [0, {self.dram_total})"
            assert d not in seen_dram, f"free dram slot {d} aliases live expert"


__all__ = [
    "LowRamDramState",
    "LowRamLoadResult",
    "LowRamPlan",
    "build_low_ram_expert_banks",
    "load_low_ram_expert_banks",
    "d2h_engine_from_env",
    "evict_bpb_from_env",
    "evict_mode_from_env",
    "plan_low_ram",
    "spare_slots_override_from_env",
]
