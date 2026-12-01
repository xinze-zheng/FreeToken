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
class LowRamPoolPlan:
    """Per-pool exclusive VRAM/DRAM geometry and initial layer placement."""

    pool_id: int
    layers: tuple[int, ...]
    num_experts: int
    cache_size: int
    stage_slots: int
    exclusive_slots: int
    ring_cap: int
    vram_resident: int
    dram_resident: int
    dram_total: int
    vram_per_layer: tuple[tuple[int, int], ...]
    vram_layer_base: tuple[tuple[int, int], ...]
    dram_layer_base: tuple[tuple[int, int], ...]

    @property
    def total_experts(self) -> int:
        return len(self.layers) * self.num_experts

    @property
    def dram_ratio(self) -> float:
        return self.dram_total / max(1, self.total_experts)

    @property
    def is_inclusive(self) -> bool:
        return self.ring_cap == 0 or self.vram_resident == 0

    def vram_count(self, layer_id: int) -> int:
        return dict(self.vram_per_layer)[layer_id]

    def vram_base(self, layer_id: int) -> int:
        return dict(self.vram_layer_base)[layer_id]

    def dram_base(self, layer_id: int) -> int:
        return dict(self.dram_layer_base)[layer_id]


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
    pools: tuple[LowRamPoolPlan, ...] = ()
    pool_of_layer: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.pools:
            layers = tuple(range(self.num_layers))
            p0 = LowRamPoolPlan(
                pool_id=0,
                layers=layers,
                num_experts=self.num_experts,
                cache_size=self.cache_size,
                stage_slots=self.stage_slots,
                exclusive_slots=self.exclusive_slots,
                ring_cap=self.ring_cap,
                vram_resident=self.vram_resident,
                dram_resident=self.dram_resident,
                dram_total=self.dram_total,
                vram_per_layer=tuple((l, self.vram_per_layer[l]) for l in layers),
                vram_layer_base=tuple((l, self.vram_layer_base[l]) for l in layers),
                dram_layer_base=tuple((l, self.dram_layer_base[l]) for l in layers),
            )
            object.__setattr__(self, "pools", (p0,))
            object.__setattr__(self, "pool_of_layer", (0,) * self.num_layers)

    @property
    def total_experts(self) -> int:
        return self.num_layers * self.num_experts

    @property
    def dram_ratio(self) -> float:
        return self.dram_total / max(1, self.total_experts)

    def describe(self) -> str:
        head = (
            f"low-ram plan: total={self.total_experts} experts ({self.num_layers}x{self.num_experts}), "
            f"VRAM={self.cache_size} slots (stage={self.stage_slots}, exclusive={self.vram_resident}, "
            f"spare={self.ring_cap}, prefill_overlap={self.prefill_overlap}), "
            f"DRAM={self.dram_total} slots ({self.dram_resident} resident + {self.dram_total - self.dram_resident} spare, "
            f"{self.dram_ratio:.1%} of full banks)"
        )
        if len(self.pools) <= 1:
            return head
        parts = [
            f"p{p.pool_id}({len(p.layers)}L: C={p.cache_size} S={p.stage_slots} ex={p.vram_resident} K={p.ring_cap} D={p.dram_total})"
            for p in self.pools
        ]
        return f"{head} | pools={len(self.pools)} [{', '.join(parts)}]"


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


def plan_low_ram_pools(
    *,
    num_layers: int,
    num_experts: int,
    pool_groups: list[list[int]],
    pool_sizes: list[int],
    bank_row_bytes: list[list[int]],
    bank_pad_bytes: list[list[int]],
    prefill_overlap: bool,
    top_k: int,
    max_decode_tokens: int = 4,
    decode_target: str = "gpu",
    spare_override: int | None = None,
) -> LowRamPlan:
    """Compute per-pool exclusive VRAM/DRAM partitions over OffloadMoeCache's multi-pool byte slabs.

    bank_row_bytes[p][k] and bank_pad_bytes[p][k] are pool p's row bytes and GPU tail pad
    in bank k (matching OffloadMoeCache._slice_pools).
    """
    P = len(pool_groups)
    assert P == len(pool_sizes) == len(bank_row_bytes) == len(bank_pad_bytes)
    assert P >= 1
    E = num_experts
    num_banks = len(bank_row_bytes[0])

    stage_bytes = [
        E * max(bank_row_bytes[p][k] for p in range(P)) + max(bank_pad_bytes[p][k] for p in range(P))
        for k in range(num_banks)
    ]
    offsets: list[list[int]] = []
    for k in range(num_banks):
        offs = [0]
        for p in range(P - 1):
            offs.append(offs[-1] + pool_sizes[p] * bank_row_bytes[p][k] + bank_pad_bytes[p][k])
        offsets.append(offs)

    def _stable_from(n_stage: int) -> list[int]:
        out = []
        for p, s in enumerate(pool_sizes):
            sp = max(
                (
                    min(max(-(-(n_stage * stage_bytes[k] - offsets[k][p]) // bank_row_bytes[p][k]), 0), s)
                    for k in range(num_banks)
                    if bank_row_bytes[p][k] > 0
                ),
                default=0,
            )
            out.append(sp)
        return out

    slot_bytes_pool = [sum(bank_row_bytes[p]) for p in range(P)]
    stage_total_bytes = sum(stage_bytes)
    slab_bytes = [
        sum(pool_sizes[p] * bank_row_bytes[p][k] + bank_pad_bytes[p][k] for p in range(P))
        + max(bank_pad_bytes[p][k] for p in range(P))
        for k in range(num_banks)
    ]
    if any(slab_bytes[k] < stage_bytes[k] for k in range(num_banks)):
        raise ValueError(
            f"--moe-low-ram: moe_cache_size={sum(pool_sizes)} with pool_sizes={pool_sizes} cannot stage one layer of experts"
        )
    overlap = prefill_overlap
    if overlap:
        if any(slab_bytes[k] < 2 * stage_bytes[k] for k in range(num_banks)):
            overlap = False
        else:
            s2 = _stable_from(2)
            ex_bytes_2 = sum((pool_sizes[p] - s2[p]) * slot_bytes_pool[p] for p in range(P))
            if ex_bytes_2 < stage_total_bytes:
                overlap = False
    n_stage = 2 if overlap else 1
    stable = _stable_from(n_stage)

    M = min(E, max(1, max_decode_tokens) * top_k)
    pool_plans: list[LowRamPoolPlan] = []
    owner = [-1] * num_layers
    vram_per_layer = [0] * num_layers
    vram_layer_base = [0] * num_layers
    dram_layer_base = [0] * num_layers

    for p in range(P):
        layers = tuple(pool_groups[p])
        for l in layers:
            owner[l] = p
        C_p = pool_sizes[p]
        S_p = stable[p]
        total_p = len(layers) * E
        ex_p = C_p - S_p

        if decode_target == "hybrid":
            if ex_p < 2:
                ring_cap_p = 0
                S_p = C_p
                ex_p = 0
            elif spare_override is not None:
                ring_cap_p = min(spare_override, ex_p - 1)
            else:
                want = min(max(top_k, 4), E, 16)
                ring_cap_p = max(1, min(want, ex_p // 4 if ex_p >= 8 else ex_p - 1))
        else:
            # Exact safety invariant for offload: S_p + ring_cap_p >= M so fallback can never clobber an active slot.
            min_ring_safe = max(1, M - S_p)
            if ex_p <= min_ring_safe:
                ring_cap_p = 0
                S_p = C_p
                ex_p = 0
            elif spare_override is not None:
                ring_cap_p = max(min_ring_safe, min(spare_override, ex_p - 1))
            else:
                want = max(min(M, 16), top_k, 8)
                want = min(want, E, max(16, min_ring_safe))
                ring_cap_p = max(min_ring_safe, min(want, ex_p // 4 if ex_p >= 8 else ex_p - 1))
            if ring_cap_p > 0:
                assert S_p + ring_cap_p >= M and ring_cap_p < ex_p, (p, S_p, ring_cap_p, ex_p, M)

        vram_res_p = 0 if ring_cap_p == 0 else min(ex_p - ring_cap_p, total_p)
        dram_res_p = total_p - vram_res_p
        dram_total_p = dram_res_p + ring_cap_p

        base_cnt = vram_res_p // len(layers)
        rem = vram_res_p % len(layers)
        v_pairs: list[tuple[int, int]] = []
        vb_pairs: list[tuple[int, int]] = []
        db_pairs: list[tuple[int, int]] = []
        v_cur = S_p
        d_cur = 0
        for idx_l, l in enumerate(layers):
            vc = min(E, base_cnt + (1 if idx_l < rem else 0))
            v_pairs.append((l, vc))
            vb_pairs.append((l, v_cur))
            db_pairs.append((l, d_cur))
            vram_per_layer[l] = vc
            vram_layer_base[l] = v_cur
            dram_layer_base[l] = d_cur
            v_cur += vc
            d_cur += E - vc
        assert v_cur == S_p + vram_res_p
        assert d_cur == dram_res_p

        pool_plans.append(
            LowRamPoolPlan(
                pool_id=p,
                layers=layers,
                num_experts=E,
                cache_size=C_p,
                stage_slots=S_p,
                exclusive_slots=ex_p,
                ring_cap=ring_cap_p,
                vram_resident=vram_res_p,
                dram_resident=dram_res_p,
                dram_total=dram_total_p,
                vram_per_layer=tuple(v_pairs),
                vram_layer_base=tuple(vb_pairs),
                dram_layer_base=tuple(db_pairs),
            )
        )

    assert min(owner) >= 0, owner
    total_vram_res = sum(pp.vram_resident for pp in pool_plans)
    if total_vram_res <= 0:
        raise ValueError(
            f"--moe-low-ram: moe_cache_size={sum(pool_sizes)} with pool_sizes={pool_sizes} leaves zero "
            "exclusive VRAM slots across all pools; increase --moe-cache-size or disable --moe-prefill-overlap"
        )

    return LowRamPlan(
        num_layers=num_layers,
        num_experts=E,
        cache_size=sum(pool_sizes),
        prefill_overlap=overlap,
        stage_slots=sum(pp.stage_slots for pp in pool_plans),
        exclusive_slots=sum(pp.exclusive_slots for pp in pool_plans),
        ring_cap=max(pp.ring_cap for pp in pool_plans),
        vram_resident=total_vram_res,
        dram_resident=sum(pp.dram_resident for pp in pool_plans),
        dram_total=sum(pp.dram_total for pp in pool_plans),
        vram_per_layer=tuple(vram_per_layer),
        vram_layer_base=tuple(vram_layer_base),
        dram_layer_base=tuple(dram_layer_base),
        pools=tuple(pool_plans),
        pool_of_layer=tuple(owner),
    )


def alloc_low_ram_vram_slabs(
    *,
    bank_roles: list[str],
    pool_layouts: list[list[tuple[torch.dtype, tuple[int, ...]]]],
    pool_sizes: list[int],
    pool_pad_bytes: list[list[int]],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]], bool]:
    """Allocate GPU VRAM caches matching OffloadMoeCache._alloc_banks + per-pool typed views.

    Returns (vram_caches, pool_views, raw_banks) where vram_caches[role] is a flat uint8
    slab when raw_banks=True (multiple layouts or any tail padding) else [C, *shape].
    """
    import math

    P = len(pool_sizes)
    raw_banks = len(set(tuple(lay) for lay in pool_layouts)) > 1 or any(
        pad > 0 for pads in pool_pad_bytes for pad in pads
    )
    row_bytes = [
        [math.prod(shape) * torch.empty((), dtype=dtype).element_size() for dtype, shape in lay]
        for lay in pool_layouts
    ]
    vram_caches: dict[str, torch.Tensor] = {}
    pool_views: list[dict[str, torch.Tensor]] = [{} for _ in range(P)]
    for k, role in enumerate(bank_roles):
        if raw_banks:
            offsets = [0]
            for p in range(P - 1):
                offsets.append(offsets[-1] + pool_sizes[p] * row_bytes[p][k] + pool_pad_bytes[p][k])
            total_bytes = sum(
                pool_sizes[p] * row_bytes[p][k] + pool_pad_bytes[p][k] for p in range(P)
            ) + max(pool_pad_bytes[p][k] for p in range(P))
            slab = torch.zeros(total_bytes, dtype=torch.uint8, device=device)
            vram_caches[role] = slab
            for p in range(P):
                dtype, shape = pool_layouts[p][k]
                rb = row_bytes[p][k]
                if rb == 0:
                    pool_views[p][role] = torch.empty((pool_sizes[p], *shape), dtype=dtype, device=device)
                else:
                    off = offsets[p]
                    pool_views[p][role] = slab[off : off + pool_sizes[p] * rb].view(dtype).view(pool_sizes[p], *shape)
        else:
            dtype, shape = pool_layouts[0][k]
            buf = torch.zeros((sum(pool_sizes), *shape), dtype=dtype, device=device)
            vram_caches[role] = buf
            cur = 0
            for p, s in enumerate(pool_sizes):
                pool_views[p][role] = buf if (cur == 0 and s == buf.shape[0]) else buf[cur : cur + s]
                cur += s
    return vram_caches, pool_views, raw_banks


@dataclass
class LowRamLoadResult:
    """Pre-populated GPU caches and unified pinned DRAM banks produced by the streaming loader."""

    plan: LowRamPlan
    vram_caches: dict[str, torch.Tensor]
    dram_banks: dict[str, torch.Tensor]
    dram_host_banks: dict[Any, Any]
    pool_dram_banks: list[dict[str, torch.Tensor]] | None = None
    layer_tags: list | None = None
    row_tail_bytes: dict[str, list[int]] | None = None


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


def build_low_ram_mixed_expert_banks(
    model_path: str,
    model_config,
    *,
    layer_methods: list,
    plan: LowRamPlan,
    device: torch.device,
    dummy: bool = False,
    parallel: bool | None = None,
    workers: int = 8,
    chunk: int = 8 << 20,
):
    """Stream mixed-format safetensors experts directly into multi-pool VRAM slabs and per-pool DRAM banks."""
    from freetoken.moe.expert_banks import ExpertBanks, _dummy_fill, method_groups, placeholder_bank
    from freetoken.moe.expert_pieces import iter_expert_pieces
    from freetoken.moe.legacy_format import legacy_format_for

    L, E = plan.num_layers, plan.num_experts
    assert len(layer_methods) == L
    for m in layer_methods:
        if any(spec.resident for spec in m.layout().values()):
            raise ValueError(
                f"experts of several formats cannot use the {m.kernel.name} kernel, which keeps GPU-resident alphas"
            )

    bank_roles: list[str] = list(
        dict.fromkeys(role for m in layer_methods for role, spec in m.layout().items() if not spec.resident)
    )
    P = len(plan.pools)
    pool_layouts: list[list[tuple[torch.dtype, tuple[int, ...]]]] = []
    for pp in plan.pools:
        lay = layer_methods[pp.layers[0]].layout()
        pool_layouts.append([
            (lay[r].dtype, tuple(lay[r].shape)) if r in lay else (torch.uint8, (0,)) for r in bank_roles
        ])
    pool_pad_bytes = [[0] * len(bank_roles) for _ in range(P)]
    vram_caches, vram_pool_views, _ = alloc_low_ram_vram_slabs(
        bank_roles=bank_roles,
        pool_layouts=pool_layouts,
        pool_sizes=[pp.cache_size for pp in plan.pools],
        pool_pad_bytes=pool_pad_bytes,
        device=device,
    )

    pool_dram_banks: list[dict[str, torch.Tensor]] = [{} for _ in range(P)]
    all_hb: dict[tuple[int, str], HostBank] = {}
    for p, pp in enumerate(plan.pools):
        for k, role in enumerate(bank_roles):
            dtype, shape = pool_layouts[p][k]
            if shape == (0,):
                pool_dram_banks[p][role] = placeholder_bank(pp.dram_total)
            else:
                hb = HostBank((pp.dram_total, *shape), dtype)
                all_hb[(p, role)] = hb
                pool_dram_banks[p][role] = hb.tensor

    if dummy:
        for p, pp in enumerate(plan.pools):
            for k, role in enumerate(bank_roles):
                if pool_layouts[p][k][1] == (0,):
                    continue
                _dummy_fill(role, pool_dram_banks[p][role])
                if pp.vram_resident > 0:
                    _dummy_fill(role, vram_pool_views[p][role][pp.stage_slots : pp.stage_slots + pp.vram_resident])
        if torch.cuda.is_available() and all_hb:
            pin_banks(all_hb)
    else:
        groups = method_groups(layer_methods)
        par = bool(parallel)
        written = torch.zeros(L, E, dtype=torch.int32)
        for method, layers in groups:
            pack = method.pack
            roles_m = [r for r, spec in method.layout().items() if not spec.resident]
            try:
                pieces = iter_expert_pieces(
                    model_path, model_config, method.kind, layers=layers, parallel=par, workers=workers, chunk=chunk
                )
            except NotImplementedError:
                pieces = iter_expert_pieces(
                    model_path, model_config, method.kind, layers=layers, parallel=False, workers=workers, chunk=chunk
                )
            for layer_id, e0, e1, piece in pieces:
                if layer_id not in layers or not (0 <= e0 < e1 <= E) or written[layer_id, e0:e1].any():
                    raise ValueError(f"mixed expert piece invalid or repeated: layer {layer_id}, experts {e0}:{e1}")
                written[layer_id, e0:e1] = 1
                p = plan.pool_of_layer[layer_id]
                v_cnt = plan.vram_per_layer[layer_id]
                v_base = plan.vram_layer_base[layer_id]
                d_base = plan.dram_layer_base[layer_id]
                v_hi = min(e1, v_cnt)
                if e0 < v_hi:
                    sub = piece if (e0 == 0 and v_hi == e1) else {k: v[: v_hi - e0] for k, v in piece.items()}
                    out = {r: vram_pool_views[p][r][v_base + e0 : v_base + v_hi] for r in roles_m}
                    pack(sub, out)
                d_lo = max(e0, v_cnt)
                if d_lo < e1:
                    off = d_lo - e0
                    sub = piece if off == 0 else {k: v[off:] for k, v in piece.items()}
                    d0 = d_base + (d_lo - v_cnt)
                    d1 = d_base + (e1 - v_cnt)
                    out = {r: pool_dram_banks[p][r][d0:d1] for r in roles_m}
                    pack(sub, out)
        missing = (written == 0).nonzero().tolist()
        if missing:
            raise ValueError(f"mixed expert banks missing {len(missing)} (layer, expert) rows (first {missing[:4]})")
        if torch.cuda.is_available() and all_hb:
            pin_banks(all_hb)

    formats = [legacy_format_for(m.kind, m.kernel.name) for m in layer_methods]
    primary = method_groups(layer_methods)[0][0]
    sources = {role: [pool_dram_banks[plan.pool_of_layer[l]][role] for l in range(L)] for role in bank_roles}
    banks = ExpertBanks(
        legacy_format_for(primary.kind, primary.kernel.name),
        sources,
        kind=primary.kind,
        kernel=primary.kernel.name,
        layer_tags=formats,
        layer_formats=formats,
    )
    result = LowRamLoadResult(
        plan=plan,
        vram_caches=vram_caches,
        dram_banks=pool_dram_banks[0],
        dram_host_banks=all_hb,
        pool_dram_banks=pool_dram_banks,
        layer_tags=formats,
    )
    return banks, result


class LowRamPoolState:
    """Per-pool device rings, pointer tables, and eviction scratch for multi-pool --moe-low-ram."""

    def __init__(
        self,
        cache,
        pool_plan: LowRamPoolPlan,
        dram_banks_p: dict[str, torch.Tensor],
        *,
        device: torch.device,
    ) -> None:
        from freetoken.kernel.pinned import device_ptr
        from freetoken.moe.legacy_format import canonical_role

        self.plan = pool_plan
        self.pool_id = pool_plan.pool_id
        self.stage_slots = pool_plan.stage_slots
        self.ring_cap = pool_plan.ring_cap
        self.dram_total = pool_plan.dram_total
        self.device = device

        g = cache._pool_layout(self.pool_id)
        by_role = {canonical_role(k): v for k, v in dram_banks_p.items()}
        # Filter out zero-byte placeholder roles so fused copy kernels never dereference null pointers.
        self.active_bank_ids: list[int] = [
            k for k in range(len(cache.bank_schema)) if cache._row_bytes[g][k] > 0
        ]
        pool_views_all = cache._pool_bank_views[self.pool_id]
        self.dram_tensors: list[torch.Tensor] = [
            by_role[canonical_role(cache.bank_schema[k])] for k in self.active_bank_ids
        ]
        self.vram_tensors: list[torch.Tensor] = [pool_views_all[k] for k in self.active_bank_ids]
        self.vram_row_bytes: list[int] = [cache._row_bytes[g][k] for k in self.active_bank_ids]
        self.dram_row_bytes: list[int] = [t[0].numel() * t[0].element_size() for t in self.dram_tensors]

        vram_bases = [cache.banks[k][1].data_ptr() + cache._pool_offsets[k][self.pool_id] for k in self.active_bank_ids]
        dram_bases = [device_ptr(t) for t in self.dram_tensors]
        self.vram_dev_ptrs = torch.tensor(vram_bases, dtype=torch.int64, device=device)
        self.dram_dev_ptrs = torch.tensor(dram_bases, dtype=torch.int64, device=device)
        self.feat_bytes = torch.tensor(self.vram_row_bytes, dtype=torch.int64, device=device)
        self.stage_dev_ptrs = [
            torch.tensor(
                [cache.banks[k][1].data_ptr() + b * cache._stage_bytes[k] for k in self.active_bank_ids],
                dtype=torch.int64,
                device=device,
            )
            for b in range(2)
        ]
        self._aligned_16 = (
            all(r % 16 == 0 for r in self.vram_row_bytes)
            and all(addr % 16 == 0 for addr in vram_bases)
            and all(addr % 16 == 0 for addr in dram_bases)
            and all(cache._stage_bytes[k] % 16 == 0 for k in self.active_bank_ids)
        )

        if self.ring_cap > 0:
            free_vram_start = pool_plan.stage_slots + pool_plan.vram_resident
            vram_free_init = torch.arange(free_vram_start, free_vram_start + self.ring_cap, dtype=torch.int32)
            dram_free_init = torch.arange(pool_plan.dram_resident, pool_plan.dram_total, dtype=torch.int32)
            self.vram_free_ring = vram_free_init.to(device)
            self.dram_free_ring = dram_free_init.to(device)
            self.dtoh_vram_slots = torch.empty((self.ring_cap,), dtype=torch.int32, device=device)
            self.dtoh_dram_slots = torch.empty((self.ring_cap,), dtype=torch.int32, device=device)
        else:
            # Inclusive fallback pool: dummy 1-element tensors (never written since dtoh_count == 0).
            self.vram_free_ring = torch.zeros((1,), dtype=torch.int32, device=device)
            self.dram_free_ring = torch.zeros((1,), dtype=torch.int32, device=device)
            self.dtoh_vram_slots = torch.zeros((1,), dtype=torch.int32, device=device)
            self.dtoh_dram_slots = torch.zeros((1,), dtype=torch.int32, device=device)
        self.vram_ring_head = torch.zeros((1,), dtype=torch.int64, device=device)
        self.dram_ring_head = torch.zeros((1,), dtype=torch.int64, device=device)
        self.num_dtoh = torch.zeros((1,), dtype=torch.int64, device=device)


class LowRamDramState:
    """Runtime state for an exclusive DRAM+VRAM OffloadMoeCache (1 or P per-format pools)."""

    def __init__(
        self,
        cache,
        plan: LowRamPlan,
        dram_banks: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]],
        *,
        decode_target: str,
        source_runs: dict | None = None,
        evict_mode: str | None = None,
        d2h_engine: str | None = None,
    ) -> None:
        self.plan = plan
        self.stage_slots = plan.stage_slots
        self.ring_cap = plan.ring_cap
        self.dram_total = plan.dram_total
        self.device = cache.device
        self.evict_mode = evict_mode or evict_mode_from_env(decode_target)
        self.d2h_engine = d2h_engine or d2h_engine_from_env()
        self.evict_bpb = evict_bpb_from_env()
        self.source_runs = source_runs

        pool_dram_list = dram_banks if isinstance(dram_banks, list) else [dram_banks]
        assert len(pool_dram_list) == len(plan.pools), (len(pool_dram_list), len(plan.pools))
        if len(plan.pools) > 1 and source_runs is not None:
            raise ValueError("--moe-low-ram multi-pool caches do not support wide shared source_runs")

        L, E = plan.num_layers, plan.num_experts
        slot_for_id = torch.full((L, E), -1, dtype=torch.int32)
        dram_slot_for_id = torch.full((L, E), -1, dtype=torch.int32)
        id_of_slot = torch.full((plan.cache_size,), -1, dtype=torch.int32)
        usage = torch.zeros((plan.cache_size,), dtype=torch.int64)

        for p, pp in enumerate(plan.pools):
            p_base = cache.pool_bases[p]
            for l in pp.layers:
                v_cnt = plan.vram_per_layer[l]
                v_base = plan.vram_layer_base[l]
                d_base = plan.dram_layer_base[l]
                if v_cnt > 0:
                    v_slots = torch.arange(v_base, v_base + v_cnt, dtype=torch.int32)
                    eids = torch.arange(l * E, l * E + v_cnt, dtype=torch.int32)
                    slot_for_id[l, :v_cnt] = v_slots
                    id_of_slot[p_base + v_base : p_base + v_base + v_cnt] = eids
                    usage[p_base + v_base : p_base + v_base + v_cnt] = 1
                d_cnt = E - v_cnt
                if d_cnt > 0:
                    dram_slot_for_id[l, v_cnt:] = torch.arange(d_base, d_base + d_cnt, dtype=torch.int32)
            if pp.ring_cap > 0:
                free_start = p_base + pp.stage_slots + pp.vram_resident
                usage[free_start : free_start + pp.ring_cap] = _INF_USAGE

        cache.slot_for_id.copy_(slot_for_id.to(self.device))
        cache.id_of_slot.copy_(id_of_slot.to(self.device))
        cache.usage.copy_(usage.to(self.device))
        cache.step.fill_(1)

        self.dram_slot_for_id = dram_slot_for_id.to(self.device)
        self.stat_evictions = torch.zeros((L,), dtype=torch.int64, device=self.device)
        self.pools: list[LowRamPoolState] = [
            LowRamPoolState(cache, pp, pool_dram_list[p], device=self.device) for p, pp in enumerate(plan.pools)
        ]
        self._pending_pool_id: int = 0

        ps0 = self.pools[0]
        self.dram_tensors = ps0.dram_tensors
        self.vram_tensors = ps0.vram_tensors
        self.vram_row_bytes = ps0.vram_row_bytes
        self.dram_row_bytes = ps0.dram_row_bytes
        self.vram_free_ring = ps0.vram_free_ring
        self.vram_ring_head = ps0.vram_ring_head
        self.dram_free_ring = ps0.dram_free_ring
        self.dram_ring_head = ps0.dram_ring_head
        self.dtoh_vram_slots = ps0.dtoh_vram_slots
        self.dtoh_dram_slots = ps0.dtoh_dram_slots
        self.num_dtoh = ps0.num_dtoh
        self.dram_dev_ptrs = ps0.dram_dev_ptrs
        self.vram_dev_ptrs = ps0.vram_dev_ptrs
        self.feat_bytes = ps0.feat_bytes
        self.stage_dev_ptrs = ps0.stage_dev_ptrs
        self._aligned_16 = ps0._aligned_16

        self.prefill_vram_dst = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_vram_src = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_vram_num = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.prefill_dram_dst = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_dram_src = torch.empty((E,), dtype=torch.int32, device=self.device)
        self.prefill_dram_num = torch.zeros((1,), dtype=torch.int64, device=self.device)

        self._dma_evictor = None
        self._evict_stream: torch.cuda.Stream | None = None
        self._evict_start_event: torch.cuda.Event | None = None
        self._evict_done_event: torch.cuda.Event | None = None
        self._sm_evict_pending = False
        self._dtoh_deferred = False

        if self.device.type == "cuda":
            self._init_evictor()

    def _init_evictor(self) -> None:
        if self.d2h_engine == "dma" and len(self.pools) == 1 and self.pools[0].ring_cap > 0:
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
        ps = self.pools[self._pending_pool_id]
        if ps.ring_cap == 0:
            return
        if self._dma_evictor is not None:
            self._dma_evictor.publish(
                st.cuda_stream,
                ps.num_dtoh.data_ptr(),
                ps.dtoh_vram_slots.data_ptr(),
                ps.dtoh_dram_slots.data_ptr(),
            )
            if self.evict_mode == "sync":
                self._dma_evictor.wait(st.cuda_stream)
            return

        if self.evict_mode == "sync":
            self._run_sm_dtoh(cache, ps)
            return

        self._evict_start_event.record(st)
        with torch.cuda.stream(self._evict_stream):
            self._evict_stream.wait_event(self._evict_start_event)
            self._run_sm_dtoh(cache, ps)
            self._evict_done_event.record(self._evict_stream)
        self._sm_evict_pending = True

    def _run_sm_dtoh(self, cache, ps: LowRamPoolState) -> None:
        if self.source_runs is not None:
            from freetoken.kernel.triton.shard_copy import shard_copy_scatter

            shard_copy_scatter(
                ps.dram_dev_ptrs,
                ps.vram_dev_ptrs,
                cache._shard_runs,
                ps.dtoh_dram_slots,
                ps.dtoh_vram_slots,
                ps.num_dtoh,
                word=cache._shard_word,
                programs=max(2, self.evict_bpb),
            )
            return
        if ps._aligned_16:
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            fast_index_copy_multi_jit(
                ps.dram_dev_ptrs,
                ps.vram_dev_ptrs,
                ps.feat_bytes,
                ps.dtoh_dram_slots,
                ps.dtoh_vram_slots,
                ps.num_dtoh,
                blocks_per_bank=self.evict_bpb,
            )
            return
        from freetoken.kernel import fast_index_copy_jit

        for dram_t, vram_t in zip(ps.dram_tensors, ps.vram_tensors):
            if vram_t.numel() == 0:
                continue
            fast_index_copy_jit(dram_t, ps.dtoh_dram_slots, vram_t, ps.dtoh_vram_slots, ps.num_dtoh)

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
        E = self.plan.num_experts
        slot = cache.slot_for_id.cpu()
        dram = self.dram_slot_for_id.cpu()
        for p, ps in enumerate(self.pools):
            pp = ps.plan
            C, S, K = pp.cache_size, pp.stage_slots, pp.ring_cap
            id_of = cache._pool_id_of_slot[p].cpu().tolist()
            usage = cache._pool_usage[p].cpu().tolist()
            seen_vram: set[int] = set()
            seen_dram: set[int] = set()
            ex_count = 0
            for l in pp.layers:
                for e in range(E):
                    eid = l * E + e
                    g, d = int(slot[l, e]), int(dram[l, e])
                    if g >= S:
                        assert d == -1, f"pool {p} eid={eid} in exclusive slot {g} must have dram=-1, got {d}"
                        assert S <= g < C, f"pool {p} eid={eid} slot {g} out of [{S}, {C})"
                        assert g not in seen_vram, f"pool {p} duplicate VRAM slot {g}"
                        assert id_of[g] == eid, f"pool {p} id_of_slot[{g}]={id_of[g]} != {eid}"
                        assert usage[g] < _INF_USAGE, f"pool {p} occupied slot {g} has INF usage"
                        seen_vram.add(g)
                        ex_count += 1
                    else:
                        assert 0 <= d < pp.dram_total, (
                            f"pool {p} eid={eid} not in exclusive VRAM (g={g}) invalid dram={d}/{pp.dram_total}"
                        )
                        assert d not in seen_dram, f"pool {p} duplicate DRAM slot {d}"
                        seen_dram.add(d)
                        if g >= 0:
                            assert 0 <= g < S, f"pool {p} volatile slot {g} out of [0, {S})"
                            assert g not in seen_vram, f"pool {p} duplicate volatile VRAM slot {g}"
                            assert id_of[g] == eid, f"pool {p} id_of_slot[{g}]={id_of[g]} != {eid}"
                            seen_vram.add(g)
            assert ex_count == pp.vram_resident, (p, ex_count, pp.vram_resident)
            assert len(seen_dram) == pp.dram_resident, (p, len(seen_dram), pp.dram_resident)
            if K > 0:
                vring = ps.vram_free_ring.cpu().tolist()
                dring = ps.dram_free_ring.cpu().tolist()
                assert len(vring) == K and len(set(vring)) == K, f"pool {p} vram_free_ring duplicates: {vring}"
                assert len(dring) == K and len(set(dring)) == K, f"pool {p} dram_free_ring duplicates: {dring}"
                for v in vring:
                    assert S <= v < C, f"pool {p} free vram slot {v} outside [{S}, {C})"
                    assert v not in seen_vram, f"pool {p} free vram slot {v} aliases live expert"
                    assert id_of[v] == -1 and usage[v] == _INF_USAGE, (p, v, id_of[v], usage[v])
                for d in dring:
                    assert 0 <= d < pp.dram_total, f"pool {p} free dram slot {d} outside [0, {pp.dram_total})"
                    assert d not in seen_dram, f"pool {p} free dram slot {d} aliases live expert"


__all__ = [
    "LowRamDramState",
    "LowRamLoadResult",
    "LowRamPlan",
    "LowRamPoolPlan",
    "LowRamPoolState",
    "alloc_low_ram_vram_slabs",
    "build_low_ram_expert_banks",
    "build_low_ram_mixed_expert_banks",
    "load_low_ram_expert_banks",
    "d2h_engine_from_env",
    "evict_bpb_from_env",
    "evict_mode_from_env",
    "plan_low_ram",
    "plan_low_ram_pools",
    "spare_slots_override_from_env",
]
