"""Device-side Triton kernels for --moe-low-ram exclusive DRAM+VRAM expert caching."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from flashlib.kernels.slot_cache import Stat

from freetoken.moe.offload_kernels import (
    _HYBRID_EVICT_CHUNK,
    _HYBRID_FETCH_BY_RECENCY,
    _HYBRID_FETCH_ROUND,
    _HYBRID_FETCH_SEED,
    HybridRoutes,
)

_INF_USAGE = (1 << 63) - 1
_STAT_ACTIVE = int(Stat.ACTIVE)
_STAT_MISS = int(Stat.MISS)
_STAT_CALLS = int(Stat.CALLS)


@triton.jit(
    do_not_specialize=[
        "layer_id",
        "num_active",
        "cache_size",
        "stage_slots",
        "ring_cap",
    ]
)
def _ensure_experts_low_ram_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    dram_slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    vram_free_ring_ptr,
    vram_ring_head_ptr,
    dram_free_ring_ptr,
    dram_ring_head_ptr,
    dtoh_vram_ptr,
    dtoh_dram_ptr,
    num_dtoh_ptr,
    lru_stats_ptr,
    evict_stats_ptr,
    layer_id,
    num_active,
    num_experts: tl.constexpr,
    cache_size,
    stage_slots,
    ring_cap,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    STATS: tl.constexpr,
    STAT_ACTIVE: tl.constexpr,
    STAT_MISS: tl.constexpr,
    STAT_CALLS: tl.constexpr,
):
    """Exclusive DRAM+VRAM LRU ensure for GPU-offload decode.

    Slots [0, stage_slots) are volatile (clean: their experts keep a DRAM copy).
    Slots [stage_slots, cache_size) are exclusive (VRAM-only; free swap slots carry usage=INF).
    Once dtoh_count reaches ring_cap in a single layer, remaining misses use volatile slots
    (guaranteed available since stage_slots >= num_experts), bounding num_dtoh <= ring_cap.
    """
    INF = 9223372036854775807
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    base = layer_id * num_experts

    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    is_active = tl.zeros((BLOCK_E,), dtype=tl.int1)
    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        is_active = is_active | (off_e == e)
    tl.store(active_mask_ptr + off_e, is_active.to(tl.int32), mask=e_mask)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_hit = is_active & (slot >= 0) & e_mask
    is_missing = is_active & (slot == -1) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    tl.store(num_indices_ptr, num_missing.to(tl.int64))
    tl.store(usage_ptr + slot, step, mask=is_hit)
    missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1

    dtoh_count = tl.full((), 0, tl.int64)
    if num_missing > 0:
        off_k = tl.arange(0, CHUNK)
        vram_head = tl.load(vram_ring_head_ptr)
        dram_head = tl.load(dram_ring_head_ptr)
        tl.debug_barrier()
        if SMALL:
            u_reg = tl.load(usage_ptr + off_k, mask=off_k < cache_size, other=INF).to(tl.int64)
        for i in tl.range(num_missing):
            can_ex = (ring_cap > 0) & (dtoh_count < ring_cap)
            if SMALL:
                u_cand = tl.where(can_ex | (off_k < stage_slots), u_reg, INF)
                victim = tl.argmin(u_cand, axis=0).to(tl.int32)
            else:
                limit = tl.where(can_ex, cache_size, stage_slots)
                best_u = tl.full((), INF, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(usage_ptr + offs, mask=offs < limit, other=INF).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s

            e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))
            old_id = tl.load(id_of_slot_ptr + victim)
            d_in = tl.load(dram_slot_for_id_ptr + base + e)
            if victim < stage_slots:
                tl.debug_barrier()
                if old_id >= 0:
                    tl.store(slot_for_id_ptr + old_id, -1)
                tl.store(id_of_slot_ptr + victim, base + e)
                tl.store(slot_for_id_ptr + base + e, victim)
                tl.store(usage_ptr + victim, step)
                if SMALL:
                    u_reg = tl.where(off_k == victim, step, u_reg)
                tl.store(evict_slots_ptr + i, victim)
                tl.store(src_indices_ptr + i, d_in)
            else:
                safe_cap = tl.maximum(ring_cap, 1)
                vh = vram_head % safe_cap
                dh = dram_head % safe_cap
                v_dst = tl.load(vram_free_ring_ptr + vh)
                d_spare = tl.load(dram_free_ring_ptr + dh)
                # All warps must read old ring entries before any warp overwrites them.
                tl.debug_barrier()
                tl.store(vram_free_ring_ptr + vh, victim)
                tl.store(dram_free_ring_ptr + dh, d_in)
                vram_head += 1
                dram_head += 1
                if old_id >= 0:
                    tl.store(slot_for_id_ptr + old_id, -1)
                    tl.store(dram_slot_for_id_ptr + old_id, d_spare)
                tl.store(id_of_slot_ptr + victim, -1)
                tl.store(usage_ptr + victim, INF)
                tl.store(id_of_slot_ptr + v_dst, base + e)
                tl.store(slot_for_id_ptr + base + e, v_dst)
                tl.store(dram_slot_for_id_ptr + base + e, -1)
                tl.store(usage_ptr + v_dst, step)
                if SMALL:
                    u_reg = tl.where(off_k == victim, INF, u_reg)
                    u_reg = tl.where(off_k == v_dst, step, u_reg)
                tl.store(evict_slots_ptr + i, v_dst)
                tl.store(src_indices_ptr + i, d_in)
                tl.store(dtoh_vram_ptr + dtoh_count, victim)
                tl.store(dtoh_dram_ptr + dtoh_count, d_spare)
                dtoh_count += 1
            tl.debug_barrier()
        tl.store(vram_ring_head_ptr, vram_head)
        tl.store(dram_ring_head_ptr, dram_head)
    tl.store(num_dtoh_ptr, dtoh_count)
    tl.debug_barrier()

    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        s = tl.load(slot_for_id_ptr + base + e)
        tl.debug_barrier()
        tl.store(expert_ids_ptr + i, s)

    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(lru_stats_ptr + STAT_ACTIVE, tl.load(lru_stats_ptr + STAT_ACTIVE) + n_active)
        tl.store(lru_stats_ptr + STAT_MISS, tl.load(lru_stats_ptr + STAT_MISS) + num_missing)
        tl.store(lru_stats_ptr + STAT_CALLS, tl.load(lru_stats_ptr + STAT_CALLS) + 1)
        tl.store(evict_stats_ptr + layer_id, tl.load(evict_stats_ptr + layer_id) + dtoh_count)


@triton.jit(
    do_not_specialize=[
        "layer_id",
        "num_active",
        "max_fetch",
        "fetch_frac_q16",
        "fetch_cap",
        "cache_size",
        "stage_slots",
        "ring_cap",
    ]
)
def _ensure_experts_hybrid_low_ram_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    dram_slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    num_missing_full_ptr,
    expert_recency_ptr,
    weights_ptr,
    cpu_ids_ptr,
    gpu_w_ptr,
    vram_free_ring_ptr,
    vram_ring_head_ptr,
    dram_free_ring_ptr,
    dram_ring_head_ptr,
    dtoh_vram_ptr,
    dtoh_dram_ptr,
    num_dtoh_ptr,
    stats_ptr,
    stats_layer_ptr,
    evict_stats_ptr,
    layer_id,
    num_active,
    max_fetch,
    fetch_frac_q16,
    fetch_cap,
    num_experts: tl.constexpr,
    cache_size,
    stage_slots,
    ring_cap,
    seed,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    BY_RECENCY: tl.constexpr,
    ROUND: tl.constexpr,
    CLAMP: tl.constexpr,
    STATS: tl.constexpr,
):
    """Exclusive DRAM+VRAM capped-fetch LRU ensure for hybrid decode.

    CPU-assigned overflow routes receive their unified DRAM slot id (not layer-local expert id)
    in cpu_ids_ptr, so the C++ CPU MoE kernels read the unified DRAM bank unchanged.
    """
    INF = 9223372036854775807
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    base = layer_id * num_experts

    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    is_active = tl.zeros((BLOCK_E,), dtype=tl.int1)
    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        is_active = is_active | (off_e == e)
    tl.store(active_mask_ptr + off_e, is_active.to(tl.int32), mask=e_mask)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_missing = is_active & (slot == -1) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))

    if fetch_frac_q16 > 0:
        lo = (num_missing * fetch_frac_q16) >> 16
        if ROUND == 1:
            rem = (num_missing * fetch_frac_q16) & 0xFFFF
            u = tl.rand(seed, (step & 0x7FFFFFFF).to(tl.int32))
            max_fetch = lo + ((u * 65536.0) < rem.to(tl.float32)).to(tl.int32)
        elif ROUND == 2:
            max_fetch = (num_missing * fetch_frac_q16 + 0xFFFF) >> 16
        else:
            cost_lo = tl.maximum(lo * ((1 << 16) - fetch_frac_q16), (num_missing - lo) * fetch_frac_q16)
            cost_hi = tl.maximum(
                (lo + 1) * ((1 << 16) - fetch_frac_q16), (num_missing - lo - 1) * fetch_frac_q16
            )
            max_fetch = tl.where(cost_lo <= cost_hi, lo, lo + 1)

    is_hit = is_active & (slot >= 0) & e_mask
    avail_slots = cache_size - ring_cap - tl.sum(is_hit.to(tl.int32))
    num_fetch = tl.minimum(tl.minimum(num_missing, tl.minimum(max_fetch, fetch_cap)), avail_slots)
    tl.store(num_missing_full_ptr, num_missing.to(tl.int64))
    tl.store(num_indices_ptr, num_fetch.to(tl.int64))
    tl.store(usage_ptr + slot, step, mask=is_hit)

    if BY_RECENCY:
        rec = tl.load(expert_recency_ptr + base + off_e, mask=e_mask, other=-1).to(tl.int64)
        score = tl.where(
            is_missing, rec * num_experts + (num_experts - 1 - off_e), -1152921504606846976
        ).to(tl.int64)
    else:
        missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1

    dtoh_count = tl.full((), 0, tl.int64)
    if num_fetch > 0:
        off_k = tl.arange(0, CHUNK)
        vram_head = tl.load(vram_ring_head_ptr)
        dram_head = tl.load(dram_ring_head_ptr)
        tl.debug_barrier()
        if SMALL:
            u_reg = tl.load(usage_ptr + off_k, mask=off_k < cache_size, other=INF).to(tl.int64)
        for i in tl.range(num_fetch):
            can_ex = (ring_cap > 0) & (dtoh_count < ring_cap)
            if SMALL:
                u_cand = tl.where(can_ex | (off_k < stage_slots), u_reg, INF)
                victim = tl.argmin(u_cand, axis=0).to(tl.int32)
            else:
                limit = tl.where(can_ex, cache_size, stage_slots)
                best_u = tl.full((), INF, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(usage_ptr + offs, mask=offs < limit, other=INF).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s

            if BY_RECENCY:
                e = tl.argmax(score, axis=0).to(tl.int32)
                score = tl.where(off_e == e, -1152921504606846976, score)
            else:
                e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))

            old_id = tl.load(id_of_slot_ptr + victim)
            d_in = tl.load(dram_slot_for_id_ptr + base + e)
            if victim < stage_slots:
                tl.debug_barrier()
                if old_id >= 0:
                    tl.store(slot_for_id_ptr + old_id, -1)
                tl.store(id_of_slot_ptr + victim, base + e)
                tl.store(slot_for_id_ptr + base + e, victim)
                tl.store(usage_ptr + victim, step)
                if SMALL:
                    u_reg = tl.where(off_k == victim, step, u_reg)
                tl.store(evict_slots_ptr + i, victim)
                tl.store(src_indices_ptr + i, d_in)
            else:
                safe_cap = tl.maximum(ring_cap, 1)
                vh = vram_head % safe_cap
                dh = dram_head % safe_cap
                v_dst = tl.load(vram_free_ring_ptr + vh)
                d_spare = tl.load(dram_free_ring_ptr + dh)
                tl.debug_barrier()
                tl.store(vram_free_ring_ptr + vh, victim)
                tl.store(dram_free_ring_ptr + dh, d_in)
                vram_head += 1
                dram_head += 1
                if old_id >= 0:
                    tl.store(slot_for_id_ptr + old_id, -1)
                    tl.store(dram_slot_for_id_ptr + old_id, d_spare)
                tl.store(id_of_slot_ptr + victim, -1)
                tl.store(usage_ptr + victim, INF)
                tl.store(id_of_slot_ptr + v_dst, base + e)
                tl.store(slot_for_id_ptr + base + e, v_dst)
                tl.store(dram_slot_for_id_ptr + base + e, -1)
                tl.store(usage_ptr + v_dst, step)
                if SMALL:
                    u_reg = tl.where(off_k == victim, INF, u_reg)
                    u_reg = tl.where(off_k == v_dst, step, u_reg)
                tl.store(evict_slots_ptr + i, v_dst)
                tl.store(src_indices_ptr + i, d_in)
                tl.store(dtoh_vram_ptr + dtoh_count, victim)
                tl.store(dtoh_dram_ptr + dtoh_count, d_spare)
                dtoh_count += 1
            tl.debug_barrier()
        tl.store(vram_ring_head_ptr, vram_head)
        tl.store(dram_ring_head_ptr, dram_head)
    tl.store(num_dtoh_ptr, dtoh_count)
    tl.debug_barrier()

    # Phase 3: rewrite expert_ids -> GPU slot; write unified DRAM slot to cpu_ids for overflow misses.
    for i in tl.range(num_active):
        e = tl.load(expert_ids_ptr + i)
        s = tl.load(slot_for_id_ptr + base + e)
        d = tl.load(dram_slot_for_id_ptr + base + e)
        tl.debug_barrier()
        on_gpu = s >= 0
        tl.store(cpu_ids_ptr + i, tl.where(on_gpu, -1, d))
        tl.store(gpu_w_ptr + i, tl.where(on_gpu, tl.load(weights_ptr + i), 0.0))
        if CLAMP:
            s = tl.maximum(s, 0)
        tl.store(expert_ids_ptr + i, s)

    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + num_missing)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + num_fetch)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + n_active)
        tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + 1)
        row = stats_layer_ptr + layer_id * 4
        tl.store(row + 0, tl.load(row + 0) + num_missing)
        tl.store(row + 1, tl.load(row + 1) + num_fetch)
        tl.store(row + 2, tl.load(row + 2) + n_active)
        tl.store(row + 3, tl.load(row + 3) + 1)
        tl.store(evict_stats_ptr + layer_id, tl.load(evict_stats_ptr + layer_id) + dtoh_count)

    if BY_RECENCY:
        step_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + step
        tl.store(expert_recency_ptr + base + off_e, step_vec, mask=is_active & e_mask)


@triton.jit(do_not_specialize=["threshold"])
def _prefill_partition_low_ram_kernel(
    slot_row_ptr,
    dram_row_ptr,
    vram_dst_ptr,
    vram_src_ptr,
    vram_num_ptr,
    dram_dst_ptr,
    dram_src_ptr,
    dram_num_ptr,
    threshold,
    num_experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partition layer_id's experts into exclusive VRAM hits (>= threshold) and DRAM rows."""
    offs = tl.arange(0, BLOCK)
    lane = offs < num_experts
    g = tl.load(slot_row_ptr + offs, mask=lane, other=-1)
    d = tl.load(dram_row_ptr + offs, mask=lane, other=-1)
    in_vram = lane & (g >= threshold)
    in_dram = lane & (~in_vram)
    vpos = tl.cumsum(in_vram.to(tl.int32)) - 1
    dpos = tl.cumsum(in_dram.to(tl.int32)) - 1
    tl.store(vram_dst_ptr + vpos, offs.to(tl.int32), mask=in_vram)
    tl.store(vram_src_ptr + vpos, g, mask=in_vram)
    tl.store(vram_num_ptr, tl.sum(in_vram.to(tl.int64)))
    tl.store(dram_dst_ptr + dpos, offs.to(tl.int32), mask=in_dram)
    tl.store(dram_src_ptr + dpos, d, mask=in_dram)
    tl.store(dram_num_ptr, tl.sum(in_dram.to(tl.int64)))


@triton.jit
def _reset_low_ram_cache_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    num_indices_ptr,
    num_dtoh_ptr,
    stage_slots,
    cache_size,
    num_experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Clear only volatile [0, stage_slots); preserve exclusive [stage_slots, cache_size) and rings."""
    INF = 9223372036854775807
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_cache = off < cache_size
    old_id = tl.load(id_of_slot_ptr + off, mask=in_cache, other=-1)
    is_vol = in_cache & (off < stage_slots)
    vol_valid = is_vol & (old_id >= 0)
    tl.store(slot_for_id_ptr + old_id, -1, mask=vol_valid)
    tl.store(id_of_slot_ptr + off, -1, mask=is_vol)
    tl.store(usage_ptr + off, 0, mask=is_vol)
    # Occupied exclusive slots reset to usage=1; free ring slots (old_id < 0) stay at INF.
    is_ex = in_cache & (off >= stage_slots)
    new_u = tl.where(old_id >= 0, 1, INF)
    tl.store(usage_ptr + off, new_u, mask=is_ex)
    tl.store(active_mask_ptr + off, 0, mask=off < num_experts)
    if tl.program_id(0) == 0:
        tl.store(step_ptr, 1)
        tl.store(num_indices_ptr, 0)
        tl.store(num_dtoh_ptr, 0)


def ensure_experts_low_ram(cache, layer_id: int, expert_ids: torch.Tensor) -> None:
    lr = cache.low_ram
    p = cache.pool_of_layer[layer_id]
    ps = lr.pools[p]
    lr._pending_pool_id = p
    id_of_slot, usage = cache.pool_state(layer_id)
    num_slots = ps.plan.cache_size
    block_e = triton.next_power_of_2(cache.num_experts)
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    num_warps = 8 if chunk >= 4096 else 4
    _ensure_experts_low_ram_kernel[(1,)](
        expert_ids,
        cache.slot_for_id.view(-1),
        lr.dram_slot_for_id.view(-1),
        id_of_slot,
        usage,
        cache.step,
        cache.active_mask,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        ps.vram_free_ring,
        ps.vram_ring_head,
        ps.dram_free_ring,
        ps.dram_ring_head,
        ps.dtoh_vram_slots,
        ps.dtoh_dram_slots,
        ps.num_dtoh,
        cache.lru_stats[layer_id] if cache.collect_stats else expert_ids,
        lr.stat_evictions,
        layer_id,
        expert_ids.numel(),
        cache.num_experts,
        num_slots,
        ps.stage_slots,
        ps.ring_cap,
        BLOCK_E=block_e,
        CHUNK=chunk,
        SMALL=num_slots <= chunk,
        STATS=cache.collect_stats,
        STAT_ACTIVE=_STAT_ACTIVE,
        STAT_MISS=_STAT_MISS,
        STAT_CALLS=_STAT_CALLS,
        num_warps=num_warps,
    )


def ensure_experts_hybrid_low_ram(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    max_fetch: int,
    fetch_fraction: float = 0.0,
    clamp: bool = False,
    fetch_cap: int | None = None,
) -> HybridRoutes:
    lr = cache.low_ram
    assert expert_ids.is_cuda, "the hybrid ensure kernel runs on the GPU"
    p = cache.pool_of_layer[layer_id]
    ps = lr.pools[p]
    lr._pending_pool_id = p
    id_of_slot, usage = cache.pool_state(layer_id)
    frac_q16 = min(1 << 16, max(0, round(fetch_fraction * (1 << 16))))
    weights = weights.contiguous()
    routes = HybridRoutes(expert_ids, torch.empty_like(weights), torch.empty_like(expert_ids))
    if ps.ring_cap == 0:
        # Inclusive fallback pool: all slots are volatile/clean, so fetches need no DtoH ring.
        cap = cache.num_experts if fetch_cap is None else fetch_cap
    else:
        cap = ps.ring_cap if fetch_cap is None else min(fetch_cap, ps.ring_cap)
    num_slots = ps.plan.cache_size
    block_e = triton.next_power_of_2(cache.num_experts)
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    num_warps = 8 if chunk >= 4096 else 4
    _ensure_experts_hybrid_low_ram_kernel[(1,)](
        expert_ids,
        cache.slot_for_id.view(-1),
        lr.dram_slot_for_id.view(-1),
        id_of_slot,
        usage,
        cache.step,
        cache.active_mask,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.num_missing_full,
        cache.expert_recency,
        weights,
        routes.cpu_ids,
        routes.gpu_w,
        ps.vram_free_ring,
        ps.vram_ring_head,
        ps.dram_free_ring,
        ps.dram_ring_head,
        ps.dtoh_vram_slots,
        ps.dtoh_dram_slots,
        ps.num_dtoh,
        *(cache.hybrid_stats if cache.collect_stats else (expert_ids,) * 2),
        lr.stat_evictions,
        layer_id,
        expert_ids.numel(),
        int(max_fetch),
        int(frac_q16),
        int(cap),
        cache.num_experts,
        num_slots,
        ps.stage_slots,
        ps.ring_cap,
        _HYBRID_FETCH_SEED,
        BLOCK_E=block_e,
        CHUNK=chunk,
        SMALL=num_slots <= chunk,
        BY_RECENCY=_HYBRID_FETCH_BY_RECENCY,
        ROUND=_HYBRID_FETCH_ROUND,
        CLAMP=clamp,
        STATS=cache.collect_stats,
        num_warps=num_warps,
    )
    return routes


def prefill_partition_low_ram(cache, layer_id: int) -> None:
    lr = cache.low_ram
    ps = lr.pools[cache.pool_of_layer[layer_id]]
    num_experts = cache.num_experts
    _prefill_partition_low_ram_kernel[(1,)](
        cache.slot_for_id[layer_id],
        lr.dram_slot_for_id[layer_id],
        lr.prefill_vram_dst,
        lr.prefill_vram_src,
        lr.prefill_vram_num,
        lr.prefill_dram_dst,
        lr.prefill_dram_src,
        lr.prefill_dram_num,
        ps.stage_slots,
        num_experts,
        BLOCK=triton.next_power_of_2(num_experts),
    )


def reset_low_ram_cache(cache) -> None:
    lr = cache.low_ram
    block = 256
    for p, ps in enumerate(lr.pools):
        pool_sz = ps.plan.cache_size
        grid = (triton.cdiv(max(pool_sz, cache.num_experts), block),)
        _reset_low_ram_cache_kernel[grid](
            cache.slot_for_id.view(-1),
            cache._pool_id_of_slot[p],
            cache._pool_usage[p],
            cache.step,
            cache.active_mask,
            cache.num_indices,
            ps.num_dtoh,
            ps.stage_slots,
            pool_sz,
            cache.num_experts,
            BLOCK=block,
        )
