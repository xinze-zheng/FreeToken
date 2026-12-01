# Design: Per-Pool `--moe-low-ram` for GGUF and Mixed-Format Checkpoints

> Status: Proposed design for review and implementation. Builds on `docs/low-ram-expert-cache.md` (single-pool `--moe-low-ram`) and FreeToken's per-format slot pools (PR #690 / #700).

## 1. Motivation & Scope

Today `--moe-low-ram` supports all single-format safetensors MoE checkpoints (`bf16`, `fp8_block`, `mxfp8`, `nvfp4`, `mxfp4`, `ds_fp4`) across 1 and `N` GPUs, but rejects:

1. **GGUF checkpoints** (`QuantKind.GGUF`), which are heavily used on RAM-constrained 1-GPU local hosts (community `Q4_K_M`, `Q3_K_M`, `IQ4_XS`, etc.).
2. **Mixed-format safetensors checkpoints** (`layer_methods is not None`, e.g. `modelopt_mixed`).

Both share the exact same root cause: different MoE layers have **different quant types and row byte sizes**, whereas current `LowRamDramState` assumes one uniform VRAM pool (`pool_sizes=[C]`, `_raw_banks=False`) and one uniform `[D_total, ...]` DRAM bank across all layers.

**Goal:** Lift `LowRamDramState` from 1 global pool to `P` per-format pools riding directly on `OffloadMoeCache`'s existing multi-pool byte-slab architecture, plus add a metadata-first streaming GGUF loader.

**Non-goals:**
- Multi-GPU `--tp N` for GGUF (baseline `GgmlMoEKernel` sets `tp_ok=False` / `piece_axes=None` because ggml super-blocks are not sliceable along `I`).
- Touching any non-GGUF model directory under `python/freetoken/models/`.

---

## 2. Design Synthesis (FreeToken PR #700 + Strata's Size-Class Rings)

FreeToken's PR #700 (`moe/pool_policy.py` + `moe/offload_cache.py`) already solved heterogeneous VRAM layout:
- `group_layers("unified", ...)` groups layers with identical `(dtype, row shape, quant tag)` into `P` pools (1 for uniform GGUF, ~2–4 for `Q4_K_M`, ~7–9 for dynamic `IQ3_S` / `IQ3_XXS`).
- When `_raw_banks=True` (multiple layouts or any `mmq_tail_bytes` padding), each bank role (`gate_up`, `down`, optional `global`, `gate_up_bias`, `down_bias`) is allocated as a single flat `uint8` GPU byte slab sliced at `_pool_offsets[k][p]` with per-layout `_row_bytes[g][k]` and zeroed `_pad_bytes[g][k]`.
- Prefill staging overlays the front of each slab (`[0, n_buf * _stage_bytes[k])`, with widest-slot pools placed first). `OffloadMoeCache._slice_pools()` **already computes `_pool_stable_from[p]`** — the exact local slot index in pool `p` at or above which prefill staging never overwrites bytes.

Combining this with Strata's per-size-class spare ring insight (`ExchangeStorage::initialize_sized`):

```
VRAM bank slab (uint8, one per bank role: gate_up, down, ...)
|--- prefill stage (1x or 2x widest layer) ---|
[ Pool 0 (widest, e.g. Q6_K) | pad ][ Pool 1 (e.g. Q4_K) | pad ][ Pool 2 ... | pad ]
|<-- volatile -->|<-- exclusive --->|<------- 100% exclusive ------->|<-- exclusive ->|
   [0, S_0)         [S_0, C_0)            [0, C_1) (S_1 == 0!)          (S_2 == 0!)
                         ↕                      ↕                            ↕
                 DRAM Pool 0 [D_0]      DRAM Pool 1 [D_1]            DRAM Pool 2 [D_2]
                 + rings_0 (K_0)        + rings_1 (K_1)              + rings_2 (K_2)
```

### Why this fits cleanly

1. **Global staging paid only once:** Trailing pools past the prefill staging window have `S_p == 0`, so nearly 100% of their VRAM slots become exclusive (saving more RAM than reserving staging per pool).
2. **Dynamic cross-layer LRU preserved within each format class:** Unlike Strata's same-layer-only swaps, all layers sharing a quant layout still dynamically share one LRU pool and one unified DRAM bank, while `K_p` spare swap slots stay tiny (`~6–16` per format pool instead of `swaps * sum(sizes)`).
3. **Zero wasted padding across quant types:** Each pool `p` stores rows at its exact `_row_bytes[g][k]`, never padding `Q4_K` slots up to `Q6_K`.
4. **Unlocks mixed-format safetensors for free:** Any checkpoint with `len(pool_sizes) > 1` uses the exact same multi-pool code path.

---

## 3. Exact Invariants and Edge Cases

For each pool `p in 0..P-1` owning layer subset `L_p` (`|L_p| * E` total experts), VRAM slot count `C_p = pool_sizes[p]`, and layout index `g = _pool_layout(p)`:

### 3.1 Per-Pool Volatile Boundary `S_p`
- Let `n_stage = 2 if prefill_overlap else 1`.
- Compute `S_p` from the slab byte overlap with `[0, n_stage * _stage_bytes[k])`:
  ```python
  S_p = max(
      (min(max(ceil_div(n_stage * stage[k] - offsets[k][p], rows[k][p]), 0), C_p)
       for k in range(num_banks) if rows[k][p] > 0),
      default=0,
  )
  ```
  (Note: `OffloadMoeCache._slice_pools` currently hardcodes `2 * stage[k]` in `_pool_stable_from`; factor `n_stage = 2 if self.prefill_overlap else 1` so disabling prefill overlap on tight VRAM reclaims an extra `E` exclusive slots in leading pools.)

### 3.2 Per-Pool Exclusive Partition & Degenerate Pool Fallback
- `exclusive_p = C_p - S_p`.
- **Normal exclusive pool (`exclusive_p >= 2`):**
  - Choose `ring_cap_p = K_p` (see 3.3 below), `vram_res_p = min(exclusive_p - K_p, |L_p| * E)`, `dram_res_p = |L_p| * E - vram_res_p`, `dram_total_p = dram_res_p + K_p`.
  - Exact bijection for every `l in L_p, e in [0, E)`:
    ```
    (slot_for_id[l, e] >= S_p)  XOR  (dram_slot_for_id[l, e] >= 0)
    ```
    where `slot_for_id[l, e]` is **pool-local** in `[0, C_p)` (already `OffloadMoeCache`'s contract) and `dram_slot_for_id[l, e]` is **pool-local** in `[0, dram_total_p)`.
- **Swallowed / tight leading pool (`exclusive_p < 2`):**
  - A small leading pool (e.g., 2 `Q6_K` layers whose `C_p <= S_p`) degrades cleanly to **inclusive mode**:
    `S_p = C_p`, `vram_res_p = 0`, `ring_cap_p = 0`, `dram_total_p = |L_p| * E`.
  - All slots in pool `p` are volatile/clean (`victim < S_p` always), `dtoh_count == 0` always, and no special kernel branch is needed!
  - Require at least one pool across the model to have `vram_res_p > 0` (otherwise raise the same actionable error as single-pool when VRAM is too small for any exclusive slots).

### 3.3 Bounded Ring Safety for Any `S_p` (Zero, Partial, or Full)
In single-pool mode (`S >= E`), if a decode step hits more misses than `ring_cap`, the ensure kernel falls back to picking a non-active volatile victim in `[0, S)`. In multi-pool slabs, a pool can have `S_p == 0` (trailing pool) OR `0 < S_p < M` (partially overlapped by prefill staging), where `M = min(E, max_decode_tokens * top_k)`:

- **`hybrid` mode:** For exclusive pools (`ring_cap_p > 0`), `num_fetch <= fetch_cap <= ring_cap_p` guarantees volatile fallback is never triggered, so compact `ring_cap_p = max(top_k, 4)` (capped by `exclusive_p - 1`) is safe even when `S_p == 0`. For inclusive fallback pools (`ring_cap_p == 0`), all slots are clean/volatile so `fetch_cap` is NOT clamped to `0`.
- **`offload` mode:** Let active experts in one step split into `H_vol` hits in `[0, S_p)`, `H_ex` hits in `[S_p, C_p)`, and `Miss` misses (`H_vol + H_ex + Miss <= M`). Available non-active volatile slots are `S_p - H_vol`, which cover excess misses `Miss - ring_cap_p` iff:
  ```python
  S_p + ring_cap_p >= min(E, max_decode_tokens * top_k)
  ```
  - Therefore `min_ring_safe = max(1, M - S_p)`. If `exclusive_p <= min_ring_safe`, pool `p` degrades cleanly to inclusive fallback (`S_p = C_p, vram_res_p = 0, ring_cap_p = 0`).
  - Inside the Triton ensure kernels, guard `can_ex = (ring_cap > 0) & (dtoh_count < ring_cap)` and `safe_cap = tl.maximum(ring_cap, 1)` before modulo so inclusive fallback pools (`ring_cap == 0`) never execute `% 0`.
- **Prefill overlap auto-disable & invalidation assertion:**
  - Drop `prefill_overlap` from `n_stage=2` to `n_stage=1` when keeping 2 staging buffers leaves total exclusive VRAM bytes across all pools below one staging layer (`sum((C_p - S2_p) * slot_bytes_p) < sum(stage_bytes)`), generalizing single-pool `cache_size < 3 * E`.
  - Assert at `set_low_ram_sources` init that every `(pool, local_slot)` covered by `self._inval[b]` (`b < n_stage`) satisfies `local_slot < S_p`, guaranteeing prefill invalidation can never clobber an exclusive VRAM slot.
  - Reject `--moe-cache-scope per-layer` under `--moe-low-ram` (already enforced in `_adjust_config`).

### 3.4 MMQ Tail Padding and Raw Byte Slabs
- **GPU VRAM slab:** Allocated as flat `uint8` with `_bank_bytes(k, pool_sizes)`, zero-initialized (so every pool's trailing `_pad_bytes[g][k]` is zeroed). Prefill `_stage_tails[g][b]` continues to be zeroed by `OffloadMoeCache`.
- **Unified DRAM banks (per pool `p`):** Allocated as standard unpadded `HostBank((dram_total_p, *row_shape), dtype)` (matching `load_gguf_expert_banks`—only GPU MMQ tiles read past the last row; `ggml-cpu` never reads tail bytes, and unpadded shapes keep `CpuMoeExecutor._resolve_gguf_banks` checks intact). Filter out zero-byte placeholder roles (`row_bytes == 0`) when building per-pool device pointer tables.
- **Alignment:** `fast_index_copy_multi_jit` requires 16-byte alignment for active banks' base pointers and row byte strides. Any pool failing 16-byte alignment falls back to per-bank `fast_index_copy_jit`.

---

## 4. Component-by-Component Implementation Plan

### 4.1 `python/freetoken/moe/low_ram.py`
1. Introduce `LowRamPoolPlan` (per-pool geometry: `pool_id`, `layers: tuple[int, ...]`, `cache_size`, `stage_slots`, `ring_cap`, `vram_resident`, `dram_resident`, `dram_total`, `vram_per_layer: dict[int, int]`, `vram_layer_base: dict[int, int]`, `dram_layer_base: dict[int, int]`) and `LowRamPlan` holding `pools: tuple[LowRamPoolPlan, ...]` (preserving single-pool properties when `len(pools) == 1` for backwards compatibility with existing callers/tests).
2. Add `plan_low_ram_pools(...)` taking `pool_groups`, `pool_sizes`, `pool_stable_from`, `num_experts`, `top_k`, `max_decode_tokens`, `decode_target`, `prefill_overlap`, `spare_override`.
3. Introduce `LowRamPoolState` inside `LowRamDramState`:
   - `LowRamDramState.pools: list[LowRamPoolState]`, where each pool `p` owns:
     - `plan: LowRamPoolPlan`
     - `dram_tensors: list[torch.Tensor]` (ordered by `cache.bank_schema`)
     - `vram_dev_ptrs`, `dram_dev_ptrs`, `feat_bytes`, `stage_dev_ptrs[0..1]` (precomputed device pointer tables pointing to `cache.banks[k][1].data_ptr() + cache._pool_offsets[k][p]`, `device_ptr(dram_p[k])`, `cache._row_bytes[g][k]`, and `cache.banks[k][1].data_ptr() + b * cache._stage_bytes[k]`)
     - `vram_free_ring`, `vram_ring_head`, `dram_free_ring`, `dram_ring_head`
     - `dtoh_vram_slots`, `dtoh_dram_slots`, `num_dtoh` (or shared scratch sized to `max(ring_cap_p)`, plus `_pending_pool_id: int` recorded by `ensure_experts` for `launch_evict`)
   - `dram_slot_for_id: torch.Tensor` stays one `[L, E]` int32 tensor (storing pool-local DRAM slot id or `-1`).
   - `verify_invariants(cache)` iterates over `p, ps in enumerate(self.pools)` and checks exact bijection + disjoint free rings per pool using `cache._pool_id_of_slot[p]` and `cache._pool_usage[p]`.

### 4.2 `python/freetoken/moe/low_ram_kernels.py`
Minimal mechanical updates — **core Triton kernel algorithms stay unchanged**:
- `ensure_experts_low_ram(cache, layer_id, expert_ids)` and `ensure_experts_hybrid_low_ram(...)`:
  - Look up `p = cache.pool_of_layer[layer_id]`, `ps = cache.low_ram.pools[p]`, `id_of_slot, usage = cache.pool_state(layer_id)`.
  - If `ps.plan.ring_cap == 0` (inclusive fallback pool): simply pass `stage_slots = ps.plan.cache_size` and dummy 1-element ring tensors (never indexed since `victim < stage_slots` always, `dtoh_count == 0`).
  - Record `cache.low_ram._pending_pool = p`.
- `prefill_partition_low_ram(cache, layer_id)`:
  - Uses `threshold = cache.low_ram.pools[cache.pool_of_layer[layer_id]].stage_slots`.
- `reset_low_ram_cache(cache)`:
  - Loops over `p, ps in enumerate(cache.low_ram.pools)`, resetting volatile `[0, ps.stage_slots)` in `cache._pool_id_of_slot[p]` / `cache._pool_usage[p]` and preserving exclusive `[ps.stage_slots, ps.cache_size)`.

### 4.3 `python/freetoken/moe/offload_cache.py`
- Allow `set_low_ram_sources` to accept multi-pool `LowRamLoadResult` with `_raw_banks=True`, `layer_tags`, and `row_tail_bytes`:
  - Re-use `set_bank_sources`'s layout discovery (`self.layouts`, `self.layer_layout`, `self._pad_bytes`, `self._raw_banks`, `self._row_bytes`, `self._stage_bytes`, `self._slice_pools()`) rather than duplicating it.
  - Note: GPU `bank_caches` are allocated *before* streaming weights into VRAM, so either allocate `OffloadMoeCache`'s GPU slabs first and pass `pool_bank_views` into the streaming loader, OR let the loader allocate the `uint8` slabs using a shared layout helper and hand them to `set_low_ram_sources`. Passing pre-allocated `bank_caches` (or having `OffloadMoeCache.alloc_low_ram_vram()` allocate them right after planning) avoids any duplication of `_bank_bytes` / `_pool_offsets` math!
- In `_copy_missing_low_ram(layer_id)` and `_copy_prefill_low_ram(layer_id, buffer_id)`:
  - Look up `ps = lr.pools[self.pool_of_layer[layer_id]]` and dispatch `fast_index_copy_multi_jit` using `ps.vram_dev_ptrs`, `ps.dram_dev_ptrs`, `ps.stage_dev_ptrs[buffer_id]`, `ps.feat_bytes`.
  - When `self._raw_banks`, ensure prefill `_stage_tails[self.layer_layout[layer_id]][buffer_id]` are zeroed after invalidation (matching standard `OffloadMoeCache`).
  - Skip `launch_evict` when `ps.plan.ring_cap == 0`.
- Update `_slice_pools()` so `_pool_stable_from` uses `(2 if self.prefill_overlap else 1) * stage[k]` (or expose `_pool_stable_from_for(n_stage)` so standard `hit_d2d` behavior stays untouched).

### 4.4 `python/freetoken/models/gguf/experts.py`
Add two small helpers alongside `load_gguf_expert_banks`:

1. `inspect_gguf_expert_meta(model_path, num_layers, *, first_layer=0)`:
   - Reads **only** `gguf_tensor_index(model_path)` (zero tensor bytes read).
   - Returns `(quant_format, meta_sources, layer_tags, row_tail_bytes)` with zero-byte `device="meta"` tensors matching the exact shapes and dtypes `load_gguf_expert_banks` would allocate.
   - This lets `Engine._init_low_ram_offload_moe_cache` run `layer_slot_bytes`, `group_layers`, `stage_floor`, `_resolve_auto_moe_cache_size`, `split_slots`, and `plan_low_ram_pools` **before allocating a single byte of DRAM or VRAM**.
2. `load_low_ram_gguf_expert_banks(model_path, *, first_layer=0, plan, vram_pool_views, dummy=False)`:
   - Allocates one unpadded unified `HostBank` per `(pool, role)` of shape `(ps.dram_total, *row_shape)` and pins after all layers fill.
   - Iterates `layer = 0..L-1`:
     - Looks up `p = pool_of_layer[layer]`, `v_cnt = ps.vram_per_layer[layer]`, `v_base = ps.vram_layer_base[layer]`, `d_base = ps.dram_layer_base[layer]`.
     - Copies `[:v_cnt]` directly into `vram_pool_views[p][role][v_base : v_base + v_cnt]` (via a small reusable staging tensor if needed so non-contiguous `gate` + `up` pack cleanly before H2D).
     - Copies `[v_cnt:]` directly into `dram_banks[p][role][d_base : d_base + (E - v_cnt)]`.
     - Copies `global` scales and `gate_up_bias` / `down_bias` identically for `[:v_cnt]` -> VRAM and `[v_cnt:]` -> DRAM.
     - Calls `_drop_page_cache(info)` immediately after each layer so OS page cache stays bounded.
   - Calls `_reader.cache_clear()` + `gc.collect()` after loading finishes so cached GGUF `np.memmap` PTEs do not remain charged to process `VmRSS`.
   - Returns `(ExpertBanks, LowRamLoadResult)` where `ExpertBanks.sources[role][l]` points to `dram_banks[pool_of_layer[l]][role]`.

### 4.5 `python/freetoken/moe/cpu_executor.py`
- In `CpuMoeExecutor.__init__`:
  - `cache.bank_sources[role][l]` already points to pool `p`'s unified DRAM bank for layer `l`.
  - Pass `num_experts = max(ps.plan.dram_total for ps in cache.low_ram.pools)` to `_cpu_moe.CpuMoeExecutor` (**zero C++ edits needed** — `cpu_moe_ext.cpp` uses `num_experts` only for `expert_slot` sizing and bounds check, and each layer's pointer table indexes into its own pool's DRAM bank!).
  - In `_probe_graph_io`, pick valid row indices per layer using `min(ps.plan.dram_total for ps in cache.low_ram.pools)` (or `pool_dram_total[layer]`) so probing stays strictly in-bounds across pools of different sizes.

### 4.6 `python/freetoken/engine/engine.py`
In `_init_low_ram_offload_moe_cache`:
- Remove the `QuantKind.GGUF` and `layer_methods is not None` rejections (still reject `self.split_experts is not None` for GGUF / mixed formats, which `SplitExperts.place` already rejects).
- Build `(meta_sources, layer_tags, row_tail_bytes)` from:
  - `inspect_gguf_expert_meta(...)` for `QuantKind.GGUF`,
  - `[m.layout() for m in layer_methods]` for mixed-format safetensors, or
  - `method.layout()` for single-format safetensors.
- Reuse the exact same `group_layers`, `make_pools`, `stage_floor`, `_resolve_auto_moe_cache_size`, and `split_slots` logic already used in `_init_offload_moe_cache`!
- Compute `plan = plan_low_ram_pools(...)` and log per-pool + aggregate DRAM savings.
- Check pin budget against the sum of reduced per-pool DRAM bytes.
- Stream weights into VRAM + reduced per-pool DRAM banks via the matching loader (GGUF streaming loader, mixed-format streaming loader, or existing single-format / `SplitExperts` loader).

---

## 5. Optional Follow-Up: FTW Checkpoints (Separate Small PR)

Supporting single-GPU FTW checkpoints under `--moe-low-ram` is orthogonal and small (~100 lines in `checkpoint/ftw.py` + `low_ram.py`):
- Inspect `FTWReader(path)` index metadata (zero bytes read) -> resolve `LowRamPlan` (single- or multi-pool).
- Reuse `load_ftw_banks_to_device`'s per-layer/flat aligned-window `O_DIRECT` reader: read `[:v_cnt]` of each layer through a small reusable transient buffer into VRAM, and read `[v_cnt:]` directly into the unified pinned DRAM bank(s).

---

## 6. Verification Plan

1. **Synthetic multi-pool unit tests** (extending `tests/moe/test_low_ram.py`):
   - Two-pool and three-pool heterogeneous `uint8` raw-bank caches with distinct `_row_bytes` AND non-zero `_pad_bytes` (simulating `Q6_K` + `Q4_K` + `Q3_K` GGUF, including a leading pool partially covered by staging `S_0 > 0`, a trailing pool with `S_1 == 0`, and a tight swallowed pool with `exclusive_p == 0` degrading to inclusive).
   - Verify exact decode + prefill output parity against standard multi-pool `OffloadMoeCache`, CUDA graph capture/replay, non-destructive `reset()`, and `verify_invariants()` across both `offload` and `hybrid` strategies.
2. **Real GGUF checkpoint test on `l48-1`**:
   - Serve a mixed-quant MoE GGUF (e.g., `Q4_K_M` or `IQ4_XS` of `gpt-oss-20b`, `Qwen3-30B-A3B`, or `DeepSeek-V4`) under both `--moe-strategy offload` and `--moe-strategy hybrid`, comparing baseline vs `--moe-low-ram` on greedy token parity, `VmRSS` / peak `VmHWM`, prefill latency, and decode tok/s.
3. **Regression suite**:
   - `tests/moe/test_low_ram.py`, `tests/moe/test_low_ram_multi_gpu.py`, `tests/moe/test_mixed_expert_formats.py`, `tests/moe/test_offload.py`, `tests/engine/`.
