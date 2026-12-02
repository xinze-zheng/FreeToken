# Design: Per-Pool `--moe-low-ram` for GGUF and Mixed-Format Checkpoints

> Status: Implemented and verified on `feat/low-ram-gguf`. Builds on `docs/low-ram-expert-cache.md` (single-pool `--moe-low-ram`) and FreeToken's per-format slot pools (PR #690 / #700).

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
2. `load_low_ram_gguf_expert_banks(model_path, num_layers, *, first_layer=0, plan, device, dummy=False)`:
   - Allocates one unpadded unified `HostBank` per `(pool, role)` of shape `(ps.dram_total, *row_shape)` and pins after all layers fill.
   - Streams routed-expert weights directly from the GGUF file via **`os.preadv` (fallback `os.pread`) in 64 MiB chunks** (`_pread_into` / `_pread_tensor`) rather than faulting `gguf_reader`'s `mmap` (`_expert_rows`):
     - Under Linux `mmap`, `posix_fadvise(POSIX_FADV_DONTNEED)` cannot evict pages still mapped in the process's VMA, which caused baseline `load_gguf_expert_banks` to accumulate `146–177 GiB` of file-backed `RssFile` on top of the `137–159 GiB` anonymous/shmem `HostBank`s (`VmHWM = 285.8 GiB` on DeepSeek-V4 GGUF and `341.4 GiB` on GLM-5.3 GGUF).
     - Direct `os.preadv` reads straight into `HostBank` slices (zero intermediate Python `bytes` copy for single-tensor `gate_up` and `down`, 64 MiB bounded staging for split `gate`/`up` or float-cast layers), followed by `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` per tensor, keeping `RssFile < 0.6 GiB` and loading faster than `mmap`.
   - Iterates `layer = 0..L-1`:
     - Looks up `p = pool_of_layer[layer]`, `v_cnt = ps.vram_per_layer[layer]`, `v_base = ps.vram_layer_base[layer]`, `d_base = ps.dram_layer_base[layer]`.
     - Reads `[:v_cnt]` via `_pread_tensor` and copies directly into `vram_pool_views[p][role][v_base : v_base + v_cnt]`.
     - Reads `[v_cnt:]` directly into `dram_banks[p][role][d_base : d_base + (E - v_cnt)]` (zero-copy `os.preadv` when contiguous + dtype-matched; 64 MiB chunked `_pread_tensor` otherwise).
     - Copies `global` scales and `gate_up_bias` / `down_bias` identically for `[:v_cnt]` -> VRAM and `[v_cnt:]` -> DRAM.
   - Calls `_reader.cache_clear()` + `gc.collect()` after loading finishes so dense-weight `np.memmap` PTEs from `_load_weights` are also released from process `VmRSS`.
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

### 4.7 Companion Fix: Column-Blocked `df11_compress` (`python/freetoken/kernel/triton/df11.py`)
Serving `glm53-nvfp4.gguf` (`16.68 GiB` BF16/F32 dense weights + `159.47 GiB` NVFP4 experts) on a single 23 GiB L4 requires `--online-quant df11 --embed-weights host --online-quant-modules model.language_model.layers.*` so dense weights fit in `~11.3 GiB` VRAM and leave room for the MoE staging + exclusive cache. Previously, `df11_compress` allocated ~13 full-size `int64` intermediates simultaneously, spiking VRAM by `~10.8 GiB` on GLM-5.3's widest fused KDA `in_proj` (`(24896, 4096)`, `194.5 MiB` BF16) and OOMing a 23 GiB L4 during `finalize_quant`. Column-blocking `df11_compress` (`col_block=16384`, mirroring `df11_compress_rows`) produces bit-for-bit identical DF11 bundles while cutting peak compression VRAM on `(24896, 4096)` from `~10.8 GiB` to **`1.02 GiB`**.

### 4.8 Companion Fix: Per-Pool 32-Bit Block `slot_limit` for `GgmlMoEKernel`
`ggml_ops.cu:check_block_offsets` rejects any packed ggml bank spanning more than `INT32_MAX` (`2,147,483,647`) quant blocks because MMQ / MMVQ index weight blocks with signed 32-bit offsets. On 96 GiB GPUs, `--moe-cache-auto` on uniform small-block GGUFs such as `DeepSeek-V4-Flash-0731-MXFP4_MOE.gguf` (`QK_MXFP4 = 32`, `4096x4096` `gate_up` = `524,288` blocks/slot) previously resolved `moe_cache_size = 5,844` (`3.06B` blocks > `INT32_MAX`) and crashed during CUDA graph capture in both baseline and `--moe-low-ram`. Adding `max_slots_32bit` (`ggml_types.py`) + `GgmlMoEKernel.slot_limit` (`moe/gguf.py`) and wiring per-pool slot caps through `make_pools`, `Engine._pool_slot_limits`, and `OffloadMoeCache.validate_rebuild` automatically clamps single-pool `MXFP4` caches to `4,095` slots (giving the remaining ~23 GiB VRAM to KV cache) without over-clamping wider-block (`QK_K = 256`, `32,767`-slot) pools in mixed-quant GGUFs.

---

## 5. Optional Follow-Up: FTW Checkpoints (Separate Small PR)

Supporting single-GPU FTW checkpoints under `--moe-low-ram` is orthogonal and small (~100 lines in `checkpoint/ftw.py` + `low_ram.py`):
- Inspect `FTWReader(path)` index metadata (zero bytes read) -> resolve `LowRamPlan` (single- or multi-pool).
- Reuse `load_ftw_banks_to_device`'s per-layer/flat aligned-window `O_DIRECT` reader: read `[:v_cnt]` of each layer through a small reusable transient buffer into VRAM, and read `[v_cnt:]` directly into the unified pinned DRAM bank(s).

---

## 6. Verification & Real-Hardware Benchmarks (`l48-1`)

### 6.1 Unit & Regression Suite (`l48-1`, `CUDA_VISIBLE_DEVICES=1,2`)
- **`155 passed, 0 failed, 0 errors`** (`47 skipped` for missing local HF checkpoints) across:
  - `tests/moe/test_low_ram.py` (including `test_plan_low_ram_pools_geometry_and_safety`, `test_low_ram_multi_pool_raw_banks_byte_integrity` covering 3-pool swallowed + overlapped + trailing `S_2 == 0` with non-zero MMQ tail pads across offload & hybrid and `prefill_overlap` False/True, `test_low_ram_gguf_multi_pool_pread_loader` testing real-file 3-pool `Q4_K`/`NVFP4` + `Q8_0` fused + `F16` float-cast GGUF loading via `os.preadv` with zero weight `mmap` touches in both `gguf` and `gguf_scaled` modes, and `test_ggml_slot_limit_and_per_pool_caps`).
  - `tests/kernels/test_df11.py` (CPU + CUDA bit-exact parity of column-blocked `df11_compress`).
  - `tests/moe/test_low_ram_multi_gpu.py` (12/12 TP=2 offload/hybrid, rank/numa, FP4/NVFP4), `tests/moe/test_mixed_expert_formats.py`, `tests/moe/test_offload.py`, `tests/engine/test_cache_budget.py`, `tests/engine/test_moe_cpu_layers.py`, `tests/models/test_quant_config.py`.

### 6.2 DeepSeek-V4-Flash GGUF (`dsv4-0731-mxfp4.gguf`, 1x 23 GiB L4, 48-core CPU)
- **Model:** 156 GB file, 43 MoE layers (`blk.0..42`), `E=256` `MXFP4` experts/layer (`11,008` total, `137.06 GiB` full banks), `fmt=gguf`, `top_k=6`, `moe_cache_auto` -> `cache_size=601` (`stage=256`, `prefill_overlap=False` under low-ram).
- **Prompt:** 31-token prompt, `temperature=0.0`, 64-token decode (`CUDA graph bs=1`).

| Config | DRAM slots | Expert DRAM | `VmHWM` | `VmRSS` | Prefill (ms) | Decode (tok/s) | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 11,008 | 137.06 GiB | 285.76 GiB | 285.57 GiB | 3,382.8 | 4.82 | 0.000 | reference |
| `offload` `--moe-low-ram` | 10,687 | 133.07 GiB (-3.99 GiB) | **144.35 GiB** (-141.4 GiB) | **135.99 GiB** (-149.6 GiB) | 3,356.1 | 4.51 (-6.4%) | 1.698 | **32/32 exact** |
| `hybrid` baseline (47c CPU) | 11,008 | 137.06 GiB | 285.74 GiB | 285.54 GiB | 3,359.3 | 9.19 | 0.000 | 10/32 vs offload (CPU/GPU tie) |
| `hybrid` `--moe-low-ram` (47c CPU) | 10,675 | 132.92 GiB (-4.15 GiB) | **144.21 GiB** (-141.5 GiB) | **135.88 GiB** (-149.7 GiB) | 3,260.3 | 8.38 (-8.8%) | 0.540 | **32/32 vs offload** (10/32 vs hyb base) |

### 6.3 GLM-5.3-Flash GGUF (`glm53-nvfp4.gguf`, 1x 23 GiB L4, 48-core CPU)
- **Model:** 189 GB file, 42 MoE layers (`blk.3..44`, `first_layer=3`), `E=288` `NVFP4` experts/layer + per-expert `.scale` (`12,096` total, `159.47 GiB` full banks), `fmt=gguf_scaled`, `top_k=8`.
- **Flags (both baseline & low-ram):** `--online-quant df11 --embed-weights host --online-quant-modules model.language_model.layers.* --no-moe-prefill-overlap`, `moe_cache_auto` -> `cache_size=481` (`stage=288`, `num_pages=137`).

| Config | DRAM slots | `RssShmem` (HostBanks+Embed) | `RssFile` | `VmHWM` | `VmRSS` | Prefill (ms) | Decode (tok/s) | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 12,096 | 160.67 GiB | 176.84 GiB | 341.38 GiB | 341.38 GiB | 15,066.0 | 2.09 | 0.000 | reference |
| `offload` `--moe-low-ram` | 11,935 | **158.54 GiB** (-2.13 GiB) | **0.58 GiB** | **179.57 GiB** (-161.8 GiB) | **162.99 GiB** (-178.4 GiB) | 14,669.0 | 2.03 (-2.9%) | 2.069 | **32/32 exact** |
| `hybrid` baseline (47c CPU) | 12,096 | 160.67 GiB | 176.84 GiB | 341.42 GiB | 341.39 GiB | 14,394.7 | 3.80 | 0.000 | reference |
| `hybrid` `--moe-low-ram` (47c CPU) | 11,919 | **158.33 GiB** (-2.34 GiB) | **0.58 GiB** | **179.36 GiB** (-162.1 GiB) | **162.78 GiB** (-178.6 GiB) | 16,465.8* | 2.64* | 0.354 | **32/32 exact** |

*Notes:*
- On both models, `verify_invariants(cache)` passed after prefill + 64-token decode on every `--moe-low-ram` run, and `RssShmem` reduction (`-2.13 GiB` offload, `-2.34 GiB` hybrid on GLM-5.3) matches the planned exclusive-VRAM expert DRAM savings (`-2.12 GiB` / `-2.33 GiB`) to `0.01 GiB`. Larger-VRAM GPUs (e.g., 48–96 GiB) scale the exclusive VRAM savings linearly with `cache_size - stage_slots`.
- With `os.preadv`, `glm53_gguf_hyb_lr` loaded in `222.8 s` vs `245.4 s` baseline (`-9.2%` faster load) while eliminating `176.3 GiB` of file-backed `mmap` `RssFile`.
- On `glm53_gguf_hyb_lr`, both prefill (`16.47 s` vs `14.39 s`, `+14.4%`) and 47-core hybrid decode (`2.64` vs `3.80 tok/s`) were slower than `glm53_gguf_hyb_base` despite fewer misses (`5.12` vs `5.22`) and minimal evictions (`0.354`/layer); single-GPU `HostBank` does not call `mbind`, so unpinned first-touch allocation on dual-socket `l48-1` (212 GiB/NUMA node) after the prior baseline run's 177 GiB page cache can spill part of the 157 GiB bank across NUMA nodes.

### 6.4 Qwen3.5-35B-A3B GGUF (`Qwen3.5-35B-A3B-Q4_K_M.gguf`, 1x 23 GiB L4, 48-core CPU)
- **Model:** 21.0 GiB file, `arch=qwen35moe`, 40 MoE layers, `E=256` `Q4_K`/`Q5_K` experts/layer (`10,240` total, `18.12 GiB` full banks), `top_k=8`, `moe_cache_auto` -> `cache_size=9,190` (`stage=512`, `exclusive=8,662`/`8,670`, `prefill_overlap=True`).

| Config | DRAM slots | `RssShmem` | `RssFile` | `VmHWM` | `VmRSS` | Prefill (ms) | Total 65-tok (s) | Decode (tok/s) | Hit % | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 10,240 | 18.16 GiB | 21.06 GiB | 41.40 GiB | 41.39 GiB | 1,709.1 | 3.115 | 45.52 | 75.9% | 0.000 | reference |
| `offload` `--moe-low-ram` | 1,594 | **2.86 GiB** (-84.3%) | **0.57 GiB** | **8.02 GiB** | **5.78 GiB** | 1,132.5* | **1.397** (2.23x) | —* | **95.9%** | 0.122 | **32/32 exact** |
| `hybrid` baseline (47c CPU) | 10,240 | 18.16 GiB | 21.03 GiB | 41.39 GiB | 41.39 GiB | 1,740.9 | 4.195 | 26.08 | 42.3% | 0.000 | **32/32 exact** |
| `hybrid` `--moe-low-ram` (47c CPU) | 1,578 | **2.83 GiB** (-84.4%) | **0.57 GiB** | **7.95 GiB** | **5.69 GiB** | **480.6** (-72.4%) | **1.438** (2.92x) | **66.84** (+156%) | **95.3%** | 0.082 | **32/32 exact** |

*Note:* On `offload` `--moe-low-ram`, the prefill-only probe `pa` hit a cold Triton/MMQ prefill spike (`1,132.5 ms`) while the timed prompt `pb` prefilled in `~450 ms`, so subtracting `pf_ms` overstates decode tok/s; end-to-end 65-token latency (`1.397 s` vs `3.115 s`, **2.23x faster**) and VRAM hit rate (`95.9%` vs `75.9%`) reflect the actual speedup.

### 6.5 Gemma-4-26B-A4B 2-Pool GGUF (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, 1x 23 GiB L4, 48-core CPU)
- **Model:** 16.3 GiB file, `arch=gemma4`, fused `ffn_gate_up_exps`, 30 MoE layers, `E=128` (`3,840` total, `13.37 GiB` full banks), `top_k=8`, **2 pools** with non-zero MMQ tail pads: `p0` = 1L `Q4_K`/`Q8_0` (`tails=(144, 340)`), `p1` = 29L `Q4_K`/`Q5_1` (`tails=(144, 240)`).
- **Auto (`cache_size=3,840`, `pools=[128, 3712]`, `prefill_overlap=True`):** `p0` auto-degrades to inclusive fallback (`C=128 S=128 ex=0 K=0 D=128`); `p1` gets `3,514`/`3,522` exclusive VRAM slots.
- **Constrained (`--moe-cache-mem 7GB`, `cache_size=2,010`, `pools=[67, 1943]`, chat-templated English):** forces active 2-pool D2H eviction (`evict_pl=0.28`).

| Config | Pool budget | DRAM slots | `RssShmem` | `VmHWM` | `VmRSS` | Prefill (ms) | Decode (tok/s) | Hit % | Evict/layer | Greedy 32-tok parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` base (auto) | `[128, 3712]` | 3,840 | 13.38 GiB | 32.54 GiB | 32.53 GiB | 1,226.3 | 46.70 | 88.1% | 0.000 | reference |
| `offload` `--moe-low-ram` (auto) | `[128, 3712]` | 342 | **1.27 GiB** (-90.5%) | **6.40 GiB** | **4.61 GiB** | **281.9** (-77.0%) | 19.62* | **98.6%** | 0.000 | **32/32 exact** |
| `hybrid` base (auto, 47c) | `[128, 3712]` | 3,840 | 13.38 GiB | 32.54 GiB | 32.53 GiB | 1,234.3 | 41.36 | 45.0% | 0.000 | reference |
| `hybrid` `--moe-low-ram` (auto, 47c) | `[128, 3712]` | 326 | **1.22 GiB** (-90.9%) | **6.24 GiB** | **4.52 GiB** | **281.9** (-77.2%) | **57.44** (+38.9%) | **96.5%** | 0.000 | **32/32 exact** |
| `offload` base (`7GB`) | `[67, 1943]` | 3,840 | 13.38 GiB | 32.55 GiB | 32.53 GiB | 1,270.2 | 44.76 | 84.7% | 0.000 | reference |
| `offload` `--moe-low-ram` (`7GB`) | `[67, 1943]` | 2,197 | **7.69 GiB** (-42.5%) | **12.73 GiB** | **10.99 GiB** | **765.1** (-39.8%) | **44.71** (-0.1%) | **87.5%** | 0.284 | **32/32 exact** |
| `hybrid` base (`7GB`, 47c) | `[67, 1943]` | 3,840 | 13.38 GiB | 32.55 GiB | 32.53 GiB | 1,264.5 | 42.13 | 44.4% | 0.000 | reference |
| `hybrid` `--moe-low-ram` (`7GB`, 47c) | `[67, 1943]` | 2,181 | **7.64 GiB** (-42.9%) | **12.66 GiB** | **10.94 GiB** | **770.3** (-39.1%) | **44.94** (+6.7%) | **74.5%** | 0.282 | 18/32 (CPU/GPU tie) |

*Note:* In the untemplated auto run, `gemma-4-26B-A4B-it` entered a degenerate `-thought-` loop without its chat template; the constrained `7GB` sweep uses the chat template and validates steady-state 2-pool dynamic D2H eviction (`evict_pl=0.28`) with `-0.1%` offload / `+6.7%` hybrid decode speed.

---

## 7. Real-Hardware Benchmarks on 1x 96 GiB RTX PRO 6000 Blackwell

Evaluated across two 96 GiB RTX PRO 6000 host tiers:
- **`nvidia-pro6000`**: 1x 96 GiB RTX PRO 6000 Blackwell Max-Q, 16-core AMD Threadripper PRO 7955WX (15 pinned CPU MoE threads, 1 NUMA), 503 GiB RAM.
- **`wxz-pro6000x1-{0,1}`** (GCP `g4-standard-48` spot): 1x 96 GiB RTX PRO 6000 Blackwell Server, 24-core / 48-vCPU AMD EPYC 9B45 (23 pinned CPU MoE threads, 1 NUMA), **176 GiB RAM** (where baseline 146 GiB GGUF `VmHWM` hits `171.7 GiB`, right against the host RAM ceiling).

### 7.1 DeepSeek-V4-Flash Safetensors (`DeepSeek-V4-Flash-0731`, `ds_fp4`, 1x 96 GiB PRO 6000)
- **Model:** 43 MoE layers, `E=256` `ds_fp4` experts/layer (`11,008` total, `137.06 GiB` experts), `top_k=6`, `moe_cache_auto` -> `cache_size=5,854` (`stage=512`, `exclusive=5,330`/`5,336`, `prefill_overlap=True`).

| Host / Config | DRAM slots | `RssShmem` | `VmHWM` | `VmRSS` | Prefill (ms) | Decode (tok/s) | Hit % | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nvidia-pro6000` `offload` base | 11,008 | 137.08 GiB | 142.92 GiB | 139.55 GiB | 537.8 | 39.20 | 84.9% | 0.000 | reference |
| `nvidia-pro6000` `offload` `--moe-low-ram` | 5,690 | **70.87 GiB** (-48.3%) | **81.18 GiB** | **73.34 GiB** | **473.6** (-11.9%) | 33.88 (-13.6%) | 81.8% | 0.415 | **32/32 exact** |
| `nvidia-pro6000` `hybrid` base (15c) | 11,008 | 137.08 GiB | 142.92 GiB | 139.55 GiB | 552.1 | 39.20 | 86.0% | 0.000 | coherent |
| `nvidia-pro6000` `hybrid` `--moe-low-ram` (15c) | 5,678 | **70.72 GiB** (-48.4%) | **81.14 GiB** | **73.19 GiB** | **505.3** (-8.5%) | 31.64 (-19.3%) | 83.4% | 0.381 | coherent (CPU/GPU tie) |
| `wxz-pro6000x1-1` `offload` base (warm) | 11,008 | 137.08 GiB | 142.60 GiB | 139.43 GiB | 308.3 | 31.56 | 86.0% | 0.000 | reference |
| `wxz-pro6000x1-1` `offload` `--moe-low-ram` (warm) | 5,690 | **70.87 GiB** (-48.3%) | **77.79 GiB** | **73.17 GiB** | 414.5 | **31.84** (+0.9%) | **86.8%** | 0.393 | **32/32 exact** |
| `wxz-pro6000x1-1` `hybrid` base (23c) | 11,008 | 137.08 GiB | 142.59 GiB | 139.43 GiB | 556.6 | 35.64 | 86.0% | 0.000 | coherent |
| `wxz-pro6000x1-1` `hybrid` `--moe-low-ram` (23c) | 5,678 | **70.72 GiB** (-48.4%) | **77.72 GiB** | **73.07 GiB** | **513.6** (-7.7%) | 30.85 (-13.4%) | 83.4% | 0.381 | coherent (CPU/GPU tie) |

### 7.2 DeepSeek-V4-Flash GGUF (`DeepSeek-V4-Flash-0731-MXFP4_MOE.gguf`, 1x 96 GiB PRO 6000, 176 GiB RAM)
- **Model:** 145.6 GiB file (`wxz-pro6000x1-0`, 23c Zen4), 43 MoE layers, `E=256` `MXFP4` (`137.06 GiB` full banks), `top_k=6`. `GgmlMoEKernel.slot_limit` (§4.8) automatically clamps `moe_cache_auto` to `cache_size=4,095` (`stage=512`, `exclusive=3,571`/`3,577`, `prefill_overlap=True`, `num_pages=6,990` = 23.0 GiB KV cache).

| Config | DRAM slots | `RssShmem` | `RssFile` | `VmHWM` | `VmRSS` | Prefill (ms) | Decode (tok/s) | Hit % | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 11,008 | 137.08 GiB | 28.91 GiB | 171.75 GiB | 168.73 GiB | 266.7 | 30.20 | 84.8% | 0.000 | reference |
| `offload` `--moe-low-ram` | 7,449 | **92.77 GiB** (-32.3%) | **0.58 GiB** | **103.93 GiB** (-67.8 GiB) | **96.09 GiB** (-72.6 GiB) | 521.9 | 28.40 (-6.0%) | 79.0% | 0.544 | **32/32 exact** |
| `hybrid` baseline (23c CPU) | 11,008 | 137.08 GiB | 29.26 GiB | 171.67 GiB | 169.08 GiB | 286.8 | 32.43 | 85.3% | 0.000 | coherent |
| `hybrid` `--moe-low-ram` (23c CPU) | 7,437 | **92.62 GiB** (-32.4%) | **0.58 GiB** | **103.98 GiB** (-67.7 GiB) | **95.97 GiB** (-73.1 GiB) | 592.2 | 28.23 (-13.0%) | 73.8% | 0.597 | coherent (CPU/GPU tie) |

### 7.3 GLM-5.3-Flash Safetensors (`RedHatAI--GLM-5.3-Flash-NVFP4`, `nvfp4`, 1x 96 GiB PRO 6000)
- **Model:** `--text-model-only` on `nvidia-pro6000` (15c Threadripper, 503 GiB RAM), 42 MoE layers, `E=288` `NVFP4` (`12,096` total, `159.84 GiB` experts), `top_k=8`, `moe_cache_auto` -> `cache_size=5,011` (`stage=576`, `exclusive=4,419`/`4,427`, `prefill_overlap=True`).

| Config | DRAM slots | `RssShmem` | `VmHWM` | `VmRSS` | Prefill (ms) | Total 65-tok (s) | Decode (tok/s) | Hit % | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 12,096 | 159.86 GiB | 183.00 GiB | 162.23 GiB | 3,039.6 | 5.324 | 28.01 | 72.4% | 0.000 | reference |
| `offload` `--moe-low-ram` | 7,693 | **101.68 GiB** (-36.4%) | **126.24 GiB** (-56.8 GiB) | **104.06 GiB** (-58.2 GiB) | **2,266.7** (-25.4%) | **5.245** (-1.5%) | 21.49 (-23.3%) | **77.7%** | 0.979 | **32/32 exact** |
| `hybrid` baseline (15c) | 12,096 | 159.86 GiB | 183.00 GiB | 162.24 GiB | 3,049.2 | 6.377 | 19.23 | 33.3% | 0.000 | coherent |
| `hybrid` `--moe-low-ram` (15c) | 7,677 | **101.47 GiB** (-36.5%) | **132.85 GiB** (-50.2 GiB) | **103.85 GiB** (-58.4 GiB) | **2,260.0** (-25.9%) | **4.571** (-28.3%) | **27.69** (+44.0%) | **62.3%** | 0.799 | coherent (CPU/GPU tie) |

### 7.4 GLM-5.3-Flash 3-Pool 5-Shard Split GGUF (`GLM-5.3-Flash-UD-IQ4_XS`, 1x 96 GiB PRO 6000, 176 GiB RAM)
- **Model:** 146.06 GiB across 5 shards (`wxz-pro6000x1-1`, 23c Zen4, **176 GiB RAM**), 42 MoE layers, `E=288` (`12,096` total, `133.82 GiB` full banks), `top_k=8`, **3 pools**: `p0` = 1L `IQ4_XS`/`Q6_K` (`C=160 S=160 ex=0 K=0 D=288`), `p1` = 2L `IQ3_S`/`Q6_K` (`C=319 S=319 ex=0 K=0 D=576`), `p2` = 39L `IQ3_S`/`IQ4_XS` (`C=6,212 S=196 ex=6,000/6,008 K=16/8 D=5,248/5,232`), `prefill_overlap=True`.

| Config | DRAM slots | `RssShmem` | `RssFile` | `VmHWM` | `VmRSS` | Prefill (ms) | Total 65-tok (s) | Decode (tok/s) | Hit % | Evict/layer | Greedy 32-tok parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 12,096 | 133.84 GiB | 32.00 GiB | 171.64 GiB | 168.73 GiB | 2,590.0 | 4.773 | 29.32 | 66.6% | 0.000 | reference |
| `offload` `--moe-low-ram` | 6,112 | **68.83 GiB** (-48.6%) | **0.58 GiB** | **80.67 GiB** (-91.0 GiB) | **72.29 GiB** (-96.4 GiB) | **1,886.5** (-27.2%) | 4.949 (+3.7%) | 20.90 (-28.7%) | **76.2%** | 0.895 | **32/32 exact** |
| `hybrid` baseline (23c) | 12,096 | 133.84 GiB | 32.01 GiB | 171.54 GiB | 168.74 GiB | 2,584.8 | 4.514 | 33.18 | 31.2% | 0.000 | reference |
| `hybrid` `--moe-low-ram` (23c) | 6,096 | **68.66 GiB** (-48.7%) | **0.58 GiB** | **80.45 GiB** (-91.1 GiB) | **72.08 GiB** (-96.7 GiB) | **1,787.2** (-30.9%) | **3.448** (-23.6%) | **38.54** (+16.2%) | **68.7%** | 0.618 | **32/32 exact** |

*Key takeaways across 96 GiB RTX PRO 6000 evaluations:*
- **`verify_invariants(cache)` passed** after prefill + 64-token decode on every `--moe-low-ram` run across all 6 models (single-pool, 2-pool, and 3-pool; safetensors and GGUF; offload and hybrid), with **32/32 bit-exact greedy parity** on every offload pair (and 32/32 exact on hybrid for `Qwen3.5-35B-A3B`, `Gemma-4-26B-A4B` auto, `glm53-nvfp4.gguf`, and 3-pool `GLM-5.3-Flash-UD-IQ4_XS`).
- **Host RAM reduction scales directly with VRAM capacity:** on 96 GiB PRO 6000, `--moe-low-ram` cuts `RssShmem` by **`44.3–66.4 GiB`** (`-32%` to `-49%`) and total `VmHWM` on 146 GiB GGUFs from **`171.6–171.8 GiB`** (pegged against the 176 GiB spot VM limit) down to **`80.5–104.0 GiB`** (`-68` to `-91 GiB`).
- **Hybrid decode is frequently faster under `--moe-low-ram`** (`+156%` on `Qwen3.5-35B-A3B`, `+38.9%` / `+6.7%` on `Gemma-4-26B-A4B`, **`+44.0%`** on `GLM-5.3-Flash-NVFP4`, **`+16.2%`** on 3-pool `GLM-5.3-Flash-UD-IQ4_XS`), because protecting exclusive VRAM-resident experts across prefill keeps the VRAM cache hot (`62%–96%` hit rate vs `31%–45%` baseline) instead of forcing prefill to clobber decode slots.
- **Load-time trade-off on cloud block storage:** single-threaded `os.preadv` + `POSIX_FADV_DONTNEED` eliminates all `mmap` `RssFile` bloat (`0.58 GiB` vs `29–177 GiB`) and loads faster than `mmap` on local NVMe (`l48-1`), while reading cold at `~350–450 MB/s` (`302–431 s` vs `136–138 s` cached `mmap`) on GCP PD-SSD (`/mnt/models`). Parallelizing `load_low_ram_gguf_expert_banks` over layers with bounded concurrency is a straightforward future speedup.

![Multi-Pool Low-RAM Layout](assets/low-ram-multi-pool-layout.png)

![Host RAM Footprint](assets/low-ram-gguf-host-ram.png)

![Decode Throughput and Prefill Latency](assets/low-ram-gguf-perf.png)
