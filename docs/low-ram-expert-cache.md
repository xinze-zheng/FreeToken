# Low-RAM Exclusive DRAM+VRAM Expert Cache

Opt-in `--moe-low-ram` mode removes the hard requirement that all routed MoE experts fit in host DRAM simultaneously. Instead of keeping a permanent copy of every expert in DRAM while caching a subset in GPU VRAM, `--moe-low-ram` treats VRAM and DRAM as a **two-level exclusive cache**: each expert resides in either VRAM or DRAM (never duplicated in the steady resident region), so a model can be served whenever:

```
available DRAM + available VRAM > total routed expert weights (+ small staging/swap headroom)
```

## Design Philosophy

Following FreeToken's isolation principle:

- **Model directories (`python/freetoken/models/<family>/`) stay untouched and model-private.** Models continue to define their own routing, dense/shared compute, and parallel plans, delegating expert storage and movement to `OffloadMoELayer` and `OffloadMoeCache`.
- **All low-RAM storage, slot state, kernels, and DMA eviction live in shared components:**
  - `python/freetoken/moe/low_ram.py`: pure budget/placement planner (`LowRamPlan`), unified exclusive DRAM state (`LowRamDramState`), direct-to-VRAM+DRAM streaming loader (`build_low_ram_expert_banks`), and invariant checks.
  - `python/freetoken/moe/low_ram_kernels.py`: device-side Triton kernels for exclusive LRU ensure (offload + hybrid), prefill VRAM/DRAM partitioning, and non-destructive reset.
  - `python/freetoken/kernel/csrc/cpu_moe/low_ram_evict.{cpp,cu}`: asynchronous hardware DMA Copy Engine writeback (`DmaEvictor`) using `GpuSync` stream memory operations (0 SMs, CUDA-graph capturable, supports both contiguous 1D and 2D-strided multi-GPU `numa` scatter).
  - Thin integration seams in `moe/offload_cache.py`, `moe/cpu_executor.py`, `moe/split_experts.py`, `moe/shared_banks.py`, `layers/moe.py`, `engine/engine.py`, `engine/graph.py`, and `server/args.py`.

Because the component operates purely on canonical bank layouts (`QuantMethod.layout()`), it generalizes automatically across MoE architectures (`gpt-oss`, `DeepSeek-V4`, `DeepSeek-V4.1`, `GLM-5.3`, `Qwen3-MoE`, etc.) and single-layout quantization formats (`bf16`, `fp8_block`, `mxfp8`, `nvfp4`, `nvfp4_marlin`, `nvfp4_b12x`, `mxfp4_triton`, `ds_fp4`).

## Architecture and Invariants

### Memory Layout and Partition Invariant

For a model with `L` MoE layers, `E` experts per layer (`N = L * E` total experts), and `C = cache_size` GPU VRAM slots:

1. **Volatile / Prefill-Staging VRAM Region `[0, S_vram)`**:
   - `S_vram = 2 * E` when `prefill_overlap` is active, or `E` when disabled.
   - If `--moe-low-ram` is enabled and `C < 3 * E`, prefill overlap automatically disables (`S_vram = E`) so tight-VRAM GPUs retain more exclusive VRAM capacity.
   - During decode, slots `[0, S_vram)` still participate in LRU caching to preserve full decode hit rate, but experts placed here keep their copy in DRAM (inclusive / clean). Prefill invalidates `[0, S_vram)` with zero DtoH writebacks.
2. **Exclusive VRAM Region `[S_vram, C)`** (`C_ex = C - S_vram` slots):
   - Split into `C_res = C_ex - K_free` occupied exclusive slots and `K_free` free swap slots held in a fixed-size device circular buffer `vram_free_ring`.
   - Every expert resident in `[S_vram, C)` has `dram_slot_for_id[eid] == -1` (lives exclusively in VRAM).
   - Free ring slots carry `usage = +INF` and `id_of_slot = -1` so LRU victim selection never picks an in-flight or free slot.
3. **Unified Pinned DRAM Bank `[0, D_total)`**:
   - Instead of `L` fixed `[E, ...]` per-layer host tensors, low-RAM allocates one unified `[D_total, ...]` pinned host bank per bank role, where `D_res = N - C_res` and `D_total = D_res + K_free`.
   - Any expert from any layer can occupy any DRAM slot, enabling free load balancing across layers under unified LRU without per-layer DRAM fragmentation.
   - `K_free` spare DRAM slots sit in a matching device circular buffer `dram_free_ring`.
   - Exact partition invariant across every global expert `eid = l * E + e`:
     ```
     (slot_for_id[eid] >= S_vram)  XOR  (dram_slot_for_id[eid] >= 0)
     ```

### Zero-Stall Full-Duplex Ring Swap (Device-Side, CUDA-Graph Safe)

On a decode miss fetching `e_in` (at DRAM slot `d_in`) when LRU selects an exclusive victim slot `vic >= S_vram` holding `e_out`:

1. Pop `v_dst` from `vram_free_ring` and `d_spare` from `dram_free_ring`.
2. Push `vic` back onto `vram_free_ring` (marking `usage[vic] = +INF`, `id_of_slot[vic] = -1`) and push `d_in` onto `dram_free_ring`.
3. Update tables atomically in the ensure kernel:
   - `slot_for_id[e_out] = -1`, `dram_slot_for_id[e_out] = d_spare`
   - `slot_for_id[e_in] = v_dst`, `dram_slot_for_id[e_in] = -1`
4. Schedule **disjoint** transfers:
   - **HtoD**: `dram[d_in] -> vram[v_dst]` (immediately on compute stream; never waits for DtoH).
   - **DtoH**: `vram[vic] -> dram[d_spare]` (on hardware DMA Copy Engine `evict_stream`).
5. **Bounded Ring Safety**: Once `dtoh_count == K_free` in a single layer, any remaining misses in that layer select victims from `[0, S_vram)` (since `S_vram >= E`, a non-active volatile slot is mathematically guaranteed to exist). Thus `num_dtoh <= K_free` always holds without capping batch size or risking ring wrap.

### Zero-Copy CPU MoE Executor Integration

In `--moe-strategy hybrid`, `_ensure_experts_hybrid_low_ram_kernel` translates every CPU-assigned overflow route directly from layer-local expert id `e` to its current unified DRAM slot `d = dram_slot_for_id[layer * E + e]` and writes `d` into `routes.cpu_ids`. Because every CPU MoE format kernel (`bf16`, `ds_fp4`, `mxfp4`, `nvfp4`, `fp8_block`, `mxfp8`) computes `bank_base[layer] + e * expert_stride`, pointing every layer's table entry to the unified DRAM bank base and setting `num_experts = D_total` in `_cpu_moe.CpuMoeExecutor` lets all 8 AVX-512/AVX2 C++ kernels run unchanged with zero extra indirection.

### Prefill Without Evicting Exclusive VRAM

During prefill of layer `l`:
1. Invalidate staging buffer `b` (slots strictly `< S_vram`; zero DtoH needed).
2. Run `_prefill_partition_low_ram_kernel` to split `[0, E)` into:
   - Exclusive VRAM hits (`slot >= S_vram`) -> gathered D2D into `stage_buf[b]` at HBM speed.
   - DRAM experts (`dram_slot >= 0`) -> gathered H2D from the unified DRAM bank into `stage_buf[b]`.
3. Every expert `e in [0, E)` lands in exactly one partition, with zero host synchronization.

### Peak-Memory-Respecting Streaming Load

In `Engine._init_offload_moe_cache`, when `--moe-low-ram` is enabled, the engine resolves `moe_cache_size` from zero-byte meta tensors built off `method.layout()` **before** allocating any host bank. It then allocates GPU VRAM caches and only `D_total` DRAM rows, streaming initial VRAM-resident experts directly to GPU VRAM via a small reusable staging buffer. Peak host RAM during startup stays at `D_total * expert_bytes + staging`.

## Minimizing the Two Performance Drawbacks

### Hardware Contention Microbenchmark (`l48-1`: NVIDIA L4 PCIe Gen3 x16 + Dual-Socket Xeon Cascade Lake)

Before finalizing the eviction engine and schedule, we measured PCIe bidirectional contention, GPU SM overlap contention, and hybrid CPU MoE GEMV DRAM contention directly on `l48-1` (`ds_fp4`, `H=4096, I=2048`, `12.75 MiB/expert`):

| Experiment | Measured Latency / BW | Delta vs Baseline |
|---|---|---|
| SM H2D alone (K=1 / K=3 / K=6) | 1.090 ms (12.26 GB/s) / 3.253 ms / 6.490 ms | baseline |
| SM D2H alone (bpb=1, K=1) | 1.022 ms (13.08 GB/s) | full PCIe rate |
| DMA D2H alone (K=1) | 1.038 ms (12.87 GB/s) | full PCIe rate |
| SM H2D(8) || SM D2H(4) (K=1 / K=3 / K=6) | 1.562 ms / 4.182 ms / 8.733 ms | +43% / +29% / +35% vs H2D |
| SM H2D(8) || DMA D2H (K=1 / K=3 / K=6) | 1.332 ms / 3.915 ms / 7.949 ms | +22% / +20% / +22% vs H2D |
| Dense decode window alone (12x 4096x4096 bf16 GEMV) | 1.446 ms | baseline |
| Dense window || SM D2H (bpb=1 / bpb=4) | 1.940 ms (+0.494 ms) / 2.248 ms (+0.802 ms) | +34.2% / +55.5% |
| Dense window || NT-SM D2H (1x256 / 4x256) | 2.371 ms (+0.932 ms) / 1.961 ms (+0.522 ms) | +64.8% / +36.3% |
| **Dense window || DMA D2H (K=1)** | **1.494 ms (+0.048 ms)** | **+3.3% (10x less overhead)** |
| CPU GEMV alone (47w, n_cpu=4 / 6) | 0.952 ms (56.2 GB/s) / 1.354 ms (59.3 GB/s) | pure CPU |
| CPU GEMV + bg SM H2D (baseline hybrid, n_cpu=4 / 6) | 1.061 ms (+11.4%) / 1.504 ms (+11.1%) | baseline hybrid |
| CPU GEMV + bg SM D2H alone (n_cpu=4 / 6) | 1.139 ms (+19.7%) / 1.559 ms (+15.2%) | D2H writes hurt ~1.7x more than H2D reads |
| CPU GEMV + bg SM H2D + SM D2H (n_cpu=4 / 6) | 1.135 ms (+7.0% vs H2D) / 1.588 ms (+5.5% vs H2D) | extra hybrid contention |

### Key Conclusions Driving Our Design

1. **Asynchronous Low-Occupancy SM DtoH Stream (`sm`, `bpb=1`) as Default vs Experimental `DmaEvictor`**:
   - Microbenchmarks showed hardware DMA `cudaMemcpyAsync` reduces SM contention during dense GPU GEMVs compared to heavy multi-block SM copies, so we implemented both `DmaEvictor` (`low_ram_evict.{cpp,cu}`) and a dedicated non-blocking GPU stream SM evictor (`fast_index_copy_multi_jit` with `blocks_per_bank=1`, plus `shard_copy_scatter` for `--moe-host-pool numa`).
   - End-to-end model testing revealed two decisive advantages of `sm` (`bpb=1`) as the default engine:
     - **Deadlock freedom**: `DmaEvictor` holds the compute stream on `cuStreamWaitValue64` while its background thread issues `cudaMemcpyAsync`. If any model or PyTorch op triggers a synchronous pageable D2H (`.item()` / `.tolist()`, as in DeepSeek-V4's sparse attention/compressor), CUDA driver context locking deadlocks the background thread against the stalled compute stream. Pure-GPU `sm` stream eviction uses only CUDA events and is 100% deadlock-free with zero host threads.
     - **Parity in end-to-end throughput**: With `bpb=1`, SM DtoH uses only 1 CTA per bank (saturating PCIe Gen3 x16 at 13.08 GB/s) and matches or beats `dma` end-to-end on `gpt-oss-20b` (`66.45` vs `66.46 tok/s` bs=4 hybrid; `33.42` vs `32.89 tok/s` bs=4 offload).
2. **Concurrent Full-Layer Overlap (`concurrent`) Beats Deferred (`post_cpu`) and Synchronous (`sync`)**:
   - Although microbenchmarks showed ~5.5–7.0% CPU GEMV DRAM write contention during concurrent DtoH, end-to-end testing on both `gpt-oss-20b` and `DeepSeek-V4-Flash` proved that `concurrent` beats `post_cpu` (+9% to +14%) and `sync` (+12% to +45%) in **both** `offload` and `hybrid` modes.
   - Reason: the non-MoE window (Attention + Shared Expert) is shorter than a full 12.75 MiB PCIe DtoH transfer (~1.02 ms), so deferring DtoH to `post_cpu` exposes unhidden writeback latency on the next layer's `wait_evict()`. Launching DtoH at `copy_missing()` overlaps it across the entire layer (`HtoD + CPU GEMV + GPU MoE GEMM + Attention`), far outweighing the modest DRAM write contention.
3. **Compact Swap Ring (`K_free`)**:
   - Sizing the free swap ring compactly (`max(top_k, 4)` for hybrid, `min(max_decode_tokens * top_k, 16)` for offload) preserves effective VRAM cache hit capacity while maintaining zero-stall ring safety.
   - `FREETOKEN_LOW_RAM_EVICT_MODE=auto|concurrent|post_cpu|sync`, `FREETOKEN_LOW_RAM_D2H_ENGINE=sm|dma`, `FREETOKEN_LOW_RAM_EVICT_BPB`, and `FREETOKEN_LOW_RAM_SPARE_SLOTS` remain available for controlled A/B ablations.

## Single-GPU End-to-End Benchmarks (`l48-1`, 1x NVIDIA L4 23 GiB)

### `openai/gpt-oss-20b` (24x32 = 768 experts, 1x L4, `cache_size=384` / `388`)

All configurations achieved **32/32 exact greedy token parity** with baseline and passed `verify_invariants`.

| Configuration | DRAM Slots | `VmRSS` | Peak `VmHWM` | Prefill | bs=1 Decode | bs=4 Agg Decode |
|---|---:|---:|---:|---:|---:|---:|
| `offload` baseline | 768 (100%) | 11.34 GiB | 15.64 GiB | 864.5 ms | 20.78 tok/s | 37.70 tok/s |
| `offload` low-ram (`sm`, `concurrent`) | 480 (62.5%) | **7.75 GiB (-3.59)** | **12.39 GiB (-3.25)** | **599.7 ms (-31%)** | **32.83 tok/s** | **33.42 tok/s** |
| `offload` low-ram (`dma`, `concurrent`) | 480 (62.5%) | 7.75 GiB (-3.59) | 12.36 GiB (-3.28) | 594.4 ms (-31%) | 32.33 tok/s | 32.89 tok/s |
| `offload` low-ram (`dma`, `sync`) | 480 (62.5%) | 7.75 GiB (-3.59) | 12.36 GiB (-3.28) | 593.9 ms (-31%) | 25.70 tok/s | 23.12 tok/s |
| `hybrid` baseline | 768 (100%) | 11.34 GiB | 15.65 GiB | 909.3 ms | 38.30 tok/s (4.25s tot) | 72.92 tok/s (7.90s tot) |
| `hybrid` low-ram (`sm`, `concurrent`, `spare=4`) | 452 (58.9%) | **7.41 GiB (-3.93)** | **12.18 GiB (-3.47)** | **581.1 ms (-36%)** | **35.51 tok/s (4.19s tot)** | **66.45 tok/s (8.29s tot)** |
| `hybrid` low-ram (`dma`, `concurrent`, `spare=4`) | 452 (58.9%) | 7.44 GiB (-3.90) | 12.18 GiB (-3.47) | 578.6 ms (-36%) | 35.87 tok/s (4.15s tot) | 66.46 tok/s (8.29s tot) |
| `hybrid` low-ram (`dma`, `post_cpu`, `spare=4`) | 452 (58.9%) | 7.43 GiB (-3.91) | 12.21 GiB (-3.44) | 579.3 ms (-36%) | 31.45 tok/s (4.65s tot) | 58.54 tok/s (9.33s tot) |
| `hybrid` low-ram (`dma`, `sync`, `spare=16`) | 480 (62.5%) | 7.77 GiB (-3.57) | 12.38 GiB (-3.27) | 594.5 ms (-35%) | 28.99 tok/s (5.01s tot) | 52.45 tok/s (10.36s tot) |

Notice that low-ram **cuts prefill latency by 31–36%** (exclusive VRAM hits gather D2D at HBM speed instead of streaming from host DRAM) so end-to-end bs=1 time in hybrid mode (`4.15–4.19 s`) is actually **faster than baseline** (`4.25 s`) while saving **3.9 GiB DRAM**!

### `DeepSeek-V4-Flash` (43x256 = 11,008 experts, 137.06 GiB experts, 1x L4, `cache_size=604`)

`offload` achieved **32/32 exact greedy token parity** with baseline; `hybrid` modes are deterministic across runs and pass `verify_invariants`.

| Configuration | DRAM Slots | `VmRSS` | Peak `VmHWM` | Prefill | bs=1 Total | bs=1 Decode | `miss/L` / `cpu/L` / `evict/L` |
|---|---:|---:|---:|---:|---:|---:|---|
| `offload` baseline | 11,008 (100%) | 139.18 GiB | 142.57 GiB | 4651 ms | 16.84 s | 5.25 tok/s | 3.086 / 0 / 0 |
| `offload` low-ram (`sm`, `concurrent`) | 10,692 (97.1%) | **135.15 GiB (-4.03)** | — | **3467 ms (-25.5%)** | 17.92 s | 4.43 tok/s | 3.104 / 0 / 1.722 |
| `hybrid` baseline | 11,008 (100%) | 139.09 GiB | 142.52 GiB | 3422 ms | 10.37 s | 9.22 tok/s | 2.965 / 2.003 / 0 |
| `hybrid` low-ram (`sm`, `concurrent`) | 10,672 (96.9%) | **134.88 GiB (-4.21)** | **138.38 GiB (-4.14)** | **3335 ms (-2.5%)** | **10.91 s (+5.2%)** | **8.45 tok/s** | 3.256 / 2.279 / 0.549 |
| `hybrid` low-ram (`sm`, `post_cpu`) | 10,672 (96.9%) | 134.88 GiB (-4.21) | 138.38 GiB (-4.14) | 3580 ms | 11.84 s (+14.2%) | 7.75 tok/s | 2.616 / 1.676 / 0.501 |
| `hybrid` low-ram (`sm`, `sync`) | 10,672 (96.9%) | 134.88 GiB (-4.21) | 138.38 GiB (-4.14) | 3560 ms | 12.06 s (+16.4%) | 7.53 tok/s | 3.078 / 2.097 / 0.548 |

On 1x L4 (23 GiB), only 342 of 11,008 DSV4 experts (~3.1%) fit in exclusive VRAM; scaling to 4x and 8x L4 multiplies exclusive VRAM capacity to ~40% and ~80%+ of all routed experts (saving ~50–105+ GiB of host DRAM).

## Multi-GPU Design (`--tp N`)

Builds directly on PR #952 (`SplitExperts`):

- **`--moe-host-pool rank`**: Each TP rank owns a disjoint intermediate slice of width `I / N`, its own GPU VRAM cache, its own NUMA-bound unified DRAM bank of `D_total` rows, and its own async eviction stream. Peak DRAM per NUMA node drops proportionally to total GPU VRAM on that node, and `check_node_memory` validates the reduced DRAM footprint.
- **`--moe-host-pool numa`**: Ranks sharing a NUMA node share one wide unified DRAM bank (`D_total` wide rows) and one CPU pool. Because all ranks observe identical routing and run identical deterministic LRU ensure kernels, every rank selects the same `(e_in, e_out, d_spare)` and scatters its own disjoint slice into the shared wide DRAM row via Triton `shard_copy_scatter` (reverse of `shard_copy`, skipping `run_zero` banks so non-owner ranks never overwrite biases). Calling `cache.flush_evict()` before the layer's NCCL `all_reduce` establishes cross-rank visibility of all scattered slices in DRAM before the node's CPU pool can read `e_out` in any later layer.
- **Single-Pass Wave Loader**: `load_placed_low_ram_expert_banks` reads the checkpoint once across all TP ranks in waves of `world_size` layers; DRAM-destined rows pack directly into each bank's reduced `SharedBankArena`, while VRAM-destined rows pass through a small temporary wave-staging `memfd` (unmapped and closed immediately after wave loading) and copy H2D into each rank's GPU VRAM. All ranks synchronize `moe_cache_size` via `all_reduce(MIN)` before planning so every rank constructs an identical `LowRamPlan`.
- **Verified in `tests/moe/test_low_ram_multi_gpu.py`**: 8/8 2-GPU tests passing (`rank` + `numa` host pools x `offload` + `hybrid` x `prefill_overlap=False/True`, `concurrent` + `post_cpu`), matching single-GPU reference and passing `verify_invariants`, alongside 55/55 `tests/moe/test_expert_shard.py` and 9/9 `tests/moe/test_low_ram.py` (72/72 total).

## Milestones and Benchmarks

- [x] Milestone 1: Design doc, `low_ram.py`, `low_ram_kernels.py`, `DmaEvictor`, unit tests (9/9 passed on L4)
- [x] Milestone 2: Engine, CLI, graph runner, and CPU executor integration (single-GPU)
- [x] Milestone 3: Single-GPU correctness & performance benchmarks (`gpt-oss-20b` + `DeepSeek-V4-Flash`)
- [x] Milestone 4: Multi-GPU generalization (`--tp N`, `rank` and `numa` host pools; 72/72 tests passed on 2x L4)
- [ ] Milestone 5: Multi-GPU benchmarks on `l48-1` (`DeepSeek-V4-Flash` `--tp 4` and `--tp 8`)
