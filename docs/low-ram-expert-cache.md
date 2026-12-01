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
- **`--moe-host-pool numa`**: Ranks sharing a NUMA node share one wide unified DRAM bank (`D_total` wide rows) and one CPU pool. Because all ranks observe identical routing and run identical deterministic LRU ensure kernels, every rank selects the same `(e_in, e_out, d_spare)` and scatters its own disjoint slice into the shared wide DRAM row via Triton `shard_copy_scatter` (reverse of `shard_copy`, using `programs >= 2` to saturate PCIe Gen3 x16 at 12.31 GB/s vs 10.28 GB/s at `programs=1`, and skipping `run_zero` banks so non-owner ranks never overwrite biases). Calling `cache.flush_evict()` before the layer's NCCL `all_reduce` establishes cross-rank visibility of all scattered slices in DRAM before the node's CPU pool can read `e_out` in any later layer.
- **Single-Pass Wave Loader**: `load_placed_low_ram_expert_banks` reads the checkpoint once across all TP ranks in waves of `world_size` layers; DRAM-destined rows pack directly into each bank's reduced `SharedBankArena`, while VRAM-destined rows pass through a small temporary wave-staging `memfd` (unmapped and closed immediately after wave loading) and copy H2D into each rank's GPU VRAM. All ranks synchronize `moe_cache_size` via `all_reduce(MIN)` before planning so every rank constructs an identical `LowRamPlan`.
- **Verified in `tests/moe/test_low_ram_multi_gpu.py`**: 12/12 2-GPU tests passing (8 `ds_fp4` cases covering `rank` + `numa` x `offload` + `hybrid` x `prefill_overlap=False/True`, `concurrent` + `post_cpu`, plus 4 `nvfp4` cases covering `rank` + `numa` x `offload` + `hybrid`), matching single-GPU references and passing `verify_invariants`, alongside 55/55 `tests/moe/test_expert_shard.py` and 9/9 `tests/moe/test_low_ram.py`.

## Multi-GPU End-to-End Benchmarks (`l48-1`, `DeepSeek-V4-Flash`, 137.06 GiB Experts)

Measured end-to-end via `ft serve` (`python -m freetoken --moe-cache-auto --cuda-graph-max-bs 4 --max-running-requests 4`) with streaming SSE `/v1/completions` (`temperature=0.0, max_tokens=64`) on `l48-1` (8x NVIDIA L4 23 GiB: GPUs 0–3 on NUMA node 0, GPUs 4–7 on NUMA node 1). Physical host RAM is measured via process-tree `Pss` sum (`/proc/<pid>/smaps_rollup`, eliminating shared-`memfd` double-counting) and confirmed against `/proc/meminfo` `MemAvailable` deltas.

### `--tp 4` (4x NVIDIA L4 on NUMA Node 0, `cache_size=4107`, `prefill_overlap=True`)

All 4 GPUs share a single NUMA node, providing a worst-case DRAM write contention stress test. Under `offload`, `--moe-low-ram` matches baseline **character-for-character** on greedy generation.

| Configuration | Expert DRAM (`PssShmem`) | Total Host RAM (`Pss`) | Startup | bs=1 Decode | bs=4 Mean TTFT | bs=4 Total | bs=4 Agg Decode | bs=4 Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `offload` baseline (`rank`) | 137.12 GiB | 145.64 GiB | 219.1 s | 21.31 tok/s | 8458 ms | 17.04 s | 29.50 tok/s | 86.5% |
| **`offload` `--moe-low-ram` (`rank`)** | **92.76 GiB (-44.4)** | **101.29 GiB (-44.4)** | 246.7 s | **20.03 tok/s (-6.0%)** | **5321 ms (-37.1%)** | **14.87 s (-12.7%)** | **26.77 tok/s (-9.3%)** | **87.8%** |
| `hybrid` baseline (`numa`) | 137.12 GiB | 145.67 GiB | 283.3 s | 21.07 tok/s | 7144 ms | 13.22 s | 41.39 tok/s | 84.4% |
| **`hybrid` `--moe-low-ram` (`rank`, `conc`)** | **92.51 GiB (-44.6)** | **101.05 GiB (-44.6)** | **247.2 s (-36s)** | **19.18 tok/s (-9.0%)** | **5110 ms (-28.5%)** | **11.41 s (-13.7%)** | **40.34 tok/s (-2.5%)** | **86.9%** |
| `hybrid` `--moe-low-ram` (`numa`, `conc`) | 92.51 GiB (-44.6) | 101.07 GiB (-44.6) | 308.0 s | 16.96 tok/s (-19.5%) | 8326 ms | 14.92 s | 38.82 tok/s (-6.2%) | 83.8% |
| `hybrid` `--moe-low-ram` (`numa`, `post_cpu`) | 92.51 GiB (-44.6) | 101.02 GiB (-44.7) | 295.8 s | 16.07 tok/s (-23.7%) | 6461 ms | 13.76 s | 35.04 tok/s (-15.3%) | 83.8% |

### `--tp 8` (8x NVIDIA L4 across NUMA Nodes 0 & 1, `cache_size=8919`, `prefill_overlap=True`)

With 8x L4 GPUs, **8,391–8,401 of 11,008 experts (~76.3%)** live exclusively in GPU VRAM, cutting host expert DRAM by **4.2x (-104.5 GiB)** so the 143 GB checkpoint serves in **48.3 GiB total host RAM** (~23–30 GiB per NUMA node). Under `offload`, `--moe-low-ram` matches baseline **character-for-character** on greedy generation.

| Configuration | Expert DRAM (`PssShmem`) | Total Host RAM (`Pss`) | Startup | bs=1 Decode | bs=4 Mean TTFT | bs=4 Total | bs=4 Agg Decode | bs=4 Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `offload` baseline (`rank`) | 137.18 GiB | 152.71 GiB | 218.5 s | 27.38 tok/s | 3340 ms | 6.84 s | 72.34 tok/s | 96.8% |
| **`offload` `--moe-low-ram` (`rank`)** | **32.90 GiB (-104.3)** | **48.44 GiB (-104.3)** | 231.1 s | **29.75 tok/s (+8.7%)** | **2244 ms (-32.8%)** | **5.58 s (-18.3%)** | **76.64 tok/s (+5.9%)** | **98.0%** |
| `hybrid` baseline (`numa`) | 137.18 GiB | 152.74 GiB | 255.2 s | 28.24 tok/s | 3760 ms | 7.35 s | 70.36 tok/s | 91.6% |
| **`hybrid` `--moe-low-ram` (`numa`, `conc`)** | **32.65 GiB (-104.5)** | **48.32 GiB (-104.4)** | **243.1 s (-12s)** | **28.06 tok/s (-0.6%)** | **3286 ms (-12.6%)** | **6.71 s (-8.7%)** | **74.78 tok/s (+6.3%)** | **96.7%** |

### `GLM-5.3-Flash` NVFP4 (`--tp 8`, 8x NVIDIA L4 across NUMA Nodes 0 & 1, `cache_size=9751`, `prefill_overlap=True`)

Measured on `GLM-5.3-Flash` (185 GiB checkpoint, 42 MoE layers x 288 NVFP4 experts = 12,096 routed experts, ~161 GiB expert DRAM, `top_k=8`, hybrid KDA + DSA + mHC) via `python -m freetoken --text-model-only --max-seq-len 8192 --moe-cache-auto --cuda-graph-max-bs 4 --max-running-requests 4` (`--moe-hybrid-max-fetch 2` for `hybrid`). Zero files under `python/freetoken/models/glm5_next/` were modified.

With 8x L4 GPUs, **9,159–9,167 of 12,096 experts (~75.8%)** reside exclusively in GPU VRAM, cutting host expert DRAM by **4.1x (-121.2 to -121.8 GiB)** so the 185 GiB model serves in **54.3–54.7 GiB total host RAM** while running significantly faster end-to-end than baseline:

| Configuration | Expert DRAM (`PssShmem`) | Total Host RAM (`Pss`) | Startup | bs=1 TTFT | bs=1 Decode | bs=4 Mean TTFT | bs=4 Total | bs=4 Agg Decode | bs=4 Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `offload` baseline (`rank`) | 161.24 GiB | 176.47 GiB | 282.8 s | 3570 ms | 26.66 tok/s | 7150 ms | 10.16 s | 85.15 tok/s | 96.7% |
| **`offload` `--moe-low-ram` (`rank`)** | **39.45 GiB (-121.8)** | **54.74 GiB (-121.7)** | 292.4 s | **1080 ms (-70%)** | **31.61 tok/s (+18.6%)** | **2178 ms (-70%)** | **5.11 s (-50%)** | **87.34 tok/s (+2.6%)** | **97.7%** |
| `hybrid` baseline (`numa`) | 160.14 GiB | 175.39 GiB | 328.5 s | 3992 ms | 25.97 tok/s | 7939 ms | 11.23 s | 77.95 tok/s | 92.7% |
| **`hybrid` `--moe-low-ram` (`numa`, `conc`)** | **38.97 GiB (-121.2)** | **54.33 GiB (-121.1)** | **300.5 s (-28s)** | **1246 ms (-69%)** | **29.94 tok/s (+15.3%)** | **3072 ms (-61%)** | **6.10 s (-46%)** | **84.58 tok/s (+8.5%)** | **96.9%** |

### Multi-GPU Takeaways

1. **Massive host RAM reduction scales directly with aggregate GPU VRAM**: Saving **44.6 GiB (-32.5%)** on 4x L4 and **104.5 GiB (-76.2%, 4.2x reduction)** on 8x L4—with zero leaked temporary staging `memfd`s (`Shmem` equals exact `dram_total * expert_bytes`).
2. **Actually faster than baseline at high VRAM residency (`--tp 8`) and on `bs=4` wall time**: Pre-populated exclusive VRAM delivers higher hit rates (`96.7–98.0%` vs `91.6–96.8%`), D2D HBM prefill hits cut TTFT by **13–37%**, and shrinking DRAM arenas reduces `cudaHostRegister` pinning time.
3. **`--moe-host-pool rank` + `concurrent` is the best default pairing with `--moe-low-ram`**: On `--tp 4` hybrid, `rank` avoids the pre-allreduce flush barrier required by shared NUMA banks, achieving **40.34 vs 41.39 tok/s (-2.5%)** at `bs=4` and **13.7% faster total bs=4 wall time** than `numa` baseline while saving 44.6 GiB RAM. Even under `numa` on 4 GPUs sharing 1 NUMA node, `concurrent` still beats `post_cpu` by **+10.8%** (`38.82` vs `35.04 tok/s`).

## Milestones and Benchmarks

- [x] Milestone 1: Design doc, `low_ram.py`, `low_ram_kernels.py`, `DmaEvictor`, unit tests (9/9 passed on L4)
- [x] Milestone 2: Engine, CLI, graph runner, and CPU executor integration (single-GPU)
- [x] Milestone 3: Single-GPU correctness & performance benchmarks (`gpt-oss-20b` + `DeepSeek-V4-Flash`)
- [x] Milestone 4: Multi-GPU generalization (`--tp N`, `rank` and `numa` host pools; 72/72 tests passed on 2x L4)
- [x] Milestone 5: Multi-GPU benchmarks on `l48-1` (`DeepSeek-V4-Flash` `--tp 4` and `--tp 8`; 270+ regression tests passed)
