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

1. **Hardware DMA Copy Engine (`DmaEvictor`) over SM DtoH**:
   - Every SM-based DtoH kernel (even 1 block of 256 threads with non-temporal `st.global.wt`) degraded concurrent GPU dense compute by **+34% to +65%**, whereas hardware DMA `cudaMemcpyAsync` degraded concurrent dense compute by only **+3.3% (+0.048 ms)** and achieved **17-20% higher full-duplex PCIe aggregate bandwidth**.
   - `DmaEvictor` drives `cudaMemcpyAsync` on a dedicated non-blocking stream via a lightweight doorbell + `GpuSync` (`cuStreamWaitValue64` on the compute stream), staying 100% CUDA-graph capturable with zero host sync on the compute stream.
2. **Quiet-Window Scheduling (`post_cpu`) for Hybrid Mode**:
   - Concurrent DRAM writes from PCIe DtoH slow CPU MoE GEMV by +5.5% to +7.0% on top of HtoD on 1 GPU (and compound sharply when multiple GPUs share a NUMA node) while also slowing HtoD by +22% to +43% due to bidirectional PCIe overhead.
   - In `--moe-strategy hybrid`, default `post_cpu` scheduling launches DMA DtoH immediately after `executor.decode_sync()` completes--when CPU GEMV and HtoD have both finished and DRAM/PCIe are idle--overlapping the DMA writeback behind the next layer's Attention + Shared Expert + Router, then joining via `cuStreamWaitValue64` right before the next layer's MoE.
   - In `--moe-strategy offload` (no CPU GEMV), default `concurrent` scheduling launches DMA DtoH at `copy_missing()` to overlap with HtoD (full-duplex) + GPU MoE GEMM + next layer's Attention.
   - Both `FREETOKEN_LOW_RAM_EVICT_MODE=auto|concurrent|post_cpu|sync` and `FREETOKEN_LOW_RAM_D2H_ENGINE=dma|sm` are exposed for controlled A/B ablations.

## Multi-GPU Design (`--tp N`)

Builds directly on PR #952 (`SplitExperts`):

- **`--moe-host-pool rank`**: Each TP rank owns a disjoint intermediate slice of width `I / N`, its own GPU VRAM cache, its own NUMA-bound unified DRAM bank of `D_total` rows, and its own `DmaEvictor`. Peak DRAM per NUMA node drops proportionally to total GPU VRAM on that node, and `check_node_memory` checks the reduced DRAM footprint.
- **`--moe-host-pool numa`**: Ranks sharing a NUMA node share one wide unified DRAM bank (`D_total` wide rows) and one CPU pool. Because all ranks observe identical routing and run identical deterministic LRU ensure kernels, every rank selects the same `(e_in, e_out, d_spare)` and scatters its own disjoint slice via `cudaMemcpy2DAsync` (`DmaEvictor` 2D mode, or Triton `shard_copy_scatter` fallback). Waiting on `evict` before the layer's NCCL `all_reduce` establishes cross-rank visibility of all scattered slices in DRAM before the node's CPU pool can read `e_out` in any later layer.
- **Single-Pass Wave Loader**: During startup, the checkpoint is still read once across all ranks; DRAM-destined rows pack directly into each bank's reduced `SharedBankArena`, while VRAM-destined rows pass through a small temporary staging `memfd` (at most one layer per wave, unmapped immediately after load) and copy H2D into each rank's GPU VRAM.

## Milestones and Benchmarks

- [x] Milestone 1: Design doc, `low_ram.py`, `low_ram_kernels.py`, `DmaEvictor`, unit tests (9/9 passed on L4)
- [x] Milestone 2: Engine, CLI, graph runner, and CPU executor integration (single-GPU)
- [ ] Milestone 3: Single-GPU correctness & performance benchmarks (`gpt-oss-20b` + `DeepSeek-V4-Flash`)
- [ ] Milestone 4: Multi-GPU generalization (`--tp N`, `rank` and `numa` host pools)
- [ ] Milestone 5: Multi-GPU benchmarks on `l48-1` (`DeepSeek-V4-Flash` `--tp 4` and `--tp 8`)
