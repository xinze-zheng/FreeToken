#include <stdexcept>
#include <string>

#include <freetoken/hip_compat.h>

#include "low_ram_evict_io.h"

namespace freetoken::cpu_moe {
namespace {

__device__ inline int64_t clamp_rows(const int64_t* num_dtoh, int max_rows) {
  const int64_t n = *num_dtoh;
  return n < 0 ? 0 : (n > max_rows ? max_rows : n);
}

// One block: copy (vram_slot, dram_slot) pairs into mapped host meta, then ring doorbell.
// If n == 0, mark done = 1 immediately so cuStreamWaitValue64 passes without waking the CPU thread.
__global__ void evict_publish_kernel(const int64_t* __restrict__ num_dtoh,
                                     const int32_t* __restrict__ vram_slots,
                                     const int32_t* __restrict__ dram_slots, int max_rows,
                                     int64_t* meta_count, int32_t* meta_vram, int32_t* meta_dram,
                                     volatile int64_t* ready, volatile int64_t* done) {
  const int64_t n = clamp_rows(num_dtoh, max_rows);
  if (n == 0) {
    if (threadIdx.x == 0) {
      *done = 1;
      __threadfence_system();
    }
    return;
  }
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    meta_vram[i] = vram_slots[i];
    meta_dram[i] = dram_slots[i];
  }
  if (threadIdx.x == 0) *meta_count = n;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    *done = 0;
    __threadfence_system();
    *ready = 1;
    __threadfence_system();
  }
}

void check(cudaError_t rc, const char* what) {
  if (rc != cudaSuccess)
    throw std::runtime_error(std::string("low-ram evictor: ") + what + ": " + cudaGetErrorString(rc));
}

}  // namespace

void evict_publish(uintptr_t stream, const int64_t* num_dtoh, const int32_t* vram_slots,
                   const int32_t* dram_slots, int max_rows, int64_t* meta_count,
                   int32_t* meta_vram, int32_t* meta_dram, volatile int64_t* ready,
                   volatile int64_t* done) {
  evict_publish_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      num_dtoh, vram_slots, dram_slots, max_rows, meta_count, meta_vram, meta_dram, ready, done);
  check(cudaGetLastError(), "publish launch");
}

}  // namespace freetoken::cpu_moe
