#pragma once

#include <cstdint>

namespace freetoken::cpu_moe {

// Publishes a layer's DtoH eviction list (count + vram/dram slot pairs) into mapped host memory
// and rings the DMA coordinator's doorbell; count==0 sets done=1 immediately without waking it.
void evict_publish(uintptr_t stream, const int64_t* num_dtoh, const int32_t* vram_slots,
                   const int32_t* dram_slots, int max_rows, int64_t* meta_count,
                   int32_t* meta_vram, int32_t* meta_dram, volatile int64_t* ready,
                   volatile int64_t* done);

}  // namespace freetoken::cpu_moe
