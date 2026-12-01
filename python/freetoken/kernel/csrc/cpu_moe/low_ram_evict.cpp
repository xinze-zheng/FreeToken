// Asynchronous hardware-DMA DtoH evictor for --moe-low-ram (python/freetoken/moe/low_ram.py).
//
// Microbenchmarks on NVIDIA L4 showed SM-based DtoH kernels add +34-65% overhead to overlapped
// GPU dense compute, whereas hardware DMA Copy Engine (cudaMemcpyAsync) adds only +3.3%.
// Each MoE layer publishes its (vram_slot, dram_slot) eviction list via a 1-block kernel and rings
// a GpuSync doorbell; a lightweight coordinator thread enqueues cudaMemcpyAsync / cudaMemcpy2DAsync
// on a dedicated non-blocking stream and sets done=1 once the copies land in host DRAM.
// The compute stream joins via cuStreamWaitValue64 (0 SMs, CUDA-graph capturable, zero host sync).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <torch/extension.h>

#include <freetoken/hip_compat.h>

#include "gpu_sync.h"
#include "low_ram_evict_io.h"
#include "threads.h"

namespace freetoken::cpu_moe {
namespace {

using evict_clock = std::chrono::steady_clock;
constexpr auto kHotWindow = std::chrono::milliseconds(50);

struct BankDesc {
  uintptr_t vram_base = 0;
  uintptr_t dram_base = 0;
  int64_t vram_row_bytes = 0;
  int64_t dram_row_bytes = 0;
  int64_t run_offset = 0;
  int64_t run_length = 0;
  int64_t run_stride = 0;
  int64_t run_count = 0;
  bool run_zero = false;
  bool is_1d = true;
};

class DmaEvictor {
 public:
  DmaEvictor(int device_id, std::vector<uintptr_t> vram_ptrs, std::vector<uintptr_t> dram_ptrs,
             std::vector<int64_t> vram_row_bytes, std::vector<int64_t> dram_row_bytes,
             std::vector<int64_t> run_offset, std::vector<int64_t> run_length,
             std::vector<int64_t> run_stride, std::vector<int64_t> run_count,
             std::vector<int> run_zero, int max_rows, int pin_cpu)
      : device_id_(device_id), max_rows_(max_rows) {
    const size_t n = vram_ptrs.size();
    if (dram_ptrs.size() != n || vram_row_bytes.size() != n || dram_row_bytes.size() != n ||
        run_offset.size() != n || run_length.size() != n || run_stride.size() != n ||
        run_count.size() != n || run_zero.size() != n) {
      throw std::invalid_argument("low-ram evictor: bank descriptor length mismatch");
    }
    if (max_rows_ < 1) throw std::invalid_argument("low-ram evictor: max_rows must be >= 1");
    banks_.resize(n);
    for (size_t b = 0; b < n; ++b) {
      BankDesc& d = banks_[b];
      d.vram_base = vram_ptrs[b];
      d.dram_base = dram_ptrs[b];
      d.vram_row_bytes = vram_row_bytes[b];
      d.dram_row_bytes = dram_row_bytes[b];
      d.run_offset = run_offset[b];
      d.run_length = run_length[b];
      d.run_stride = run_stride[b];
      d.run_count = run_count[b];
      d.run_zero = run_zero[b] != 0;
      d.is_1d = (!d.run_zero) && d.run_count == 1 && d.run_offset == 0 &&
                d.run_length == d.vram_row_bytes && d.dram_row_bytes == d.vram_row_bytes;
    }

    sync_ = std::make_unique<GpuSync>(/*require_memops=*/true);
    // Start ready/done in the idle state so an initial wait(stream) passes immediately.
    sync_->cpu_done();

    void* meta = nullptr;
    void* meta_dev = nullptr;
    const size_t vram_off = sizeof(int64_t);
    const size_t dram_off = vram_off + static_cast<size_t>(max_rows_) * sizeof(int32_t);
    const size_t total_bytes = dram_off + static_cast<size_t>(max_rows_) * sizeof(int32_t);
    if (cudaHostAlloc(&meta, total_bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&meta_dev, meta, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      if (meta) (void)cudaFreeHost(meta);
      throw std::runtime_error("low-ram evictor: mapped meta allocation failed");
    }
    std::memset(meta, 0, total_bytes);
    meta_ = meta;
    count_ = static_cast<volatile int64_t*>(meta);
    vram_slots_ = reinterpret_cast<const int32_t*>(static_cast<char*>(meta) + vram_off);
    dram_slots_ = reinterpret_cast<const int32_t*>(static_cast<char*>(meta) + dram_off);
    count_dev_ = static_cast<int64_t*>(meta_dev);
    vram_slots_dev_ = reinterpret_cast<int32_t*>(static_cast<char*>(meta_dev) + vram_off);
    dram_slots_dev_ = reinterpret_cast<int32_t*>(static_cast<char*>(meta_dev) + dram_off);

    const cudaError_t rc = cudaSetDevice(device_id_);
    if (rc != cudaSuccess) {
      (void)cudaFreeHost(meta_);
      throw std::runtime_error(std::string("low-ram evictor: cudaSetDevice failed: ") + cudaGetErrorString(rc));
    }
    const cudaError_t src = cudaStreamCreateWithFlags(&evict_stream_, cudaStreamNonBlocking);
    if (src != cudaSuccess) {
      (void)cudaFreeHost(meta_);
      throw std::runtime_error(std::string("low-ram evictor: stream creation failed: ") + cudaGetErrorString(src));
    }
    coord_ = std::thread([this, pin_cpu] { coordinator_loop(pin_cpu); });
  }

  ~DmaEvictor() {
    stop_.store(true, std::memory_order_release);
    if (coord_.joinable()) coord_.join();
    if (evict_stream_ != nullptr) {
      (void)cudaSetDevice(device_id_);
      (void)cudaStreamDestroy(evict_stream_);
    }
    if (meta_ != nullptr) (void)cudaFreeHost(meta_);
  }

  DmaEvictor(const DmaEvictor&) = delete;
  DmaEvictor& operator=(const DmaEvictor&) = delete;

  void publish(uintptr_t stream, uintptr_t num_dtoh, uintptr_t vram_slots, uintptr_t dram_slots) {
    evict_publish(stream, reinterpret_cast<const int64_t*>(num_dtoh),
                  reinterpret_cast<const int32_t*>(vram_slots),
                  reinterpret_cast<const int32_t*>(dram_slots), max_rows_, count_dev_,
                  vram_slots_dev_, dram_slots_dev_,
                  reinterpret_cast<volatile int64_t*>(sync_->ready_word()),
                  reinterpret_cast<volatile int64_t*>(sync_->done_word()));
  }

  void wait(uintptr_t stream) { sync_->gpu_wait(stream); }

  void raise_if_error() const {
    if (!has_error_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(err_mtx_);
    throw std::runtime_error(error_msg_);
  }

  int64_t served() const { return served_.load(std::memory_order_relaxed); }

  std::tuple<int64_t, int64_t, int64_t, int64_t, int> debug_state() const {
    return {
        served_.load(std::memory_order_relaxed),
        *reinterpret_cast<const volatile int64_t*>(sync_->ready_word()),
        *reinterpret_cast<const volatile int64_t*>(sync_->done_word()),
        *count_,
        stage_.load(std::memory_order_relaxed),
    };
  }

  void poison() {
    if (sync_) sync_->cpu_done();
  }

 private:
  void set_error(const std::string& msg) {
    std::lock_guard<std::mutex> lk(err_mtx_);
    if (!has_error_.load(std::memory_order_relaxed)) {
      error_msg_ = msg;
      has_error_.store(true, std::memory_order_release);
    }
  }

  void run_dma() {
    int64_t n = *count_;
    n = std::max<int64_t>(0, std::min<int64_t>(n, static_cast<int64_t>(max_rows_)));
    if (n <= 0) return;
    stage_.store(1, std::memory_order_relaxed);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t v = static_cast<int64_t>(vram_slots_[i]);
      const int64_t d = static_cast<int64_t>(dram_slots_[i]);
      for (const BankDesc& b : banks_) {
        if (b.vram_row_bytes == 0 || b.run_zero) continue;
        const char* src = reinterpret_cast<const char*>(b.vram_base) + v * b.vram_row_bytes;
        char* dst = reinterpret_cast<char*>(b.dram_base) + d * b.dram_row_bytes;
        cudaError_t rc = cudaSuccess;
        if (b.is_1d) {
          rc = cudaMemcpyAsync(dst, src, static_cast<size_t>(b.vram_row_bytes),
                               cudaMemcpyDeviceToHost, evict_stream_);
        } else {
          rc = cudaMemcpy2DAsync(dst + b.run_offset, static_cast<size_t>(b.run_stride), src,
                                 static_cast<size_t>(b.run_length), static_cast<size_t>(b.run_length),
                                 static_cast<size_t>(b.run_count), cudaMemcpyDeviceToHost, evict_stream_);
        }
        if (rc != cudaSuccess) {
          set_error(std::string("low-ram evictor: DMA DtoH failed: ") + cudaGetErrorString(rc));
          return;
        }
      }
    }
    stage_.store(2, std::memory_order_relaxed);
    const cudaError_t sync_rc = cudaStreamSynchronize(evict_stream_);
    stage_.store(3, std::memory_order_relaxed);
    if (sync_rc != cudaSuccess) {
      set_error(std::string("low-ram evictor: stream sync failed: ") + cudaGetErrorString(sync_rc));
    }
  }

  void coordinator_loop(int pin_cpu) {
    if (pin_cpu >= 0) pin_this_thread(pin_cpu);
    const cudaError_t dev_rc = cudaSetDevice(device_id_);
    if (dev_rc != cudaSuccess) {
      set_error(std::string("low-ram evictor: coordinator cudaSetDevice failed: ") + cudaGetErrorString(dev_rc));
    }
    auto last_active = evict_clock::now();
    unsigned empty_polls = 0;
    int64_t sleep_us = 100;
    bool dozing = false;
    while (!stop_.load(std::memory_order_relaxed)) {
      const uint64_t task = sync_->cpu_poll();
      if (task != 0) {
        if (!has_error_.load(std::memory_order_relaxed)) run_dma();
        sync_->cpu_done();
        stage_.store(0, std::memory_order_relaxed);
        served_.fetch_add(1, std::memory_order_relaxed);
        last_active = evict_clock::now();
        empty_polls = 0;
        sleep_us = 100;
        dozing = false;
        continue;
      }
      if (!dozing) {
        if ((++empty_polls & 1023u) != 0 || evict_clock::now() - last_active < kHotWindow) {
          cpu_relax();
          continue;
        }
        dozing = true;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      sleep_us = std::min<int64_t>(sleep_us * 2, 2000);
    }
    sync_->cpu_done();
  }

  int device_id_ = 0;
  int max_rows_ = 0;
  std::vector<BankDesc> banks_;
  std::unique_ptr<GpuSync> sync_;
  void* meta_ = nullptr;
  volatile int64_t* count_ = nullptr;
  const int32_t* vram_slots_ = nullptr;
  const int32_t* dram_slots_ = nullptr;
  int64_t* count_dev_ = nullptr;
  int32_t* vram_slots_dev_ = nullptr;
  int32_t* dram_slots_dev_ = nullptr;
  cudaStream_t evict_stream_ = nullptr;
  std::thread coord_;
  std::atomic<bool> stop_{false};
  std::atomic<int64_t> served_{0};
  std::atomic<int> stage_{0};
  std::atomic<bool> has_error_{false};
  mutable std::mutex err_mtx_;
  std::string error_msg_;
};

}  // namespace

void bind_low_ram_evict(pybind11::module_& m) {
  namespace py = pybind11;
  py::class_<DmaEvictor>(m, "DmaEvictor")
      .def(py::init<int, std::vector<uintptr_t>, std::vector<uintptr_t>, std::vector<int64_t>,
                    std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>,
                    std::vector<int64_t>, std::vector<int64_t>, std::vector<int>, int, int>(),
           py::arg("device_id"), py::arg("vram_ptrs"), py::arg("dram_ptrs"),
           py::arg("vram_row_bytes"), py::arg("dram_row_bytes"), py::arg("run_offset"),
           py::arg("run_length"), py::arg("run_stride"), py::arg("run_count"), py::arg("run_zero"),
           py::arg("max_rows"), py::arg("pin_cpu") = -1)
      .def("publish", &DmaEvictor::publish, py::arg("stream"), py::arg("num_dtoh"),
           py::arg("vram_slots"), py::arg("dram_slots"))
      .def("wait", &DmaEvictor::wait, py::arg("stream"))
      .def("raise_if_error", &DmaEvictor::raise_if_error)
      .def("served", &DmaEvictor::served)
      .def("debug_state", &DmaEvictor::debug_state)
      .def("poison", &DmaEvictor::poison);
}

}  // namespace freetoken::cpu_moe
