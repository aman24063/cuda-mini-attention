// Small RAII helpers around the CUDA runtime.
#ifndef SRC_CUDA_UTILS_H_
#define SRC_CUDA_UTILS_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Stops the program with file and line information if a CUDA call fails.
#define CUDA_CHECK(call) \
  ::miniattn::CheckCuda((call), #call, __FILE__, __LINE__)

namespace miniattn {

inline void CheckCuda(cudaError_t status, const char* call, const char* file,
                      int line) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "CUDA error at %s:%d\n  %s\n  %s\n", file, line, call,
               cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

// Owns an array of floats in GPU memory and frees it automatically.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    CUDA_CHECK(cudaMalloc(&data_, count_ * sizeof(float)));
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  float* data() { return data_; }
  const float* data() const { return data_; }

  // Copies host data to the GPU. The vector must have the same length.
  void Upload(const std::vector<float>& host) {
    CUDA_CHECK(cudaMemcpy(data_, host.data(), count_ * sizeof(float),
                          cudaMemcpyHostToDevice));
  }

  // Copies the whole buffer back to the host.
  std::vector<float> Download() const {
    std::vector<float> host(count_);
    CUDA_CHECK(cudaMemcpy(host.data(), data_, count_ * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  float* data_ = nullptr;
  std::size_t count_;
};

// Measures GPU execution time with a pair of CUDA events.
class GpuTimer {
 public:
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void Start() { CUDA_CHECK(cudaEventRecord(start_)); }

  // Waits for the GPU to finish and returns the elapsed milliseconds.
  float StopMs() {
    CUDA_CHECK(cudaEventRecord(stop_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_;
  cudaEvent_t stop_;
};

}  // namespace miniattn

#endif  // SRC_CUDA_UTILS_H_
