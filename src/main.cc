// Benchmarks matrix multiply and self attention on the CPU and the GPU.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "cuda_utils.h"
#include "gpu_kernels.h"
#include "options.h"
#include "utils.h"

namespace miniattn {
namespace {

// Largest accepted relative difference between two correct implementations.
constexpr double kTolerance = 1e-3;
// Share of the free GPU memory that one experiment is allowed to use.
constexpr double kMemoryFraction = 0.9;

// One line of the results table.
struct Result {
  std::string task;
  std::string method;
  double ms = 0.0;
  double error = -1.0;  // Negative means there was nothing to compare with.
};

// Runs `work` once to warm up, then returns the median of `repeats` timings.
template <typename Work>
double MedianGpuMs(int repeats, Work work) {
  work();
  CUDA_CHECK(cudaDeviceSynchronize());
  GpuTimer timer;
  std::vector<float> times;
  for (int i = 0; i < repeats; ++i) {
    timer.Start();
    work();
    times.push_back(timer.StopMs());
  }
  std::sort(times.begin(), times.end());
  const std::size_t mid = times.size() / 2;
  return times.size() % 2 == 1 ? times[mid]
                               : 0.5 * (times[mid - 1] + times[mid]);
}

// Times a single run of `work` on the CPU.
template <typename Work>
double CpuMs(Work work) {
  const auto start = std::chrono::steady_clock::now();
  work();
  const auto stop = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

bool FitsOnGpu(std::size_t floats) {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  return floats * sizeof(float) <= kMemoryFraction * free_bytes;
}

// Prints one result, appends it to the CSV file and returns false if the
// result is numerically wrong.
bool Report(const Options& options, const Result& result) {
  const bool checked = result.error >= 0.0;
  const bool passed = !checked || result.error <= kTolerance;
  std::printf("  %-18s %12.3f ms", result.method.c_str(), result.ms);
  if (checked) {
    std::printf("   max error %.2e  %s", result.error,
                passed ? "PASS" : "FAIL");
  }
  std::printf("\n");

  if (options.csv_path.empty()) return passed;
  const bool is_new = !std::ifstream(options.csv_path).good();
  std::ofstream csv(options.csv_path, std::ios::app);
  if (!csv) {
    std::fprintf(stderr, "Cannot write %s\n", options.csv_path.c_str());
    return false;
  }
  if (is_new) csv << "task,method,n,d,tile,causal,ms,max_error\n";
  csv << result.task << ',' << result.method << ',' << options.n << ','
      << options.d << ',' << options.tile << ',' << options.causal << ','
      << result.ms << ',';
  if (checked) csv << result.error;
  csv << '\n';
  return passed;
}

bool RunMatMul(const Options& options) {
  const int n = options.n;
  const std::size_t count = static_cast<std::size_t>(n) * n;
  std::printf("\nMatrix multiply, %d x %d\n", n, n);
  if (!FitsOnGpu(3 * count)) {
    std::printf("  skipped: not enough GPU memory\n");
    return true;
  }
  const std::vector<float> a = RandomMatrix(count, options.seed);
  const std::vector<float> b = RandomMatrix(count, options.seed + 1);
  bool passed = true;

  std::vector<float> reference;
  const bool run_cpu = n <= options.cpu_limit;
  if (run_cpu) {
    const double ms = CpuMs([&] { CpuMatMul(a, b, n, n, n, &reference); });
    passed &= Report(options, {"matmul", "cpu", ms, -1.0});
  }

  DeviceBuffer gpu_a(count);
  DeviceBuffer gpu_b(count);
  DeviceBuffer gpu_c(count);
  gpu_a.Upload(a);
  gpu_b.Upload(b);

  const double naive_ms = MedianGpuMs(options.repeats, [&] {
    GpuMatMulNaive(gpu_a.data(), gpu_b.data(), gpu_c.data(), n, n, n);
  });
  const std::vector<float> naive = gpu_c.Download();
  const double naive_error = run_cpu ? MaxError(naive, reference) : -1.0;
  passed &= Report(options, {"matmul", "gpu_naive", naive_ms, naive_error});

  // Clear the output so a kernel that writes nothing cannot pass the check.
  CUDA_CHECK(cudaMemset(gpu_c.data(), 0, count * sizeof(float)));
  const double tiled_ms = MedianGpuMs(options.repeats, [&] {
    GpuMatMulTiled(gpu_a.data(), gpu_b.data(), gpu_c.data(), n, n, n,
                   options.tile);
  });
  // Without a CPU result, the two GPU versions check each other.
  const double tiled_error =
      MaxError(gpu_c.Download(), run_cpu ? reference : naive);
  passed &= Report(options, {"matmul", "gpu_tiled", tiled_ms, tiled_error});
  return passed;
}

bool RunAttention(const Options& options) {
  const int n = options.n;
  const int d = options.d;
  const std::size_t count = static_cast<std::size_t>(n) * d;
  const std::size_t square = static_cast<std::size_t>(n) * n;
  std::printf("\nSelf attention, n = %d, d = %d, %s\n", n, d,
              options.causal ? "causal" : "not causal");
  if (!FitsOnGpu(4 * count)) {
    std::printf("  skipped: not enough GPU memory\n");
    return true;
  }
  // Q and K come from the same embeddings, so equal tokens attend strongly to
  // each other. V is random.
  const std::vector<float> q =
      TokenEmbeddings(n, d, options.period, options.seed);
  const std::vector<float>& k = q;
  const std::vector<float> v = RandomMatrix(count, options.seed + 2);
  bool passed = true;

  std::vector<float> reference;
  const bool run_cpu = n <= options.cpu_limit;
  if (run_cpu) {
    const double ms =
        CpuMs([&] { CpuAttention(q, k, v, n, d, options.causal, &reference); });
    passed &= Report(options, {"attention", "cpu", ms, -1.0});
  }

  DeviceBuffer gpu_q(count);
  DeviceBuffer gpu_k(count);
  DeviceBuffer gpu_v(count);
  DeviceBuffer gpu_out(count);
  gpu_q.Upload(q);
  gpu_k.Upload(k);
  gpu_v.Upload(v);

  std::vector<float> materialized;
  if (FitsOnGpu(square + count)) {
    DeviceBuffer gpu_kt(count);
    DeviceBuffer gpu_weights(square);
    const double ms = MedianGpuMs(options.repeats, [&] {
      GpuAttentionMaterialized(gpu_q.data(), gpu_k.data(), gpu_v.data(),
                               gpu_kt.data(), gpu_weights.data(),
                               gpu_out.data(), n, d, options.causal,
                               options.tile);
    });
    materialized = gpu_out.Download();
    const double error = run_cpu ? MaxError(materialized, reference) : -1.0;
    passed &= Report(options, {"attention", "gpu_materialized", ms, error});
    if (!options.heatmap_path.empty()) {
      if (WriteHeatmapBmp(options.heatmap_path, gpu_weights.Download(), n)) {
        std::printf("  heatmap written to %s\n", options.heatmap_path.c_str());
      } else {
        std::fprintf(stderr, "Cannot write %s\n", options.heatmap_path.c_str());
        passed = false;
      }
    }
  } else {
    std::printf("  gpu_materialized   skipped: n x n weights need %.1f GB\n",
                square * sizeof(float) / 1e9);
  }

  CUDA_CHECK(cudaMemset(gpu_out.data(), 0, count * sizeof(float)));
  const double ms = MedianGpuMs(options.repeats, [&] {
    GpuAttentionStreaming(gpu_q.data(), gpu_k.data(), gpu_v.data(),
                          gpu_out.data(), n, d, options.causal);
  });
  const std::vector<float>& expected = run_cpu ? reference : materialized;
  const double error =
      expected.empty() ? -1.0 : MaxError(gpu_out.Download(), expected);
  passed &= Report(options, {"attention", "gpu_streaming", ms, error});

  std::printf("  extra GPU memory: materialized %.2f MB, streaming 0 MB\n",
              (square + count) * sizeof(float) / 1e6);
  return passed;
}

void PrintDevice() {
  cudaDeviceProp properties;
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  std::printf("GPU: %s (compute capability %d.%d, %.1f GB)\n", properties.name,
              properties.major, properties.minor,
              properties.totalGlobalMem / 1e9);
}

}  // namespace
}  // namespace miniattn

int main(int argc, char** argv) {
  miniattn::Options options;
  switch (miniattn::ParseOptions(argc, argv, &options)) {
    case miniattn::ParseStatus::kHelp:
      miniattn::PrintUsage(argv[0]);
      return EXIT_SUCCESS;
    case miniattn::ParseStatus::kError:
      miniattn::PrintUsage(argv[0]);
      return EXIT_FAILURE;
    case miniattn::ParseStatus::kOk:
      break;
  }
  miniattn::PrintDevice();
  bool passed = true;
  if (options.mode != "attention") passed &= miniattn::RunMatMul(options);
  if (options.mode != "matmul") passed &= miniattn::RunAttention(options);
  std::printf("\n%s\n", passed ? "All checks passed." : "SOME CHECKS FAILED.");
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
