#include "cpu_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace miniattn {

void CpuMatMul(const std::vector<float>& a, const std::vector<float>& b, int m,
               int k, int n, std::vector<float>* c) {
  // Double accumulators keep the reference more accurate than the code under
  // test. The i-p-j loop order walks b and the result along rows, which is
  // friendly to the CPU cache.
  std::vector<double> row(n);
  c->assign(static_cast<std::size_t>(m) * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    std::fill(row.begin(), row.end(), 0.0);
    for (int p = 0; p < k; ++p) {
      const double a_ip = a[static_cast<std::size_t>(i) * k + p];
      const float* b_row = &b[static_cast<std::size_t>(p) * n];
      for (int j = 0; j < n; ++j) row[j] += a_ip * b_row[j];
    }
    for (int j = 0; j < n; ++j) {
      (*c)[static_cast<std::size_t>(i) * n + j] = static_cast<float>(row[j]);
    }
  }
}

void CpuAttention(const std::vector<float>& q, const std::vector<float>& k,
                  const std::vector<float>& v, int n, int d, bool causal,
                  std::vector<float>* out) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  std::vector<double> scores(n);
  std::vector<double> accumulator(d);
  out->assign(static_cast<std::size_t>(n) * d, 0.0f);
  for (int i = 0; i < n; ++i) {
    // With a causal mask, query i only sees keys 0..i.
    const int visible = causal ? i + 1 : n;
    double max_score = -INFINITY;
    for (int j = 0; j < visible; ++j) {
      double dot = 0.0;
      for (int c = 0; c < d; ++c) {
        dot += static_cast<double>(q[static_cast<std::size_t>(i) * d + c]) *
               k[static_cast<std::size_t>(j) * d + c];
      }
      scores[j] = dot * scale;
      max_score = std::max(max_score, scores[j]);
    }
    // Subtracting the maximum prevents overflow and leaves softmax unchanged.
    double total = 0.0;
    std::fill(accumulator.begin(), accumulator.end(), 0.0);
    for (int j = 0; j < visible; ++j) {
      const double weight = std::exp(scores[j] - max_score);
      total += weight;
      for (int c = 0; c < d; ++c) {
        accumulator[c] += weight * v[static_cast<std::size_t>(j) * d + c];
      }
    }
    for (int c = 0; c < d; ++c) {
      (*out)[static_cast<std::size_t>(i) * d + c] =
          static_cast<float>(accumulator[c] / total);
    }
  }
}

}  // namespace miniattn
