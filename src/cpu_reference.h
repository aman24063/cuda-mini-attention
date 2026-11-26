// Single threaded CPU versions, used as the correctness reference.
#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include <vector>

namespace miniattn {

// Computes c = a * b. All matrices are row major: a is m x k, b is k x n.
void CpuMatMul(const std::vector<float>& a, const std::vector<float>& b, int m,
               int k, int n, std::vector<float>* c);

// Computes softmax(q * k^T / sqrt(d)) * v, where q, k and v are n x d.
void CpuAttention(const std::vector<float>& q, const std::vector<float>& k,
                  const std::vector<float>& v, int n, int d, bool causal,
                  std::vector<float>* out);

}  // namespace miniattn

#endif  // SRC_CPU_REFERENCE_H_
