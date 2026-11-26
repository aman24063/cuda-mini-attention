// GPU kernels, exposed as ordinary C++ functions. All pointers refer to GPU
// memory and all matrices are row major. Launches are asynchronous.
#ifndef SRC_GPU_KERNELS_H_
#define SRC_GPU_KERNELS_H_

namespace miniattn {

// c = a * b with one thread per output element, reading global memory only.
void GpuMatMulNaive(const float* a, const float* b, float* c, int m, int k,
                    int n);

// c = a * b using shared memory tiles. `tile` must be 8, 16 or 32.
void GpuMatMulTiled(const float* a, const float* b, float* c, int m, int k,
                    int n, int tile);

// Attention that stores the full n x n weight matrix.
//   k_transposed: scratch space, d x n.
//   weights:      n x n, receives the attention probabilities.
//   out:          n x d.
void GpuAttentionMaterialized(const float* q, const float* k, const float* v,
                              float* k_transposed, float* weights, float* out,
                              int n, int d, bool causal, int tile);

// Attention that never stores the weight matrix (online softmax).
// d must be a multiple of 32 and at most 128.
void GpuAttentionStreaming(const float* q, const float* k, const float* v,
                           float* out, int n, int d, bool causal);

}  // namespace miniattn

#endif  // SRC_GPU_KERNELS_H_
