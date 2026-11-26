#include "gpu_kernels.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

#include "cuda_utils.h"

namespace miniattn {
namespace {

constexpr int kNaiveBlock = 16;      // 16 x 16 threads per block.
constexpr int kReduceThreads = 256;  // Must be a power of two.
constexpr int kWarpSize = 32;
constexpr int kQueriesPerBlock = 8;  // One warp per query.
constexpr int kKeyTile = 32;         // Keys held in shared memory at a time.
constexpr int kMaxDim = 128;
constexpr int kMaxDimsPerLane = kMaxDim / kWarpSize;

// Number of blocks of width `size` needed to cover `n` elements.
inline int DivUp(int n, int size) { return (n + size - 1) / size; }

// ---------------------------------------------------------------------------
// Matrix multiply
// ---------------------------------------------------------------------------

__global__ void MatMulNaiveKernel(const float* a, const float* b, float* c,
                                  int m, int k, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) return;
  float sum = 0.0f;
  for (int p = 0; p < k; ++p) {
    // a is read along a row, but b is read down a column (stride n).
    sum += a[static_cast<size_t>(row) * k + p] *
           b[static_cast<size_t>(p) * n + col];
  }
  c[static_cast<size_t>(row) * n + col] = sum;
}

template <int kTile>
__global__ void MatMulTiledKernel(const float* a, const float* b, float* c,
                                  int m, int k, int n) {
  __shared__ float a_tile[kTile][kTile];
  __shared__ float b_tile[kTile][kTile];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * kTile + ty;
  const int col = blockIdx.x * kTile + tx;
  float sum = 0.0f;

  for (int start = 0; start < k; start += kTile) {
    // Each thread loads one element of each tile. Cells outside the matrix are
    // zero, so sizes that are not multiples of kTile still work. Both loads
    // are coalesced because tx is the fastest moving index.
    a_tile[ty][tx] = (row < m && start + tx < k)
                         ? a[static_cast<size_t>(row) * k + start + tx]
                         : 0.0f;
    b_tile[ty][tx] = (col < n && start + ty < k)
                         ? b[static_cast<size_t>(start + ty) * n + col]
                         : 0.0f;
    // Nobody may read the tiles until every thread has written its element.
    __syncthreads();
    for (int p = 0; p < kTile; ++p) sum += a_tile[ty][p] * b_tile[p][tx];
    // Nobody may overwrite the tiles until every thread has finished reading.
    __syncthreads();
  }
  if (row < m && col < n) c[static_cast<size_t>(row) * n + col] = sum;
}

template <int kTile>
void LaunchTiled(const float* a, const float* b, float* c, int m, int k,
                 int n) {
  const dim3 block(kTile, kTile);
  const dim3 grid(DivUp(n, kTile), DivUp(m, kTile));
  MatMulTiledKernel<kTile><<<grid, block>>>(a, b, c, m, k, n);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Materialized attention
// ---------------------------------------------------------------------------

__global__ void TransposeKernel(const float* in, float* out, int rows,
                                int cols) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || col >= cols) return;
  out[static_cast<size_t>(col) * rows + row] =
      in[static_cast<size_t>(row) * cols + col];
}

// Tree reduction over all threads of the block: returns the maximum.
__device__ float BlockMax(float value, float* scratch) {
  const int tid = threadIdx.x;
  scratch[tid] = value;
  __syncthreads();
  for (int stride = kReduceThreads / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
    }
    __syncthreads();
  }
  const float result = scratch[0];
  // Keeps the next reduction from overwriting scratch[0] before all have read.
  __syncthreads();
  return result;
}

// Tree reduction over all threads of the block: returns the sum.
__device__ float BlockSum(float value, float* scratch) {
  const int tid = threadIdx.x;
  scratch[tid] = value;
  __syncthreads();
  for (int stride = kReduceThreads / 2; stride > 0; stride /= 2) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

// In place scaled softmax, one block per row of the score matrix.
__global__ void SoftmaxRowsKernel(float* scores, int n, float scale,
                                  bool causal) {
  __shared__ float scratch[kReduceThreads];
  const int row = blockIdx.x;
  const int visible = causal ? row + 1 : n;
  float* line = scores + static_cast<size_t>(row) * n;

  float local_max = -INFINITY;
  for (int j = threadIdx.x; j < visible; j += kReduceThreads) {
    local_max = fmaxf(local_max, line[j] * scale);
  }
  const float row_max = BlockMax(local_max, scratch);

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < visible; j += kReduceThreads) {
    const float weight = expf(line[j] * scale - row_max);
    line[j] = weight;
    local_sum += weight;
  }
  const float row_sum = BlockSum(local_sum, scratch);

  // Normalise the visible entries and zero the masked ones.
  for (int j = threadIdx.x; j < n; j += kReduceThreads) {
    line[j] = j < visible ? line[j] / row_sum : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// Streaming attention
// ---------------------------------------------------------------------------

// Sum of `value` over the 32 lanes of a warp; every lane receives the total.
__device__ float WarpSum(float value) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffff, value, offset);
  }
  return value;
}

// One block handles 8 queries, one warp each. Lane l of a warp owns embedding
// dimensions l, l + 32, ... of its query and of its output vector.
__global__ void AttentionStreamingKernel(const float* q, const float* k,
                                         const float* v, float* out, int n,
                                         int d, bool causal) {
  extern __shared__ float shared[];
  float* k_tile = shared;                 // kKeyTile x d
  float* v_tile = shared + kKeyTile * d;  // kKeyTile x d

  const int tid = threadIdx.x;
  const int lane = tid % kWarpSize;
  const int first_query = blockIdx.x * kQueriesPerBlock;
  const int query = first_query + tid / kWarpSize;
  const bool active = query < n;
  const int dims = d / kWarpSize;  // Dimensions owned by each lane.
  const float scale = 1.0f / sqrtf(static_cast<float>(d));

  float q_part[kMaxDimsPerLane];
  float acc[kMaxDimsPerLane];
  for (int s = 0; s < dims; ++s) {
    q_part[s] = active
                    ? q[static_cast<size_t>(query) * d + s * kWarpSize + lane]
                    : 0.0f;
    acc[s] = 0.0f;
  }
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  // With a causal mask, no query in this block looks past its last query.
  const int key_end = causal ? min(n, first_query + kQueriesPerBlock) : n;

  for (int start = 0; start < key_end; start += kKeyTile) {
    const int count = min(kKeyTile, key_end - start);
    // The whole block cooperates to load the next tile of keys and values.
    for (int i = tid; i < count * d; i += blockDim.x) {
      const size_t source = static_cast<size_t>(start) * d + i;
      k_tile[i] = k[source];
      v_tile[i] = v[source];
    }
    __syncthreads();

    for (int t = 0; active && t < count; ++t) {
      // `query` is the same for every lane, so a warp never diverges here.
      if (causal && start + t > query) break;
      float partial = 0.0f;
      for (int s = 0; s < dims; ++s) {
        partial += q_part[s] * k_tile[t * d + s * kWarpSize + lane];
      }
      const float score = WarpSum(partial) * scale;

      // Online softmax: if a larger score appears, rescale what has been
      // accumulated so far to the new maximum.
      const float new_max = fmaxf(running_max, score);
      const float correction = expf(running_max - new_max);
      const float weight = expf(score - new_max);
      running_sum = running_sum * correction + weight;
      for (int s = 0; s < dims; ++s) {
        acc[s] =
            acc[s] * correction + weight * v_tile[t * d + s * kWarpSize + lane];
      }
      running_max = new_max;
    }
    __syncthreads();
  }

  if (!active) return;
  for (int s = 0; s < dims; ++s) {
    out[static_cast<size_t>(query) * d + s * kWarpSize + lane] =
        acc[s] / running_sum;
  }
}

}  // namespace

void GpuMatMulNaive(const float* a, const float* b, float* c, int m, int k,
                    int n) {
  const dim3 block(kNaiveBlock, kNaiveBlock);
  const dim3 grid(DivUp(n, kNaiveBlock), DivUp(m, kNaiveBlock));
  MatMulNaiveKernel<<<grid, block>>>(a, b, c, m, k, n);
  CUDA_CHECK(cudaGetLastError());
}

void GpuMatMulTiled(const float* a, const float* b, float* c, int m, int k,
                    int n, int tile) {
  switch (tile) {
    case 8:
      LaunchTiled<8>(a, b, c, m, k, n);
      break;
    case 32:
      LaunchTiled<32>(a, b, c, m, k, n);
      break;
    default:
      LaunchTiled<16>(a, b, c, m, k, n);
      break;
  }
}

void GpuAttentionMaterialized(const float* q, const float* k, const float* v,
                              float* k_transposed, float* weights, float* out,
                              int n, int d, bool causal, int tile) {
  // Step 1: transpose K (n x d becomes d x n).
  const dim3 block(kNaiveBlock, kNaiveBlock);
  const dim3 grid(DivUp(d, kNaiveBlock), DivUp(n, kNaiveBlock));
  TransposeKernel<<<grid, block>>>(k, k_transposed, n, d);
  CUDA_CHECK(cudaGetLastError());
  // Step 2: scores = Q * K^T.
  GpuMatMulTiled(q, k_transposed, weights, n, d, n, tile);
  // Step 3: scale, mask and softmax each row.
  const float scale = 1.0f / sqrtf(static_cast<float>(d));
  SoftmaxRowsKernel<<<n, kReduceThreads>>>(weights, n, scale, causal);
  CUDA_CHECK(cudaGetLastError());
  // Step 4: out = weights * V.
  GpuMatMulTiled(weights, v, out, n, n, d, tile);
}

void GpuAttentionStreaming(const float* q, const float* k, const float* v,
                           float* out, int n, int d, bool causal) {
  const size_t shared_bytes = 2 * kKeyTile * d * sizeof(float);
  const int threads = kQueriesPerBlock * kWarpSize;
  AttentionStreamingKernel<<<DivUp(n, kQueriesPerBlock), threads,
                             shared_bytes>>>(q, k, v, out, n, d, causal);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace miniattn
