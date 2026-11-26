# How it works, and why

## 1. The problem

1. A sequence has $n$ tokens. Each token has a query, key and value vector of
   length $d$, giving matrices $Q, K, V \in \mathbb{R}^{n\times d}$.
2. The score of query $i$ against key $j$ is
   $$s_{ij}=\frac{q_i\cdot k_j}{\sqrt d}$$
3. The $\sqrt d$ keeps scores from growing with $d$: if the components are
   independent with mean 0 and variance 1, then $q\cdot k$ has variance $d$.
4. The causal mask sets $s_{ij}=-\infty$ for $j>i$, so a token cannot see the
   future.
5. Weights and output are
   $$w_{ij}=\frac{e^{s_{ij}}}{\sum_{l} e^{s_{il}}},\qquad o_i=\sum_j w_{ij}v_j$$

## 2. Naive matrix multiply

1. $C_{ij}=\sum_{p=1}^{k} A_{ip}B_{pj}$, one thread per $(i,j)$.
2. Each thread reads $2k$ values from global memory.
3. Neighbouring threads read the same element of `a` and neighbouring elements
   of `b`, but successive reads of `b` jump by $n$ floats.
4. The same data is fetched by many threads. The hardware cache may hide part
   of this cost, so measure before claiming how slow it is.

## 3. Tiled matrix multiply

1. A block of $T\times T$ threads computes a $T\times T$ patch of $C$.
2. For each step along $k$, every thread loads one element of an `a` tile and
   one of a `b` tile into shared memory.
3. `__syncthreads()` after loading prevents reading a cell before it is written.
4. Each thread then does $T$ multiply-adds from shared memory.
5. `__syncthreads()` before the next load prevents overwriting a cell that a
   slower thread still needs.
6. Global reads per thread fall from $2k$ to about $2k/T$.
7. Cells outside the matrix are filled with zero, so any size works.
8. Shared memory used is $2T^2\times 4$ bytes: 512 B, 2 KB and 8 KB for
   $T=8,16,32$.
9. A larger tile reuses more data, but means more threads per block and a
   costlier barrier. The best value is found by measuring.

## 4. Materialized attention

1. Transpose $K$ on the GPU.
2. Tiled multiply: $S=QK^{\top}$.
3. Softmax each row with one block of 256 threads:
   1. each thread scans elements `tid, tid+256, ...` (coalesced),
   2. a tree reduction in shared memory finds the row maximum $m$ in
      $\log_2 256 = 8$ steps,
   3. each thread computes $e^{s-m}$ and a second reduction adds them,
   4. each thread divides by the sum and zeroes masked entries.
4. Subtracting $m$ avoids overflow and does not change the result, because the
   factor $e^{-m}$ cancels between numerator and denominator.
5. The reduction ends with an extra barrier: without it, the next reduction
   could overwrite `scratch[0]` while some thread is still reading it.
6. Tiled multiply: $O=WV$.
7. Cost: $n^2$ floats of weights. At $n=32768$ that is about 4.3 GB, at
   $n=65536$ about 17.2 GB.

## 5. Streaming attention

### 5.1 Online softmax

1. Keys are visited one at a time. Keep the running maximum $m$, the
   normaliser $z$ and the unnormalised output $a$:
   $$z=\sum_{seen} e^{s_l-m},\qquad a=\sum_{seen} e^{s_l-m}\,v_l$$
2. A new score $s$ arrives. Let $m'=\max(m,s)$ and $\alpha=e^{m-m'}$.
3. Every old term satisfies $e^{s_l-m'}=\alpha\, e^{s_l-m}$, therefore
   $$z'=\alpha z+e^{s-m'},\qquad a'=\alpha a+e^{s-m'}v$$
4. After the last key, $o=a/z$. This equals the ordinary softmax result, apart
   from floating point rounding.
5. Start: $m=-\infty$, $z=0$, $a=0$. The first key gives $\alpha=0$.

### 5.2 Mapping to the GPU

1. One block has 256 threads: 8 warps, one query per warp.
2. Lane $l$ owns dimensions $l, l+32, \dots$, so $d$ must be a multiple of 32.
   Its part of $q$ and $a$ fits in at most 4 variables each.
3. The block loads 32 keys and 32 values into shared memory together; all 8
   queries reuse them.
4. Each lane multiplies its dimensions. Five `__shfl_xor_sync` steps give
   every lane the full dot product.
5. All lanes of a warp hold the same $m$ and $z$, because they see the same
   scores.
6. With the causal mask a block stops at its last query. This skips about half
   of the work for long sequences.
7. The mask `break` depends only on the query and key, so a warp never splits
   around a shuffle.
8. Shared memory is $2\cdot 32\cdot d\cdot 4$ bytes: at most 32 KB.
9. Extra global memory beyond inputs and output: none.

## 6. Complexity

| Method | Arithmetic | Extra memory |
|--------|------------|--------------|
| materialized | $O(n^2 d)$ | $O(n^2 + nd)$ |
| streaming | $O(n^2 d)$ | none in global memory |

Streaming does **not** change the order of the arithmetic. It saves memory
traffic and storage. In this code the materialized multiplies also process the
masked half, while streaming skips most of it. Keep that in mind when comparing
causal timings, and compare with `--no-causal` as well.

## 7. Questions you should be able to answer

1. *Why two barriers in the tiled loop?* One separates writes from reads, the
   other separates reads from the next writes.
2. *What breaks if the first barrier is removed?* A race: threads may read old
   or uninitialised tile cells. The result may be wrong only some of the time.
3. *Why is the warm-up run discarded?* The first launch can include one-time
   setup costs.
4. *Why CUDA events instead of a CPU clock?* Launches are asynchronous; events
   time the work on the GPU.
5. *Why is the CPU reference in double?* So that the reference is more accurate
   than what it checks.
6. *Why compare with a tolerance?* Float addition is not associative, and the
   methods add in different orders.
7. *Why can small inputs be faster on the CPU?* Launch overhead and too little
   parallel work. Check your own numbers to see where the crossover is.
8. *What limits `d` to 128?* The fixed per-lane array size, and shared memory
   that grows linearly with `d`.
9. *How would you add multiple heads?* Split $d$ into $h$ parts and give each
   head its own scores and softmax, for example through another grid dimension.
10. *What would you improve next?* Register tiling for the multiply, multiple
    heads, 16-bit floats, comparison with cuBLAS.

## 8. Experiments to run yourself

Write your prediction first, then measure.

1. Tile 8, 16, 32 at `--n 2048`. Which wins, and why?
2. `--n 2047` against `--n 2048`. Does the naive version change?
3. Causal against `--no-causal` for streaming. Is the ratio near 2?
4. Double `n`. Does attention time grow about four times?
5. Change `d` from 32 to 128. Which method is more sensitive?
6. Remove one `__syncthreads()`, run `make test`, then restore it.
