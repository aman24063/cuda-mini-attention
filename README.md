# Mini Attention: matrix multiply and transformer attention in CUDA

Language models spend much of their time in matrix multiplies and in
**attention**:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}+M\right)V$$

This project writes both from scratch in CUDA C++ (no cuBLAS, no ML framework),
checks them against a CPU reference and measures them.

| Method             | What it does                                   | GPU features used |
|--------------------|------------------------------------------------|-------------------|
| `cpu`              | single threaded reference                      | none |
| `gpu_naive`        | matrix multiply, one thread per output         | 2D grid |
| `gpu_tiled`        | matrix multiply on shared memory tiles         | `__shared__`, `__syncthreads` |
| `gpu_materialized` | attention that stores the n x n weight matrix  | transpose, tiled multiply, block reductions |
| `gpu_streaming`    | attention without the n x n matrix             | dynamic shared memory, warp shuffles, online softmax |

## Requirements

* An NVIDIA GPU with its driver.
* The CUDA Toolkit (`nvcc`), a supported host C++ compiler and GNU `make`.

The Coursera CUDA lab environment normally provides these. Check with
`nvidia-smi` and `nvcc --version`. To install on your own machine, follow
NVIDIA's guide for your operating system:
<https://docs.nvidia.com/cuda/>. No other libraries are needed.

## Build

```sh
make                 # builds build/mini_attention
make STD=c++17       # use this if your CUDA version rejects C++14
make NVCC=/usr/local/cuda/bin/nvcc   # if nvcc is not on PATH
make clean
```

## Run

```sh
./build/mini_attention                                   # both experiments
./build/mini_attention --mode matmul --n 2048 --tile 32
./build/mini_attention --mode attention --n 65536 --cpu-limit 0
./build/mini_attention --mode attention --n 64 --period 8 --heatmap map.bmp
make test            # correctness tests
make artifacts       # creates artifacts.tar.gz (proof of execution)
```

| Option          | Meaning                                  | Default |
|-----------------|------------------------------------------|---------|
| `--mode M`      | `matmul`, `attention` or `all`           | `all` |
| `--n N`         | matrix size / sequence length            | 1024 |
| `--d D`         | embedding size: 32, 64, 96 or 128        | 64 |
| `--tile T`      | matrix multiply tile: 8, 16 or 32        | 16 |
| `--repeats R`   | timed runs; the median is reported       | 5 |
| `--cpu-limit L` | skip the CPU reference when n > L        | 4096 |
| `--period P`    | number of distinct tokens in the input   | 16 |
| `--seed S`      | random seed                              | 42 |
| `--no-causal`   | allow attention to future tokens         | off |
| `--csv FILE`    | append timings to a CSV file             | none |
| `--heatmap F`   | save attention weights as BMP (n <= 1024)| none |

The program exits with a non-zero code if any check fails.

## Reading the output

* GPU times cover kernel execution only (CUDA events, one warm-up run, median
  of `--repeats`). Host to device copies are **not** included.
* The CPU time is a single run on one core without hand-written SIMD. It is a
  correctness reference, not the best a CPU can do.
* `max error` is the largest `|x - ref| / max(1, |ref|)`; the limit is 1e-3.
  The reference is the CPU result when `n <= --cpu-limit`, otherwise another
  GPU method. A line without `PASS` was not compared with anything.

## Input data

Matrix multiply uses uniform random values. Attention uses a synthetic token
sequence that repeats every `--period` positions, with Q = K, so each token
attends mostly to earlier copies of itself. In the heatmap (rows are queries,
columns are keys, each row scaled to its own maximum) this appears as diagonal
stripes. With the causal mask the upper right triangle is black.

## Limitations

* A single attention head, forward pass only, 32-bit floats.
* This is a teaching implementation. Optimised libraries such as cuBLAS are
  expected to be much faster.
* Streaming attention follows the idea of FlashAttention (Dao et al., 2022,
  <https://arxiv.org/abs/2205.14135>) in a much simpler form.

## Layout

```
src/main.cc            experiments, timing, reporting
src/options.*          command line parsing
src/cpu_reference.*    CPU versions
src/gpu_kernels.*      all CUDA kernels
src/cuda_utils.h       error check, memory and timer wrappers
src/utils.*            test data, error measure, BMP writer
scripts/               tests and artifact collection
docs/                  design explanation and demo outline
```

Code formatted with `clang-format --style=Google`.
