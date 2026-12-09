# Custom Kernels — Thinking in Parallel

## The Problem

A sequential algorithm runs one step at a time. A GPU has tens of thousands of threads. Writing a kernel means asking: **how do I split this work so that thousands of threads cooperate, with minimal communication and minimal memory traffic?** A handful of parallel primitives (map, reduce, scan, tiled matmul, histogram) cover most of deep learning.

---

## 1. Grid → Block → Thread

A kernel launch defines a **grid** of **blocks**, each containing **threads**.

```
global_id = blockIdx.x × blockDim.x + threadIdx.x
2D: row = blockIdx.y × blockDim.y + threadIdx.y
    col = blockIdx.x × blockDim.x + threadIdx.x
```

- Threads in a block share **shared memory** and can synchronize (`__syncthreads()`).
- Blocks are independent and may run in any order. That's what makes kernels scale across GPUs with different SM counts.
- Number of blocks: `ceil(N / block_size)`. The last block needs a bounds check (`if (i < N)`).

→ `compute_thread_indices_1d/2d` in `implementation.py`

---

## 2. Parallel Reduction

Sum N numbers. Sequential: N−1 steps. Parallel tree: **log₂ N steps**.

```
step 1: x[i] += x[i + N/2]   for i < N/2
step 2: x[i] += x[i + N/4]   for i < N/4
...
```

- **Work:** O(N) total additions (same as sequential, so it's *work-efficient*)
- **Depth (span):** O(log N)

The naive version uses `x[2i·s] += x[2i·s + s]` (interleaved addressing). It causes warp divergence and bank conflicts. Sequential addressing (`x[i] += x[i + stride]`) keeps active threads contiguous.

→ `naive_parallel_reduction`, `work_efficient_reduction`

---

## 3. Prefix Sum (Scan) — Blelloch Algorithm

Exclusive scan: `out[i] = Σ_{j<i} x[j]`. It looks inherently sequential, but it isn't.

**Up-sweep (reduce):** build partial sums in a tree.
```
for d = 0 .. log N − 1:
    x[k + 2^{d+1} − 1] += x[k + 2^d − 1]   for k step 2^{d+1}
```
**Down-sweep:** set root to 0, then push sums back down.
```
for d = log N − 1 .. 0:
    t = x[k + 2^d − 1]
    x[k + 2^d − 1] = x[k + 2^{d+1} − 1]
    x[k + 2^{d+1} − 1] += t
```

Work O(N), depth O(2 log N). Scan underpins stream compaction, radix sort, sparse ops, and the **parallel scan in Mamba** (08.05).

→ `blelloch_scan_exclusive`

---

## 4. Tiled Matrix Multiplication

Naive matmul C = AB (all N×N): each output element reads a full row of A and column of B from global memory.

```
Global loads (naive) ≈ 2N³
```

**Tiling:** each block loads a T×T tile of A and B into shared memory, then every thread reuses it T times.

```
Global loads (tiled) ≈ 2N³ / T
Arithmetic intensity grows linearly with T
```

With T=32, global traffic drops by 32×. Real GEMM kernels add more levels: block tiles in shared memory, warp tiles, register tiles, and tensor cores.

→ `tiled_matmul_with_memory_count`

---

## 5. Histogram and Atomics

Many threads incrementing the same bin need **atomic operations**, which serialize on contention.

**Privatization:** each block builds a private histogram in shared memory (fast atomics, little contention), then merges into global memory once.

```
Global atomics (naive)      = N
Global atomics (privatized) = num_blocks × num_bins
```

This pattern of doing local work first and merging globally once appears everywhere, including in gradient accumulation and AllReduce (09.06).

→ `naive_histogram`, `privatized_histogram`

---

## 6. Triton

Writing CUDA C++ means handling threads, shared memory, and synchronization by hand. **Triton** (OpenAI) lets you program at the **block level**: you write operations on tiles (`tl.load`, `tl.dot`, `tl.sum`), and the compiler handles thread mapping, coalescing and shared memory.

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)
```

`torch.compile` (Inductor) generates Triton kernels automatically.

---

## Connection to the Code

- `implementation.py` simulates each primitive in NumPy and counts operations and memory transactions.
- `model.py` implements vector add, fused softmax, tiled matmul and fused LayerNorm in Triton, with PyTorch fallbacks.
- `train.py` benchmarks the custom kernels against PyTorch and cuBLAS and checks correctness.

## Key References

- Harris, *Optimizing Parallel Reduction in CUDA* (NVIDIA)
- Blelloch (1990) — *Prefix Sums and Their Applications*
- Kirk & Hwu — *Programming Massively Parallel Processors*
- Tillet, Kung, Cox (2019) — *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*
- Triton tutorials: triton-lang.org
