"""
Custom GPU Kernels — From Scratch in NumPy
==========================================

Simulates the core algorithms behind GPU kernel programming without
requiring actual GPU hardware. Every parallel pattern is implemented
sequentially in NumPy but structured exactly as a real CUDA/Triton
kernel would execute it, making the parallelism explicit.

Topics covered:
1. Grid-Block-Thread hierarchy and index computation
2. Parallel reduction (naive and work-efficient)
3. Parallel prefix sum (Blelloch scan)
4. Tiled matrix multiplication with shared memory
5. Parallel histogram with privatization

Each section counts memory transactions and operations to show
why these patterns matter for GPU performance.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


# =============================================================================
# PART 1: Grid-Block-Thread Hierarchy
# =============================================================================
# A GPU kernel launches on a GRID of BLOCKS, each containing THREADS.
# The programmer specifies grid dimensions and block dimensions.
# Each thread computes its unique global ID from its block index and
# thread index within that block.

@dataclass
class Dim3:
    """CUDA dim3 — dimensions for grid or block."""
    x: int = 1
    y: int = 1
    z: int = 1


def compute_thread_indices_1d(grid_dim: Dim3, block_dim: Dim3) -> np.ndarray:
    """
    Simulate 1D kernel launch: each thread computes its global ID.

    In CUDA:
        int tid = blockIdx.x * blockDim.x + threadIdx.x;

    Returns array of all global thread IDs in execution order.
    """
    total_threads = grid_dim.x * block_dim.x
    global_ids = np.zeros(total_threads, dtype=np.int32)

    for block_idx_x in range(grid_dim.x):
        for thread_idx_x in range(block_dim.x):
            global_id = block_idx_x * block_dim.x + thread_idx_x
            global_ids[block_idx_x * block_dim.x + thread_idx_x] = global_id

    return global_ids


def compute_thread_indices_2d(grid_dim: Dim3, block_dim: Dim3) -> np.ndarray:
    """
    Simulate 2D kernel launch: each thread gets a (row, col) index.

    In CUDA:
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;

    Returns (total_rows, total_cols) array where entry [r,c] = (r, c).
    """
    total_rows = grid_dim.y * block_dim.y
    total_cols = grid_dim.x * block_dim.x
    row_ids = np.zeros((total_rows, total_cols), dtype=np.int32)
    col_ids = np.zeros((total_rows, total_cols), dtype=np.int32)

    for block_y in range(grid_dim.y):
        for block_x in range(grid_dim.x):
            for thread_y in range(block_dim.y):
                for thread_x in range(block_dim.x):
                    row = block_y * block_dim.y + thread_y
                    col = block_x * block_dim.x + thread_x
                    row_ids[row, col] = row
                    col_ids[row, col] = col

    return row_ids, col_ids


def demo_thread_hierarchy():
    """Show how thread indices map to data elements."""
    print("=" * 60)
    print("PART 1: Grid-Block-Thread Hierarchy")
    print("=" * 60)

    # 1D launch: 4 blocks of 8 threads = 32 threads total
    grid_1d = Dim3(x=4)
    block_1d = Dim3(x=8)
    ids_1d = compute_thread_indices_1d(grid_1d, block_1d)
    print(f"\n1D Launch: grid=({grid_1d.x},), block=({block_1d.x},)")
    print(f"  Total threads: {grid_1d.x * block_1d.x}")
    print(f"  Global IDs: {ids_1d}")
    print(f"  Block 0 threads: {ids_1d[:block_1d.x]}")
    print(f"  Block 3 threads: {ids_1d[3*block_1d.x:4*block_1d.x]}")

    # 2D launch: 2x2 grid of 4x4 blocks = 64 threads covering 8x8 matrix
    grid_2d = Dim3(x=2, y=2)
    block_2d = Dim3(x=4, y=4)
    rows, cols = compute_thread_indices_2d(grid_2d, block_2d)
    print(f"\n2D Launch: grid=({grid_2d.x},{grid_2d.y}), block=({block_2d.x},{block_2d.y})")
    print(f"  Total threads: {grid_2d.x * grid_2d.y * block_2d.x * block_2d.y}")
    print(f"  Covers matrix of size: {rows.shape}")
    print(f"  Thread (0,0) of block (1,1) -> row={block_2d.y}, col={block_2d.x}")

    # Practical example: vector addition
    N = 1000
    threads_per_block = 256
    num_blocks = (N + threads_per_block - 1) // threads_per_block
    print(f"\nVector add (N={N}): {num_blocks} blocks x {threads_per_block} threads")
    print(f"  {num_blocks * threads_per_block - N} threads will be idle (bounds check needed)")


# =============================================================================
# PART 2: Parallel Reduction
# =============================================================================
# Reduction: combine N elements into 1 (sum, max, min, etc.)
# Sequential: O(N) time. Parallel: O(log N) steps, O(N) total work.
#
# Naive parallel reduction: each step, half the active threads add their
# neighbor's value. log2(N) steps, but divergent warps in early steps.
#
# Work-efficient reduction: two phases. First reduce to partial sums
# within each warp, then reduce partial sums across warps.

def naive_parallel_reduction(data: np.ndarray) -> Tuple[float, dict]:
    """
    Naive tree reduction: at step k, thread i is active if i % 2^(k+1) == 0,
    and it adds the element at offset 2^k.

    Returns (result, stats) where stats tracks operations per step.
    """
    n = len(data)
    buf = data.astype(np.float64).copy()
    stats = {"steps": 0, "operations": [], "active_threads": []}

    stride = 1
    while stride < n:
        ops_this_step = 0
        active = 0
        for i in range(0, n, stride * 2):
            if i + stride < n:
                buf[i] += buf[i + stride]
                ops_this_step += 1
                active += 1
        stats["steps"] += 1
        stats["operations"].append(ops_this_step)
        stats["active_threads"].append(active)
        stride *= 2

    return buf[0], stats


def work_efficient_reduction(data: np.ndarray) -> Tuple[float, dict]:
    """
    Work-efficient parallel reduction using sequential addressing.

    At each step, threads with consecutive IDs do the work (no divergence):
        stride starts at n//2 and halves each step.
        thread i adds data[i] += data[i + stride]

    Same total operations as naive, but better warp utilization because
    active threads are contiguous (threads 0..active-1), not strided.
    """
    n = len(data)
    buf = data.astype(np.float64).copy()
    stats = {"steps": 0, "operations": [], "active_threads": []}

    stride = n // 2
    while stride > 0:
        ops_this_step = 0
        for i in range(stride):
            if i + stride < n:
                buf[i] += buf[i + stride]
                ops_this_step += 1
        stats["steps"] += 1
        stats["operations"].append(ops_this_step)
        stats["active_threads"].append(ops_this_step)
        stride //= 2

    return buf[0], stats


def demo_parallel_reduction():
    """Compare naive vs work-efficient parallel reduction."""
    print("\n" + "=" * 60)
    print("PART 2: Parallel Reduction")
    print("=" * 60)

    N = 1024
    data = np.random.randn(N).astype(np.float32)
    reference = np.sum(data)

    result_naive, stats_naive = naive_parallel_reduction(data)
    result_efficient, stats_efficient = work_efficient_reduction(data)

    print(f"\nReducing {N} elements (sum):")
    print(f"  NumPy reference:    {reference:.6f}")
    print(f"  Naive reduction:    {result_naive:.6f} (error: {abs(result_naive - reference):.2e})")
    print(f"  Efficient reduction:{result_efficient:.6f} (error: {abs(result_efficient - reference):.2e})")

    print(f"\nNaive reduction: {stats_naive['steps']} steps")
    print(f"  Operations per step: {stats_naive['operations'][:5]}... (total: {sum(stats_naive['operations'])})")
    print(f"  Active threads step 0: {stats_naive['active_threads'][0]} / {N}")
    print(f"  Active threads step 9: {stats_naive['active_threads'][9] if len(stats_naive['active_threads']) > 9 else 'N/A'} / {N}")

    print(f"\nWork-efficient reduction: {stats_efficient['steps']} steps")
    print(f"  Operations per step: {stats_efficient['operations'][:5]}... (total: {sum(stats_efficient['operations'])})")
    print(f"  Key advantage: active threads are CONTIGUOUS (0..{stats_efficient['active_threads'][0]-1})")
    print(f"  Naive has STRIDED active threads (0, 2, 4, ...) -> warp divergence")


# =============================================================================
# PART 3: Parallel Prefix Sum (Blelloch Scan)
# =============================================================================
# Prefix sum (scan): given [a0, a1, a2, a3, ...], produce:
#   Exclusive: [0, a0, a0+a1, a0+a1+a2, ...]
#   Inclusive:  [a0, a0+a1, a0+a1+a2, ...]
#
# Sequential scan is O(N). Blelloch parallel scan uses two phases:
#   Up-sweep (reduce): build partial sums bottom-up in O(log N) steps
#   Down-sweep: propagate prefix sums top-down in O(log N) steps
# Total: O(N) work in O(log N) parallel steps.

def blelloch_scan_exclusive(data: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    Blelloch exclusive scan (parallel prefix sum).

    Up-sweep phase: build a reduction tree in-place.
    Down-sweep phase: traverse the tree to compute prefix sums.

    Returns (scan_result, stats).
    """
    n = len(data)
    assert n & (n - 1) == 0, "Length must be power of 2"
    buf = data.astype(np.float64).copy()
    stats = {"up_sweep_ops": 0, "down_sweep_ops": 0}

    # Up-sweep (reduce phase)
    stride = 1
    while stride < n:
        step_stride = stride * 2
        for i in range(stride - 1, n - 1, step_stride):
            buf[i + stride] += buf[i]
            stats["up_sweep_ops"] += 1
        stride *= 2

    # Set last element to identity (0 for addition)
    buf[n - 1] = 0.0

    # Down-sweep phase
    stride = n // 2
    while stride > 0:
        step_stride = stride * 2
        for i in range(stride - 1, n - 1, step_stride):
            temp = buf[i]
            buf[i] = buf[i + stride]
            buf[i + stride] += temp
            stats["down_sweep_ops"] += 1
        stride //= 2

    return buf, stats


def inclusive_from_exclusive(exclusive_scan: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Convert exclusive scan to inclusive: inclusive[i] = exclusive[i] + original[i]."""
    return exclusive_scan + original


def demo_prefix_sum():
    """Demonstrate Blelloch parallel scan algorithm."""
    print("\n" + "=" * 60)
    print("PART 3: Parallel Prefix Sum (Blelloch Scan)")
    print("=" * 60)

    # Small example for visualization
    data_small = np.array([3, 1, 7, 0, 4, 1, 6, 3], dtype=np.float64)
    exclusive, _ = blelloch_scan_exclusive(data_small)
    inclusive = inclusive_from_exclusive(exclusive, data_small)
    reference_inclusive = np.cumsum(data_small)
    reference_exclusive = np.concatenate([[0], np.cumsum(data_small)[:-1]])

    print(f"\nInput:          {data_small.astype(int)}")
    print(f"Exclusive scan: {exclusive.astype(int)}")
    print(f"  Reference:    {reference_exclusive.astype(int)}")
    print(f"Inclusive scan: {inclusive.astype(int)}")
    print(f"  Reference:    {reference_inclusive.astype(int)}")

    # Larger benchmark
    N = 1024
    data_large = np.random.randint(0, 10, size=N).astype(np.float64)
    result, stats = blelloch_scan_exclusive(data_large)
    reference = np.concatenate([[0], np.cumsum(data_large)[:-1]])
    error = np.max(np.abs(result - reference))

    print(f"\nBlelloch scan on {N} elements:")
    print(f"  Up-sweep operations:   {stats['up_sweep_ops']}")
    print(f"  Down-sweep operations: {stats['down_sweep_ops']}")
    print(f"  Total operations:      {stats['up_sweep_ops'] + stats['down_sweep_ops']}")
    print(f"  Parallel steps:        {2 * int(np.log2(N))} (2 * log2({N}))")
    print(f"  Sequential would need: {N - 1} operations in {N - 1} steps")
    print(f"  Max error vs NumPy:    {error:.2e}")

    # Applications
    print("\n  Scan is THE fundamental GPU primitive. Used in:")
    print("    - Sorting (radix sort uses scan for scatter)")
    print("    - Stream compaction (filter elements)")
    print("    - Sparse matrix operations")
    print("    - Histogram equalization")
    print("    - Run-length encoding")


# =============================================================================
# PART 4: Tiled Matrix Multiplication
# =============================================================================
# Standard matmul: C[i,j] = sum_k A[i,k] * B[k,j]
# Naive GPU: each thread loads A[i,:] and B[:,j] from GLOBAL memory.
#   For MxM matrices: 2*M global loads per output element, M^2 outputs -> 2*M^3 loads.
#
# Tiled matmul: load TILE_SIZE x TILE_SIZE blocks into SHARED memory,
#   compute partial products from shared memory (fast), advance to next tile.
#   Global loads: 2*M^3/TILE_SIZE (reduced by factor of TILE_SIZE).

@dataclass
class TiledMatmulStats:
    global_loads_naive: int
    global_loads_tiled: int
    shared_loads_tiled: int
    tile_size: int
    reduction_factor: float


def naive_matmul_with_memory_count(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Naive matmul simulating per-thread global memory access.
    Each thread computing C[i,j] loads entire row A[i,:] and column B[:,j].
    """
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    global_loads = 0

    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]
                global_loads += 2  # one load from A, one from B
    return C, global_loads


def tiled_matmul_with_memory_count(
    A: np.ndarray, B: np.ndarray, tile_size: int = 16
) -> Tuple[np.ndarray, TiledMatmulStats]:
    """
    Tiled matmul simulating shared memory usage.

    For each tile:
      1. All threads in a block cooperatively load a tile of A and B
         from global memory into shared memory (tile_size^2 loads each).
      2. Each thread computes partial dot product using shared memory
         (tile_size loads from shared memory, which is ~15x faster).
      3. Advance to the next tile along the K dimension.

    Global memory loads reduced by factor of tile_size compared to naive.
    """
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)

    global_loads = 0
    shared_loads = 0
    num_tiles_k = (K + tile_size - 1) // tile_size

    for tile_row in range(0, M, tile_size):
        for tile_col in range(0, N, tile_size):
            # Accumulator for this output tile
            acc = np.zeros((min(tile_size, M - tile_row),
                            min(tile_size, N - tile_col)), dtype=A.dtype)

            for t in range(num_tiles_k):
                tk = t * tile_size
                # Load tiles into "shared memory" (global -> shared)
                a_tile_rows = min(tile_size, M - tile_row)
                a_tile_cols = min(tile_size, K - tk)
                b_tile_rows = min(tile_size, K - tk)
                b_tile_cols = min(tile_size, N - tile_col)

                A_shared = A[tile_row:tile_row + a_tile_rows, tk:tk + a_tile_cols]
                B_shared = B[tk:tk + b_tile_rows, tile_col:tile_col + b_tile_cols]
                global_loads += A_shared.size + B_shared.size

                # Compute using shared memory (fast)
                acc[:a_tile_rows, :b_tile_cols] += A_shared[:, :min(a_tile_cols, b_tile_rows)] @ B_shared[:min(a_tile_cols, b_tile_rows), :]
                shared_loads += a_tile_rows * b_tile_cols * min(a_tile_cols, b_tile_rows) * 2

            C[tile_row:tile_row + acc.shape[0],
              tile_col:tile_col + acc.shape[1]] = acc

    naive_global = 2 * M * N * K
    stats = TiledMatmulStats(
        global_loads_naive=naive_global,
        global_loads_tiled=global_loads,
        shared_loads_tiled=shared_loads,
        tile_size=tile_size,
        reduction_factor=naive_global / max(global_loads, 1)
    )
    return C, stats


def demo_tiled_matmul():
    """Compare naive vs tiled matmul memory access patterns."""
    print("\n" + "=" * 60)
    print("PART 4: Tiled Matrix Multiplication")
    print("=" * 60)

    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    reference = A @ B

    # Naive
    C_naive, naive_loads = naive_matmul_with_memory_count(A, B)
    error_naive = np.max(np.abs(C_naive - reference))

    print(f"\nMatrix multiply: ({M}x{K}) @ ({K}x{N})")
    print(f"\nNaive (every thread loads from global memory):")
    print(f"  Global memory loads: {naive_loads:,}")
    print(f"  Max error: {error_naive:.2e}")

    # Tiled with different tile sizes
    for ts in [8, 16, 32]:
        C_tiled, stats = tiled_matmul_with_memory_count(A, B, tile_size=ts)
        error_tiled = np.max(np.abs(C_tiled - reference))
        print(f"\nTiled (TILE_SIZE={ts}):")
        print(f"  Global memory loads: {stats.global_loads_tiled:,}")
        print(f"  Shared memory loads: {stats.shared_loads_tiled:,}")
        print(f"  Global load reduction: {stats.reduction_factor:.1f}x")
        print(f"  Max error: {error_tiled:.2e}")

    print(f"\n  Key insight: tiling reduces global loads by ~TILE_SIZE.")
    print(f"  Shared memory is ~15x faster than global memory,")
    print(f"  so this translates directly to kernel speedup.")


# =============================================================================
# PART 5: Parallel Histogram
# =============================================================================
# Histogram: count occurrences of each value in a dataset.
# Challenge: multiple threads may update the same bin simultaneously.
#
# Approach 1: Global atomics — every thread atomicAdd to global histogram.
#   Simple but slow due to contention on popular bins.
#
# Approach 2: Privatization — each thread block builds a LOCAL histogram
#   in shared memory, then merges into the global histogram.
#   Reduces contention by factor of (num_blocks).

@dataclass
class HistogramStats:
    global_atomics: int
    local_atomics: int
    merge_atomics: int
    total_atomics: int
    contention_reduction: float


def naive_histogram(data: np.ndarray, num_bins: int) -> Tuple[np.ndarray, int]:
    """
    Naive parallel histogram: every thread does an atomic add to the
    global histogram. High contention when many elements map to the same bin.
    """
    hist = np.zeros(num_bins, dtype=np.int64)
    atomic_ops = 0
    for val in data:
        bin_idx = int(val) % num_bins
        hist[bin_idx] += 1
        atomic_ops += 1  # each increment is an atomic operation
    return hist, atomic_ops


def privatized_histogram(
    data: np.ndarray, num_bins: int, block_size: int = 256
) -> Tuple[np.ndarray, HistogramStats]:
    """
    Privatized histogram: each "thread block" builds a local histogram
    in shared memory, then merges into the global histogram.

    Shared memory atomics are ~10x faster than global memory atomics.
    Merge step has at most num_blocks * num_bins global atomics.
    """
    n = len(data)
    num_blocks = (n + block_size - 1) // block_size
    global_hist = np.zeros(num_bins, dtype=np.int64)

    local_atomics = 0
    merge_atomics = 0

    for b in range(num_blocks):
        start = b * block_size
        end = min(start + block_size, n)
        block_data = data[start:end]

        # Phase 1: build local histogram in "shared memory"
        local_hist = np.zeros(num_bins, dtype=np.int64)
        for val in block_data:
            bin_idx = int(val) % num_bins
            local_hist[bin_idx] += 1
            local_atomics += 1

        # Phase 2: merge local -> global
        for b_idx in range(num_bins):
            if local_hist[b_idx] > 0:
                global_hist[b_idx] += local_hist[b_idx]
                merge_atomics += 1

    total = local_atomics + merge_atomics
    naive_total = n  # one global atomic per element
    stats = HistogramStats(
        global_atomics=0,
        local_atomics=local_atomics,
        merge_atomics=merge_atomics,
        total_atomics=total,
        contention_reduction=naive_total / max(merge_atomics, 1)
    )
    return global_hist, stats


def demo_histogram():
    """Compare naive vs privatized parallel histogram."""
    print("\n" + "=" * 60)
    print("PART 5: Parallel Histogram")
    print("=" * 60)

    N = 100_000
    num_bins = 256
    data = np.random.randint(0, 1000, size=N)
    reference = np.bincount(data % num_bins, minlength=num_bins)

    hist_naive, naive_atomics = naive_histogram(data, num_bins)
    assert np.array_equal(hist_naive, reference), "Naive histogram incorrect"

    block_size = 256
    hist_priv, stats = privatized_histogram(data, num_bins, block_size)
    assert np.array_equal(hist_priv, reference), "Privatized histogram incorrect"

    num_blocks = (N + block_size - 1) // block_size
    print(f"\nHistogram: {N:,} elements -> {num_bins} bins")
    print(f"  Block size: {block_size}, Num blocks: {num_blocks}")

    print(f"\nNaive (all global atomics):")
    print(f"  Global atomic operations: {naive_atomics:,}")
    print(f"  All threads contend on {num_bins} global bins")

    print(f"\nPrivatized (local histograms + merge):")
    print(f"  Local (shared mem) atomics: {stats.local_atomics:,}")
    print(f"  Merge (global mem) atomics: {stats.merge_atomics:,}")
    print(f"  Global contention reduction: {stats.contention_reduction:.0f}x fewer global atomics")
    print(f"\n  Shared memory atomics are ~10x faster than global,")
    print(f"  PLUS global contention drops from {N:,} ops to {stats.merge_atomics:,}.")


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Run all GPU kernel algorithm demonstrations."""
    print("*" * 60)
    print("  Custom GPU Kernels — Algorithm Simulations in NumPy")
    print("*" * 60)

    demo_thread_hierarchy()
    demo_parallel_reduction()
    demo_prefix_sum()
    demo_tiled_matmul()
    demo_histogram()

    print("\n" + "=" * 60)
    print("Summary: Why These Patterns Matter")
    print("=" * 60)
    print("""
  Pattern             GPU Benefit
  ─────────────────── ──────────────────────────────────────
  Thread hierarchy    Maps data to thousands of parallel threads
  Parallel reduction  O(log N) steps instead of O(N) sequential
  Prefix scan         Enables parallel sort, compact, scatter
  Tiled matmul        Reduces global memory traffic by TILE_SIZE
  Privatized histo    Reduces atomic contention by num_blocks

  These five patterns are the building blocks of virtually every
  high-performance GPU kernel — from cuBLAS to Flash Attention.
""")


if __name__ == "__main__":
    demo()
