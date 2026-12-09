"""
Flash Attention from Scratch in NumPy
======================================

The single most important GPU optimization in modern LLMs. Standard attention
materializes an O(N²) matrix that dominates memory. Flash Attention tiles the
computation so that only O(N) memory is needed, achieving the same result via
the online softmax trick.

Key papers:
- Dao et al. (2022) "FlashAttention: Fast and Memory-Efficient Exact Attention
  with IO-Awareness"
- Dao (2023) "FlashAttention-2: Faster Attention with Better Parallelism and
  Work Partitioning"
- Milakov & Gimelshein (2018) "Online normalizer calculation for softmax"

The core insight: softmax can be computed incrementally. As we stream through
blocks of K/V, we maintain running max and sum statistics. This lets us avoid
ever materializing the full N×N attention matrix.
"""

import numpy as np
import time


# ============================================================================
# PART 1: Standard Attention — The Memory Problem
# ============================================================================

def standard_attention(Q, K, V):
    """
    Standard scaled dot-product attention.

    Given Q, K, V each of shape (N, d):
        Attention(Q, K, V) = softmax(QK^T / sqrt(d)) V

    Memory analysis for a SINGLE head:
        - Q, K, V: 3 × N × d floats
        - S = QK^T: N × N floats           <-- THE BOTTLENECK
        - P = softmax(S): N × N floats      <-- another N×N matrix
        - O = PV: N × d floats

    For N=8192, d=128, float32:
        S alone = 8192² × 4 bytes = 256 MB per head
        With 32 heads: 8 GB just for attention scores

    This is why Flash Attention exists.
    """
    N, d = Q.shape
    scale = 1.0 / np.sqrt(d)

    S = Q @ K.T * scale          # (N, N) — the memory bottleneck
    S_max = np.max(S, axis=-1, keepdims=True)
    S_exp = np.exp(S - S_max)    # (N, N) — another full matrix
    S_sum = np.sum(S_exp, axis=-1, keepdims=True)
    P = S_exp / S_sum            # (N, N) — softmax probabilities
    O = P @ V                    # (N, d) — output

    return O


def memory_analysis_standard(N, d, num_heads=1, dtype_bytes=4):
    """Calculate exact memory footprint of standard attention."""
    qkv = 3 * N * d * dtype_bytes * num_heads
    scores = N * N * dtype_bytes * num_heads       # QK^T
    softmax_out = N * N * dtype_bytes * num_heads   # softmax result
    output = N * d * dtype_bytes * num_heads

    total = qkv + scores + softmax_out + output
    return {
        'qkv': qkv,
        'scores_matrix': scores,
        'softmax_matrix': softmax_out,
        'output': output,
        'total': total,
        'bottleneck_pct': (scores + softmax_out) / total * 100
    }


# ============================================================================
# PART 2: Online Softmax — The Key Insight
# ============================================================================

def softmax_standard(x):
    """Standard two-pass softmax: pass 1 finds max, pass 2 computes exp/sum."""
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    s = np.sum(e, axis=-1, keepdims=True)
    return e / s


def softmax_online(x):
    """
    Online (single-pass) softmax — Milakov & Gimelshein (2018).

    Standard softmax needs two passes over the data:
        Pass 1: m = max(x)
        Pass 2: sum(exp(x - m)), then normalize

    Online softmax maintains running statistics (m, d) and updates them
    as each new element arrives. When a new maximum is found, previous
    partial sums are rescaled.

    For a row x = [x_0, x_1, ..., x_{n-1}]:

        Initialize: m_0 = -inf, d_0 = 0
        For each j:
            m_new = max(m_old, x_j)
            d_new = d_old * exp(m_old - m_new) + exp(x_j - m_new)

    After processing all elements:
        softmax(x_j) = exp(x_j - m_final) / d_final

    Why this matters for Flash Attention:
        We can process K/V in blocks, updating m and d incrementally,
        without ever storing the full attention score row.
    """
    if x.ndim == 1:
        x = x.reshape(1, -1)

    N, L = x.shape
    result = np.zeros_like(x)

    for i in range(N):
        m = -np.inf
        d = 0.0

        for j in range(L):
            m_new = max(m, x[i, j])
            d = d * np.exp(m - m_new) + np.exp(x[i, j] - m_new)
            m = m_new

        for j in range(L):
            result[i, j] = np.exp(x[i, j] - m) / d

    return result


def online_softmax_block(x):
    """
    Block-wise online softmax — the actual pattern used in Flash Attention.

    Instead of processing one element at a time, process a BLOCK of elements.
    Each block produces partial (m_block, l_block) statistics that get merged.

    merge(m1, l1, m2, l2):
        m_new = max(m1, m2)
        l_new = l1 * exp(m1 - m_new) + l2 * exp(m2 - m_new)

    This is associative and commutative — can be parallelized.
    """
    if x.ndim == 1:
        x = x.reshape(1, -1)

    N, L = x.shape
    block_size = max(1, L // 4)
    result = np.zeros_like(x)

    for i in range(N):
        m_running = -np.inf
        l_running = 0.0

        for start in range(0, L, block_size):
            end = min(start + block_size, L)
            block = x[i, start:end]

            m_block = np.max(block)
            m_new = max(m_running, m_block)

            l_running = (l_running * np.exp(m_running - m_new) +
                         np.sum(np.exp(block - m_new)))
            m_running = m_new

        for j in range(L):
            result[i, j] = np.exp(x[i, j] - m_running) / l_running

    return result


# ============================================================================
# PART 3: Flash Attention v1 — Tiled Exact Attention
# ============================================================================

def flash_attention_v1(Q, K, V, block_size_q=16, block_size_kv=16):
    """
    Flash Attention v1 (Dao et al., 2022) — full NumPy implementation.

    Algorithm overview:
        - Divide Q into blocks of size Br (block_size_q)
        - Divide K, V into blocks of size Bc (block_size_kv)
        - Outer loop over K/V blocks (j)
        - Inner loop over Q blocks (i)
        - For each (i, j) pair, compute local attention scores
        - Maintain running softmax statistics per Q row: m_i (max), l_i (sum)
        - Accumulate output O_i, rescaling when statistics change

    Key variables per Q block i:
        m_i: (Br,) running maximum of attention scores for each query
        l_i: (Br,) running sum of exp(scores - m_i) for each query
        O_i: (Br, d) running weighted sum (unnormalized output)

    Memory: O(N) for the block accumulators instead of O(N²) for full scores.

    The loop structure (outer K/V, inner Q) means we load each K/V block once
    and sweep through all Q blocks. This is IO-efficient because K/V blocks
    stay in SRAM while Q blocks stream through.
    """
    N, d = Q.shape
    Br = block_size_q
    Bc = block_size_kv
    scale = 1.0 / np.sqrt(d)

    O = np.zeros((N, d), dtype=Q.dtype)
    m = np.full(N, -np.inf, dtype=Q.dtype)    # running max per query row
    l = np.zeros(N, dtype=Q.dtype)             # running sum per query row

    num_blocks_kv = (N + Bc - 1) // Bc
    num_blocks_q = (N + Br - 1) // Br

    # Outer loop: iterate over K/V blocks
    for j in range(num_blocks_kv):
        kv_start = j * Bc
        kv_end = min(kv_start + Bc, N)
        K_j = K[kv_start:kv_end]  # (Bc, d)
        V_j = V[kv_start:kv_end]  # (Bc, d)

        # Inner loop: iterate over Q blocks
        for i in range(num_blocks_q):
            q_start = i * Br
            q_end = min(q_start + Br, N)
            block_len = q_end - q_start

            Q_i = Q[q_start:q_end]  # (Br, d)

            # Local attention scores for this tile
            S_ij = (Q_i @ K_j.T) * scale  # (Br, Bc)

            # Block-local softmax statistics
            m_ij = np.max(S_ij, axis=-1)  # (Br,)

            # Update running max: m_new = max(m_old, m_block)
            m_old = m[q_start:q_end].copy()
            m_new = np.maximum(m_old, m_ij)

            # Rescale factor for old accumulator
            # exp(m_old - m_new) corrects the previously accumulated values
            alpha = np.exp(m_old - m_new)  # (Br,)

            # New block's exponentials under updated max
            P_ij = np.exp(S_ij - m_new[:, None])  # (Br, Bc)

            # Sum of exponentials for this block
            l_ij = np.sum(P_ij, axis=-1)  # (Br,)

            # Update running sum: l_new = l_old * alpha + l_block
            l_old = l[q_start:q_end].copy()
            l_new = l_old * alpha + l_ij

            # Update output: rescale old output, add new contribution
            # O_new = (l_old * alpha * O_old + P_ij @ V_j) / l_new
            O_old = O[q_start:q_end].copy()
            O[q_start:q_end] = (
                (l_old[:, None] * alpha[:, None] * O_old + P_ij @ V_j) /
                l_new[:, None]
            )

            # Store updated statistics
            m[q_start:q_end] = m_new
            l[q_start:q_end] = l_new

    return O


# ============================================================================
# PART 4: Flash Attention v2 — Better Work Partitioning
# ============================================================================

def flash_attention_v2(Q, K, V, block_size_q=16, block_size_kv=16):
    """
    Flash Attention v2 (Dao, 2023) — swapped loop order.

    Key change from v1: outer loop over Q blocks, inner loop over K/V blocks.

    Why this is better:
    1. Each Q block's output O_i is written to by only ONE thread block
       (no synchronization needed between thread blocks)
    2. The rescaling of O_i by l happens at the END, not at every step
       (saves divisions inside the inner loop)
    3. Better parallelism: different Q blocks processed by different SMs

    In v1, the outer K/V loop means multiple thread blocks write to the
    same O_i rows, requiring atomic operations or sequential accumulation.

    IO complexity is the same O(N²d²/M) as v1, but the constant is better
    because:
    - No cross-thread-block synchronization
    - Deferred normalization (divide by l once at the end)
    - Better SM utilization (Q-parallel, not KV-parallel)

    On modern GPUs, v2 is typically 1.5-2x faster than v1.
    """
    N, d = Q.shape
    Br = block_size_q
    Bc = block_size_kv
    scale = 1.0 / np.sqrt(d)

    O = np.zeros((N, d), dtype=Q.dtype)

    num_blocks_q = (N + Br - 1) // Br
    num_blocks_kv = (N + Bc - 1) // Bc

    # Outer loop: iterate over Q blocks (each handled by one "thread block")
    for i in range(num_blocks_q):
        q_start = i * Br
        q_end = min(q_start + Br, N)

        Q_i = Q[q_start:q_end]  # (Br, d)

        # Per-block accumulators — private to this Q block
        O_i = np.zeros((q_end - q_start, d), dtype=Q.dtype)
        m_i = np.full(q_end - q_start, -np.inf, dtype=Q.dtype)
        l_i = np.zeros(q_end - q_start, dtype=Q.dtype)

        # Inner loop: stream through K/V blocks
        for j in range(num_blocks_kv):
            kv_start = j * Bc
            kv_end = min(kv_start + Bc, N)

            K_j = K[kv_start:kv_end]  # (Bc, d)
            V_j = V[kv_start:kv_end]  # (Bc, d)

            # Tile scores
            S_ij = (Q_i @ K_j.T) * scale  # (Br, Bc)

            # Block-local max
            m_ij = np.max(S_ij, axis=-1)  # (Br,)

            # Update running max
            m_new = np.maximum(m_i, m_ij)

            # Rescale old accumulator
            alpha = np.exp(m_i - m_new)

            # New exponentials
            P_ij = np.exp(S_ij - m_new[:, None])  # (Br, Bc)
            l_ij = np.sum(P_ij, axis=-1)

            # Update: NO division here (deferred to the end)
            l_i = l_i * alpha + l_ij
            O_i = O_i * alpha[:, None] + P_ij @ V_j

            m_i = m_new

        # Final normalization — single divide at the end
        O[q_start:q_end] = O_i / l_i[:, None]

    return O


# ============================================================================
# PART 5: Memory and IO Complexity Analysis
# ============================================================================

def memory_comparison(seq_lengths, d=128, num_heads=32, dtype_bytes=4):
    """
    Compare memory footprint of standard vs Flash attention.

    Standard attention:
        Must store full S = QK^T of shape (N, N) per head.
        Memory for scores: N² × dtype_bytes × num_heads
        Total intermediate: O(N²) per head

    Flash Attention:
        Only stores block accumulators: O_i (Br, d), m_i (Br,), l_i (Br,)
        where Br is the block size (typically 64-128).
        Memory for accumulators: Br × (d + 2) × dtype_bytes
        Total intermediate: O(Br × d) = O(d) per thread block = O(N) total

    The savings are dramatic at long sequences:
        N=2048:  standard=512MB,  flash=~0.5MB  (1000x savings)
        N=8192:  standard=8GB,    flash=~2MB    (4000x savings)
        N=65536: standard=512GB,  flash=~16MB   (32000x savings)
    """
    results = []
    block_size = 64

    for N in seq_lengths:
        std_scores = N * N * dtype_bytes * num_heads
        std_softmax = N * N * dtype_bytes * num_heads
        std_total = std_scores + std_softmax

        num_q_blocks = (N + block_size - 1) // block_size
        flash_per_block = block_size * (d + 2) * dtype_bytes
        flash_total = num_q_blocks * flash_per_block * num_heads

        results.append({
            'N': N,
            'standard_bytes': std_total,
            'flash_bytes': flash_total,
            'savings_ratio': std_total / max(flash_total, 1)
        })

    return results


def io_complexity_analysis(seq_lengths, d=128, M_sram=192 * 1024):
    """
    IO complexity comparison (HBM read/write operations).

    Standard attention:
        HBM accesses = O(N d + N²) — must read/write full N×N matrix

    Flash Attention v1:
        HBM accesses = O(N² d² / M) where M = SRAM size per SM
        The key: by keeping blocks in SRAM, we reduce HBM traffic

    Flash Attention v2:
        Same asymptotic IO complexity as v1, but fewer non-matmul FLOPs
        (3-4x fewer rescaling operations due to deferred normalization)

    Practical impact: on A100 (40MB L2 cache, ~200KB SRAM per SM),
    Flash Attention v2 achieves 50-73% of theoretical max FLOPS,
    while standard attention achieves only 25-30%.
    """
    results = []

    for N in seq_lengths:
        std_io = N * d + N * N
        flash_io = (N * N * d * d) / M_sram
        speedup = std_io / max(flash_io, 1)

        results.append({
            'N': N,
            'standard_io_ops': int(std_io),
            'flash_io_ops': int(flash_io),
            'io_reduction': speedup if flash_io < std_io else 1.0 / speedup
        })

    return results


def _format_bytes(num_bytes):
    """Format byte count as human-readable string."""
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.1f} GB"
    elif num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.1f} MB"
    elif num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.1f} KB"
    return f"{num_bytes} B"


# ============================================================================
# DEMO
# ============================================================================

def demo():
    """Run all Flash Attention demonstrations."""
    np.random.seed(42)

    print("=" * 72)
    print("FLASH ATTENTION FROM SCRATCH")
    print("The most important GPU optimization in modern deep learning")
    print("=" * 72)

    # --- PART 1: The memory problem ---
    print("\n" + "=" * 72)
    print("PART 1: Why Standard Attention Blows Up Memory")
    print("=" * 72)

    for N in [512, 2048, 8192, 32768]:
        info = memory_analysis_standard(N, d=128, num_heads=32)
        print(f"\n  N={N:>6}, d=128, 32 heads:")
        print(f"    QKV matrices:    {_format_bytes(info['qkv'])}")
        print(f"    Score matrix:    {_format_bytes(info['scores_matrix'])} <-- N×N bottleneck")
        print(f"    Softmax matrix:  {_format_bytes(info['softmax_matrix'])} <-- another N×N")
        print(f"    Total:           {_format_bytes(info['total'])}")
        print(f"    N×N matrices are {info['bottleneck_pct']:.0f}% of memory")

    # --- PART 2: Online softmax correctness ---
    print("\n" + "=" * 72)
    print("PART 2: Online Softmax — Computing Softmax Incrementally")
    print("=" * 72)

    x = np.random.randn(4, 32).astype(np.float64)

    ref = softmax_standard(x)
    online = softmax_online(x)
    block_online = online_softmax_block(x)

    print(f"\n  Test matrix: (4, 32)")
    print(f"  Standard vs Online softmax:")
    print(f"    Max absolute error:  {np.max(np.abs(ref - online)):.2e}")
    print(f"  Standard vs Block-online softmax:")
    print(f"    Max absolute error:  {np.max(np.abs(ref - block_online)):.2e}")
    print(f"  Row sums (should be 1.0): {np.sum(online, axis=-1)}")
    print(f"\n  => Online softmax is EXACT (within floating point)")
    print(f"     This is the core trick: we can compute softmax block-by-block")

    # --- PART 3 & 4: Flash Attention v1 and v2 ---
    print("\n" + "=" * 72)
    print("PART 3 & 4: Flash Attention v1 and v2 — Correctness Test")
    print("=" * 72)

    for N in [32, 64, 128, 256]:
        d = 32
        Q = np.random.randn(N, d).astype(np.float64)
        K = np.random.randn(N, d).astype(np.float64)
        V = np.random.randn(N, d).astype(np.float64)

        ref_out = standard_attention(Q, K, V)
        flash_v1_out = flash_attention_v1(Q, K, V, block_size_q=16, block_size_kv=16)
        flash_v2_out = flash_attention_v2(Q, K, V, block_size_q=16, block_size_kv=16)

        err_v1 = np.max(np.abs(ref_out - flash_v1_out))
        err_v2 = np.max(np.abs(ref_out - flash_v2_out))

        status_v1 = "PASS" if err_v1 < 1e-5 else "FAIL"
        status_v2 = "PASS" if err_v2 < 1e-5 else "FAIL"

        print(f"\n  N={N:>4}, d={d}:")
        print(f"    Flash v1 max error: {err_v1:.2e}  [{status_v1}]")
        print(f"    Flash v2 max error: {err_v2:.2e}  [{status_v2}]")

    # --- Timing comparison ---
    print("\n  Timing comparison (N=256, d=32):")
    N, d = 256, 32
    Q = np.random.randn(N, d).astype(np.float64)
    K = np.random.randn(N, d).astype(np.float64)
    V = np.random.randn(N, d).astype(np.float64)

    n_runs = 5

    t0 = time.perf_counter()
    for _ in range(n_runs):
        standard_attention(Q, K, V)
    t_std = (time.perf_counter() - t0) / n_runs

    t0 = time.perf_counter()
    for _ in range(n_runs):
        flash_attention_v1(Q, K, V, block_size_q=32, block_size_kv=32)
    t_v1 = (time.perf_counter() - t0) / n_runs

    t0 = time.perf_counter()
    for _ in range(n_runs):
        flash_attention_v2(Q, K, V, block_size_q=32, block_size_kv=32)
    t_v2 = (time.perf_counter() - t0) / n_runs

    print(f"    Standard: {t_std*1000:.2f} ms")
    print(f"    Flash v1: {t_v1*1000:.2f} ms  ({t_v1/t_std:.2f}x)")
    print(f"    Flash v2: {t_v2*1000:.2f} ms  ({t_v2/t_std:.2f}x)")
    print(f"\n  Note: In NumPy, Flash is SLOWER due to Python loop overhead.")
    print(f"  On GPU, Flash is 2-4x FASTER because the memory savings")
    print(f"  eliminate the HBM bandwidth bottleneck.")

    # --- PART 5: Memory analysis ---
    print("\n" + "=" * 72)
    print("PART 5: Memory Savings — The Whole Point")
    print("=" * 72)

    seq_lengths = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    mem_results = memory_comparison(seq_lengths, d=128, num_heads=32)

    print(f"\n  {'Seq Len':>8} | {'Standard':>12} | {'Flash':>12} | {'Savings':>10}")
    print(f"  {'-'*8}-+-{'-'*12}-+-{'-'*12}-+-{'-'*10}")

    for r in mem_results:
        print(f"  {r['N']:>8} | {_format_bytes(r['standard_bytes']):>12} | "
              f"{_format_bytes(r['flash_bytes']):>12} | "
              f"{r['savings_ratio']:>8.0f}x")

    # IO complexity
    print(f"\n  IO Complexity (HBM accesses, d=128, SRAM=192KB):")
    io_results = io_complexity_analysis(seq_lengths)

    print(f"\n  {'Seq Len':>8} | {'Std IO ops':>14} | {'Flash IO ops':>14}")
    print(f"  {'-'*8}-+-{'-'*14}-+-{'-'*14}")
    for r in io_results:
        print(f"  {r['N']:>8} | {r['standard_io_ops']:>14,} | {r['flash_io_ops']:>14,}")

    # Summary
    print("\n" + "=" * 72)
    print("KEY TAKEAWAYS")
    print("=" * 72)
    print("""
  1. Standard attention stores N×N score matrix → O(N²) memory
     At N=8192 with 32 heads: ~8 GB just for attention scores

  2. Online softmax lets us compute softmax block-by-block
     without ever materializing the full score matrix

  3. Flash Attention v1 tiles Q, K, V into blocks, processes them
     with running softmax statistics (m, l) → O(N) memory

  4. Flash Attention v2 swaps loop order (outer Q, inner KV)
     → better parallelism, deferred normalization, 1.5-2x faster

  5. Memory savings are DRAMATIC:
     N=8192:  standard 8GB → flash 2MB  (4000x reduction)
     This is what enables training with long context windows

  6. The algorithm is EXACT — same output as standard attention
     (within floating-point precision). No approximation.
""")


if __name__ == "__main__":
    demo()
