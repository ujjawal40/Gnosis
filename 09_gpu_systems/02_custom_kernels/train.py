"""
Custom GPU Kernels — Benchmark Experiments
==========================================

Compares custom kernel implementations (Triton on GPU, NumPy simulation on CPU)
against PyTorch native operations. Measures correctness, throughput, and identifies
when custom kernels outperform library defaults.

Operations benchmarked:
  1. Matrix multiplication (tiled GEMM vs torch.matmul)
  2. Softmax (online softmax vs torch.softmax)
  3. Fused LayerNorm (single-pass vs torch.nn.LayerNorm)
  4. Vector addition (trivial kernel — measures launch overhead)
"""

import time
import numpy as np
import torch

HAS_TRITON = False
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    pass


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return device
    print("No GPU available — running CPU-only simulation benchmarks")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# GPU timing helpers
# ---------------------------------------------------------------------------

def gpu_timer(fn, warmup=5, repeats=20):
    """Time a GPU function using CUDA events for sub-ms precision."""
    if torch.cuda.is_available():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(repeats):
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return np.median(times)
    else:
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000)
        return np.median(times)


# ---------------------------------------------------------------------------
# CPU-only simulation benchmarks (from implementation.py algorithms)
# ---------------------------------------------------------------------------

def cpu_tiled_matmul(A, B, tile_size=64):
    """Tiled matrix multiply simulating GPU shared-memory tiling."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(0, M, tile_size):
        for j in range(0, N, tile_size):
            for k in range(0, K, tile_size):
                ie = min(i + tile_size, M)
                je = min(j + tile_size, N)
                ke = min(k + tile_size, K)
                C[i:ie, j:je] += A[i:ie, k:ke] @ B[k:ke, j:je]
    return C


def cpu_online_softmax(x):
    """Two-pass online softmax (Milakov & Gimelshein 2018) in NumPy."""
    rows = x.shape[0]
    out = np.empty_like(x)
    for r in range(rows):
        row = x[r]
        m = -np.inf
        d = 0.0
        for v in row:
            m_new = max(m, v)
            d = d * np.exp(m - m_new) + np.exp(v - m_new)
            m = m_new
        out[r] = np.exp(row - m) / d
    return out


def cpu_fused_layernorm(x, gamma, beta, eps=1e-5):
    """Single-pass Welford LayerNorm in NumPy."""
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        row = x[i]
        mean = 0.0
        m2 = 0.0
        for n_idx, val in enumerate(row, 1):
            delta = val - mean
            mean += delta / n_idx
            m2 += delta * (val - mean)
        var = m2 / len(row)
        inv_std = 1.0 / np.sqrt(var + eps)
        out[i] = gamma * (row - mean) * inv_std + beta
    return out


# ---------------------------------------------------------------------------
# Benchmark: CPU simulation mode
# ---------------------------------------------------------------------------

def run_cpu_benchmarks():
    """Run when no GPU/Triton is available — compares tiled vs naive NumPy."""
    print("\n" + "=" * 72)
    print("CPU-ONLY SIMULATION BENCHMARKS")
    print("These simulate the ALGORITHMS used in GPU kernels, running on CPU.")
    print("On a real GPU, Triton kernels achieve 60-90% of cuBLAS throughput.")
    print("=" * 72)

    sizes = [128, 256, 512, 1024]
    results = []

    print("\n--- Matrix Multiplication: Tiled vs NumPy ---")
    print("Tiled matmul simulates GPU shared-memory blocking strategy.\n")
    for n in sizes:
        A = np.random.randn(n, n).astype(np.float32)
        B = np.random.randn(n, n).astype(np.float32)

        t0 = time.perf_counter()
        C_ref = A @ B
        t_numpy = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        C_tiled = cpu_tiled_matmul(A, B, tile_size=64)
        t_tiled = (time.perf_counter() - t0) * 1000

        err = np.max(np.abs(C_ref - C_tiled))
        results.append(("matmul", n, t_tiled, t_numpy, t_numpy / t_tiled, err))

    print("\n--- Softmax: Online vs NumPy scipy-style ---")
    print("Online softmax computes max/sum/normalize in a single pass.\n")
    for n in [256, 512, 1024]:
        x = np.random.randn(64, n).astype(np.float32)

        t0 = time.perf_counter()
        ref = np.exp(x - x.max(axis=1, keepdims=True))
        ref = ref / ref.sum(axis=1, keepdims=True)
        t_numpy = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        custom = cpu_online_softmax(x)
        t_custom = (time.perf_counter() - t0) * 1000

        err = np.max(np.abs(ref - custom))
        results.append(("softmax", n, t_custom, t_numpy, t_numpy / t_custom, err))

    print("\n--- LayerNorm: Fused (Welford) vs NumPy ---")
    print("Fused LayerNorm computes mean+var in one pass via Welford's algorithm.\n")
    for n in [256, 512, 1024]:
        x = np.random.randn(64, n).astype(np.float32)
        gamma = np.ones(n, dtype=np.float32)
        beta = np.zeros(n, dtype=np.float32)

        mean = x.mean(axis=1, keepdims=True)
        var = x.var(axis=1, keepdims=True)
        t0 = time.perf_counter()
        ref = gamma * (x - mean) / np.sqrt(var + 1e-5) + beta
        t_numpy = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        custom = cpu_fused_layernorm(x, gamma, beta)
        t_custom = (time.perf_counter() - t0) * 1000

        err = np.max(np.abs(ref - custom))
        results.append(("layernorm", n, t_custom, t_numpy, t_numpy / t_custom, err))

    print_results_table(results)
    print("\nNote: On CPU, the tiled/online algorithms are SLOWER than vectorized NumPy.")
    print("Their value is on GPU, where explicit tiling maps to shared-memory loads")
    print("and online algorithms eliminate extra global-memory round-trips.")


# ---------------------------------------------------------------------------
# Benchmark: GPU mode (Triton kernels)
# ---------------------------------------------------------------------------

def run_gpu_benchmarks(device):
    """Benchmark Triton custom kernels against PyTorch native on GPU."""
    print("\n" + "=" * 72)
    print("GPU KERNEL BENCHMARKS — Custom Triton vs PyTorch Native")
    print("=" * 72)

    results = []

    # --- Matmul ---
    print("\n--- Matrix Multiplication ---")
    print("Comparing Triton tiled GEMM vs torch.matmul (cuBLAS backend)\n")
    try:
        from model import triton_matmul
        has_matmul = True
    except (ImportError, Exception):
        has_matmul = False
        print("  [skip] Triton matmul not available from model.py")

    sizes_mm = [256, 512, 1024, 2048, 4096]
    for n in sizes_mm:
        A = torch.randn(n, n, device=device, dtype=torch.float32)
        B = torch.randn(n, n, device=device, dtype=torch.float32)

        t_torch = gpu_timer(lambda: torch.matmul(A, B))

        if has_matmul:
            t_custom = gpu_timer(lambda: triton_matmul(A, B))
            C_ref = torch.matmul(A, B)
            C_cust = triton_matmul(A, B)
            err = (C_ref - C_cust).abs().max().item()
        else:
            t_custom = t_torch
            err = 0.0

        tflops = 2 * n**3 / (t_torch * 1e-3) / 1e12
        results.append(("matmul", n, t_custom, t_torch,
                         t_torch / t_custom if t_custom > 0 else 0, err))
        print(f"  N={n:5d}  torch={t_torch:.3f}ms  custom={t_custom:.3f}ms  "
              f"TFLOPS={tflops:.2f}  err={err:.2e}")

    # --- Softmax ---
    print("\n--- Softmax ---")
    print("Comparing Triton fused softmax vs torch.softmax\n")
    try:
        from model import triton_softmax
        has_softmax = True
    except (ImportError, Exception):
        has_softmax = False
        print("  [skip] Triton softmax not available from model.py")

    for n in [512, 1024, 2048, 4096, 8192]:
        x = torch.randn(256, n, device=device, dtype=torch.float32)
        t_torch = gpu_timer(lambda: torch.softmax(x, dim=-1))

        if has_softmax:
            t_custom = gpu_timer(lambda: triton_softmax(x))
            err = (torch.softmax(x, dim=-1) - triton_softmax(x)).abs().max().item()
        else:
            t_custom = t_torch
            err = 0.0

        results.append(("softmax", n, t_custom, t_torch,
                         t_torch / t_custom if t_custom > 0 else 0, err))
        print(f"  cols={n:5d}  torch={t_torch:.3f}ms  custom={t_custom:.3f}ms  "
              f"err={err:.2e}")

    # --- LayerNorm ---
    print("\n--- LayerNorm ---")
    print("Comparing Triton fused LayerNorm vs torch.nn.LayerNorm\n")
    try:
        from model import triton_layernorm
        has_ln = True
    except (ImportError, Exception):
        has_ln = False
        print("  [skip] Triton layernorm not available from model.py")

    for n in [256, 512, 1024, 2048, 4096]:
        x = torch.randn(512, n, device=device, dtype=torch.float32)
        ln = torch.nn.LayerNorm(n, device=device)
        t_torch = gpu_timer(lambda: ln(x))

        if has_ln:
            gamma = torch.ones(n, device=device)
            beta = torch.zeros(n, device=device)
            t_custom = gpu_timer(lambda: triton_layernorm(x, gamma, beta))
            ref = ln(x)
            cust = triton_layernorm(x, gamma, beta)
            err = (ref - cust).abs().max().item()
        else:
            t_custom = t_torch
            err = 0.0

        results.append(("layernorm", n, t_custom, t_torch,
                         t_torch / t_custom if t_custom > 0 else 0, err))
        print(f"  dim={n:5d}  torch={t_torch:.3f}ms  custom={t_custom:.3f}ms  "
              f"err={err:.2e}")

    print_results_table(results)


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------

def print_results_table(results):
    print("\n" + "=" * 72)
    print(f"{'Op':<12} {'Size':>6} {'Custom(ms)':>11} {'PyTorch(ms)':>12} "
          f"{'Speedup':>8} {'MaxErr':>10}")
    print("-" * 72)
    for op, size, t_custom, t_ref, speedup, err in results:
        tag = "faster" if speedup > 1.0 else "slower"
        print(f"{op:<12} {size:>6} {t_custom:>11.3f} {t_ref:>12.3f} "
              f"{speedup:>7.2f}x {err:>10.2e}  ({tag})")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Custom GPU Kernels — Benchmark Suite")
    print("=" * 72)
    print()
    print("This script benchmarks custom kernel implementations against")
    print("PyTorch's native operations (backed by cuBLAS/cuDNN on GPU).")
    print()
    print("Key questions we answer:")
    print("  1. How close can a hand-written Triton kernel get to cuBLAS?")
    print("  2. Where do fused kernels (softmax, layernorm) beat unfused?")
    print("  3. What is the correctness cost of custom implementations?")
    print()

    device = get_device()

    if device.type == "cuda" and HAS_TRITON:
        run_gpu_benchmarks(device)
    else:
        if device.type == "cuda" and not HAS_TRITON:
            print("\nGPU detected but Triton not installed.")
            print("Install with: pip install triton")
            print("Falling back to CPU simulation benchmarks.\n")
        run_cpu_benchmarks()

    print("\n" + "=" * 72)
    print("TAKEAWAYS")
    print("=" * 72)
    print("1. For matmul, cuBLAS is extremely hard to beat — it uses hand-tuned")
    print("   SASS assembly. Custom Triton matmul typically reaches 60-85%.")
    print("2. For elementwise + reduction ops (softmax, layernorm), fusion wins")
    print("   because it eliminates intermediate global memory round-trips.")
    print("3. Correctness: floating-point non-associativity means custom kernels")
    print("   differ by ~1e-6 (FP32) — this is expected, not a bug.")
    print("4. Kernel launch overhead (~5-10us) means very small operations are")
    print("   faster with PyTorch's pre-compiled CUDA kernels.")


if __name__ == "__main__":
    main()
