"""
GPU Architecture Benchmarking Suite
====================================
Empirical measurements of GPU vs CPU performance characteristics:
- Matrix multiplication scaling across sizes
- Memory transfer overhead (host <-> device)
- GPU crossover point for different operation types
- Roofline model data collection from real hardware
"""

import time
import numpy as np
import torch


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"  SMs: {props.multi_processor_count}, "
              f"Global Memory: {props.total_mem / 1e9:.1f} GB, "
              f"Compute Capability: {props.major}.{props.minor}")
        return device
    print("No GPU available — running CPU-only benchmarks.")
    print("GPU columns will show N/A. Run on a CUDA machine for full results.\n")
    return torch.device("cpu")


def warmup_gpu(device):
    if device.type == "cuda":
        for _ in range(10):
            a = torch.randn(256, 256, device=device)
            _ = a @ a
        torch.cuda.synchronize()


def benchmark_op(fn, device, n_iters=20):
    """Time an operation with proper GPU synchronization."""
    for _ in range(3):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()

    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(n_iters):
            fn()
        end_event.record()
        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event) / n_iters
    else:
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fn()
        elapsed_ms = (time.perf_counter() - t0) / n_iters * 1000.0
    return elapsed_ms


def benchmark_matmul(device):
    """Measure matrix multiplication at increasing sizes."""
    print("\n" + "=" * 65)
    print("BENCHMARK 1: Matrix Multiplication Scaling")
    print("=" * 65)
    print("Square matmul (NxN @ NxN) — the bread-and-butter GPU workload.")
    print("FLOPs = 2*N^3. Larger N => higher arithmetic intensity => GPU wins.\n")

    sizes = [128, 256, 512, 1024, 2048, 4096]
    results = []

    for n in sizes:
        a_cpu = torch.randn(n, n)
        b_cpu = torch.randn(n, n)

        cpu_ms = benchmark_op(lambda: a_cpu @ b_cpu, torch.device("cpu"))

        if device.type == "cuda":
            a_gpu = a_cpu.to(device)
            b_gpu = b_cpu.to(device)
            gpu_ms = benchmark_op(lambda: a_gpu @ b_gpu, device)
            speedup = cpu_ms / gpu_ms
            flops = 2.0 * n ** 3
            tflops_gpu = flops / (gpu_ms * 1e-3) / 1e12
        else:
            gpu_ms = float("nan")
            speedup = float("nan")
            tflops_gpu = float("nan")

        results.append((n, cpu_ms, gpu_ms, speedup, tflops_gpu))

    print(f"{'Size':>6} {'CPU (ms)':>10} {'GPU (ms)':>10} {'Speedup':>9} {'GPU TFLOPS':>11}")
    print("-" * 50)
    for n, c, g, s, tf in results:
        g_str = f"{g:10.3f}" if not np.isnan(g) else "       N/A"
        s_str = f"{s:9.1f}x" if not np.isnan(s) else "      N/A"
        t_str = f"{tf:11.2f}" if not np.isnan(tf) else "        N/A"
        print(f"{n:>6} {c:10.3f} {g_str} {s_str} {t_str}")

    return results


def benchmark_memory_transfer(device):
    """Measure host-to-device and device-to-host copy latency."""
    print("\n" + "=" * 65)
    print("BENCHMARK 2: Memory Transfer Overhead (Host <-> Device)")
    print("=" * 65)
    print("PCIe bandwidth caps data movement. For small tensors, latency")
    print("dominates — this is why tiny ops can be SLOWER on GPU.\n")

    if device.type != "cuda":
        print("Skipped — requires CUDA device.\n")
        return []

    sizes_mb = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    results = []

    for size_mb in sizes_mb:
        n_elements = int(size_mb * 1e6 / 4)
        t = torch.randn(n_elements)
        n_iters = 50 if size_mb < 10 else 10

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            t_gpu = t.to(device)
            torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t0) / n_iters * 1000.0

        t_gpu = t.to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            t_cpu = t_gpu.to("cpu")
            torch.cuda.synchronize()
        d2h_ms = (time.perf_counter() - t0) / n_iters * 1000.0

        bw_h2d = size_mb / (h2d_ms * 1e-3) / 1000.0
        bw_d2h = size_mb / (d2h_ms * 1e-3) / 1000.0
        results.append((size_mb, h2d_ms, d2h_ms, bw_h2d, bw_d2h))

    print(f"{'Size (MB)':>10} {'H2D (ms)':>10} {'D2H (ms)':>10} {'H2D GB/s':>10} {'D2H GB/s':>10}")
    print("-" * 55)
    for sz, h2d, d2h, bw_h, bw_d in results:
        print(f"{sz:10.3f} {h2d:10.3f} {d2h:10.3f} {bw_h:10.2f} {bw_d:10.2f}")

    return results


def benchmark_crossover(device):
    """Find where GPU becomes faster than CPU for elementwise vs matmul."""
    print("\n" + "=" * 65)
    print("BENCHMARK 3: CPU-GPU Crossover Point")
    print("=" * 65)
    print("For tiny tensors, CPU wins (no launch overhead, no transfer).")
    print("Finding the size where GPU starts winning for each op type.\n")

    if device.type != "cuda":
        print("Skipped — requires CUDA device.\n")
        return

    ops = {
        "elementwise (a*b+c)": lambda a, b: a * b + a,
        "matmul (a @ b)": lambda a, b: a @ b,
        "reduction (sum)": lambda a, b: a.sum(),
    }

    for op_name, op_fn in ops.items():
        sizes = [16, 64, 128, 256, 512, 1024, 2048]
        crossover = None
        print(f"  {op_name}:")
        for n in sizes:
            a_cpu = torch.randn(n, n)
            b_cpu = torch.randn(n, n)
            a_gpu = a_cpu.to(device)
            b_gpu = b_cpu.to(device)

            cpu_ms = benchmark_op(lambda: op_fn(a_cpu, b_cpu), torch.device("cpu"))
            gpu_ms = benchmark_op(lambda: op_fn(a_gpu, b_gpu), device)
            winner = "GPU" if gpu_ms < cpu_ms else "CPU"
            print(f"    N={n:>5}: CPU {cpu_ms:.3f}ms  GPU {gpu_ms:.3f}ms  -> {winner}")

            if crossover is None and gpu_ms < cpu_ms:
                crossover = n

        if crossover:
            print(f"    => GPU crossover at N~{crossover}\n")
        else:
            print(f"    => CPU was faster at all tested sizes (try larger N)\n")


def benchmark_memory_bandwidth(device):
    """Estimate achieved memory bandwidth with a streaming copy."""
    print("\n" + "=" * 65)
    print("BENCHMARK 4: Achieved Memory Bandwidth")
    print("=" * 65)
    print("A pure copy (a.copy_(b)) is memory-bound. Achieved bandwidth")
    print("relative to theoretical peak tells you how well you use the bus.\n")

    for dev, label in [(torch.device("cpu"), "CPU"), (device, "GPU")]:
        if dev.type == "cuda" or label == "CPU":
            n = 50_000_000
            a = torch.empty(n, device=dev)
            b = torch.randn(n, device=dev)
            ms = benchmark_op(lambda: a.copy_(b), dev, n_iters=50)
            bytes_moved = 2 * n * 4
            gb_per_sec = bytes_moved / (ms * 1e-3) / 1e9
            print(f"  {label}: {gb_per_sec:.1f} GB/s  (copy {n*4/1e6:.0f} MB)")

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        clock_ghz = props.memory_clock_rate / 1e6
        bus_width_bytes = props.memory_bus_width / 8
        theoretical_bw = 2 * clock_ghz * bus_width_bytes
        print(f"\n  Theoretical peak (from device props): ~{theoretical_bw:.0f} GB/s")


def main():
    print("GPU Architecture Benchmarking Suite")
    print("=" * 65)

    device = get_device()
    warmup_gpu(device)

    matmul_results = benchmark_matmul(device)
    benchmark_memory_transfer(device)
    benchmark_crossover(device)
    benchmark_memory_bandwidth(device)

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    if device.type == "cuda":
        best = matmul_results[-1]
        print(f"Peak matmul throughput: {best[4]:.2f} TFLOPS at N={best[0]}")
        print(f"Max CPU->GPU speedup:  {best[3]:.1f}x (matmul N={best[0]})")
        print(f"\nKey takeaway: GPU wins BIG on large, compute-dense ops (matmul).")
        print(f"For tiny ops or memory-bound work, the launch overhead can negate gains.")
    else:
        print("Run on a CUDA-enabled machine to see GPU vs CPU comparisons.")
        print("CPU matmul times provide a baseline for comparison.")

    print("\nDone.")


if __name__ == "__main__":
    main()
