"""
GPU Architecture Introspection and Benchmarking — PyTorch Implementation

Provides tools to query GPU hardware properties, measure memory bandwidth
and compute throughput, and build empirical roofline models for performance
analysis of deep learning workloads.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


HAS_CUDA = torch.cuda.is_available()


@dataclass
class DeviceProperties:
    """Structured container for GPU hardware properties."""
    name: str = "CPU"
    compute_capability: Tuple[int, int] = (0, 0)
    sm_count: int = 0
    global_memory_gb: float = 0.0
    shared_memory_per_block_kb: float = 0.0
    warp_size: int = 0
    max_threads_per_block: int = 0
    max_threads_per_sm: int = 0
    clock_rate_ghz: float = 0.0
    memory_clock_rate_ghz: float = 0.0
    memory_bus_width_bits: int = 0
    l2_cache_size_mb: float = 0.0
    theoretical_bandwidth_gb_s: float = 0.0
    theoretical_flops_tflops: float = 0.0


class GPUInspector:
    """Query and report GPU hardware properties via torch.cuda APIs."""

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}" if HAS_CUDA else "cpu")

    def get_properties(self) -> DeviceProperties:
        if not HAS_CUDA:
            print("[GPUInspector] No CUDA device found — returning CPU placeholder.")
            return DeviceProperties()

        props = torch.cuda.get_device_properties(self.device_id)
        clock_ghz = props.clock_rate / 1e6  # kHz -> GHz
        mem_clock_ghz = props.memory_clock_rate / 1e6
        bus_width = props.memory_bus_width

        # Theoretical bandwidth: 2 * mem_clock (DDR) * bus_width / 8
        theo_bw = 2.0 * (props.memory_clock_rate * 1e3) * (bus_width / 8) / 1e9

        # Theoretical FLOPS (FP32): 2 ops/cycle/core * cores * clock
        cores_per_sm = self._cores_per_sm(props.major, props.minor)
        total_cores = props.multi_processor_count * cores_per_sm
        theo_flops = 2.0 * total_cores * (props.clock_rate * 1e3) / 1e12

        return DeviceProperties(
            name=props.name,
            compute_capability=(props.major, props.minor),
            sm_count=props.multi_processor_count,
            global_memory_gb=props.total_mem / (1024 ** 3),
            shared_memory_per_block_kb=props.max_shared_memory_per_block / 1024,
            warp_size=props.warp_size if hasattr(props, 'warp_size') else 32,
            max_threads_per_block=props.max_threads_per_block,
            max_threads_per_sm=props.max_threads_per_multi_processor,
            clock_rate_ghz=clock_ghz,
            memory_clock_rate_ghz=mem_clock_ghz,
            memory_bus_width_bits=bus_width,
            l2_cache_size_mb=props.L2_cache_size / (1024 ** 2) if hasattr(props, 'L2_cache_size') else 0.0,
            theoretical_bandwidth_gb_s=theo_bw,
            theoretical_flops_tflops=theo_flops,
        )

    @staticmethod
    def _cores_per_sm(major: int, minor: int) -> int:
        """CUDA cores per SM by compute capability."""
        table = {
            (7, 0): 64, (7, 5): 64,   # Volta, Turing
            (8, 0): 64, (8, 6): 128, (8, 9): 128,  # Ampere, Ada
            (9, 0): 128,  # Hopper
        }
        return table.get((major, minor), 64)

    def print_summary(self) -> None:
        p = self.get_properties()
        print(f"{'=' * 55}")
        print(f"  GPU: {p.name}")
        print(f"  Compute Capability: {p.compute_capability[0]}.{p.compute_capability[1]}")
        print(f"  SMs: {p.sm_count}")
        print(f"  Global Memory: {p.global_memory_gb:.2f} GB")
        print(f"  Shared Memory/Block: {p.shared_memory_per_block_kb:.1f} KB")
        print(f"  Warp Size: {p.warp_size}")
        print(f"  Max Threads/Block: {p.max_threads_per_block}")
        print(f"  Clock Rate: {p.clock_rate_ghz:.2f} GHz")
        print(f"  Theoretical Bandwidth: {p.theoretical_bandwidth_gb_s:.1f} GB/s")
        print(f"  Theoretical FP32 Peak: {p.theoretical_flops_tflops:.2f} TFLOPS")
        print(f"{'=' * 55}")

    @staticmethod
    def memory_summary() -> str:
        if not HAS_CUDA:
            return "[GPUInspector] No CUDA device — memory summary unavailable."
        return torch.cuda.memory_summary()


@dataclass
class BandwidthResult:
    size_mb: float
    time_ms: float
    bandwidth_gb_s: float


class MemoryBandwidthBenchmark:
    """Measure actual global memory throughput with large tensor copies."""

    def __init__(self, device: Optional[torch.device] = None, warmup: int = 5, trials: int = 20):
        self.device = device or (torch.device("cuda") if HAS_CUDA else torch.device("cpu"))
        self.warmup = warmup
        self.trials = trials

    def measure(self, size_mb: float = 256.0) -> BandwidthResult:
        n_elements = int(size_mb * 1024 * 1024 / 4)  # float32 = 4 bytes
        a = torch.randn(n_elements, device=self.device)
        b = torch.empty_like(a)

        for _ in range(self.warmup):
            b.copy_(a)
        if HAS_CUDA:
            torch.cuda.synchronize()

        if HAS_CUDA:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(self.trials):
                b.copy_(a)
            end_event.record()
            torch.cuda.synchronize()
            elapsed_ms = start_event.elapsed_time(end_event) / self.trials
        else:
            t0 = time.perf_counter()
            for _ in range(self.trials):
                b.copy_(a)
            elapsed_ms = (time.perf_counter() - t0) * 1000 / self.trials

        bytes_moved = 2 * n_elements * 4  # read + write
        bw = (bytes_moved / 1e9) / (elapsed_ms / 1e3)

        return BandwidthResult(size_mb=size_mb, time_ms=elapsed_ms, bandwidth_gb_s=bw)

    def sweep(self, sizes_mb: Optional[List[float]] = None) -> List[BandwidthResult]:
        if sizes_mb is None:
            sizes_mb = [1, 4, 16, 64, 128, 256, 512]
        return [self.measure(s) for s in sizes_mb]


@dataclass
class ComputeResult:
    matrix_size: int
    time_ms: float
    tflops: float


class ComputeThroughputBenchmark:
    """Measure actual FLOPS for dense matrix multiplication."""

    def __init__(self, device: Optional[torch.device] = None, warmup: int = 5, trials: int = 10):
        self.device = device or (torch.device("cuda") if HAS_CUDA else torch.device("cpu"))
        self.warmup = warmup
        self.trials = trials

    def measure(self, n: int = 4096) -> ComputeResult:
        a = torch.randn(n, n, device=self.device)
        b = torch.randn(n, n, device=self.device)

        for _ in range(self.warmup):
            torch.mm(a, b)
        if HAS_CUDA:
            torch.cuda.synchronize()

        if HAS_CUDA:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(self.trials):
                torch.mm(a, b)
            end_event.record()
            torch.cuda.synchronize()
            elapsed_ms = start_event.elapsed_time(end_event) / self.trials
        else:
            t0 = time.perf_counter()
            for _ in range(self.trials):
                torch.mm(a, b)
            elapsed_ms = (time.perf_counter() - t0) * 1000 / self.trials

        flops = 2.0 * n * n * n  # matmul FLOPs
        tflops = (flops / 1e12) / (elapsed_ms / 1e3)

        return ComputeResult(matrix_size=n, time_ms=elapsed_ms, tflops=tflops)

    def sweep(self, sizes: Optional[List[int]] = None) -> List[ComputeResult]:
        if sizes is None:
            sizes = [256, 512, 1024, 2048, 4096]
        return [self.measure(n) for n in sizes]


@dataclass
class RooflinePoint:
    operation: str
    arithmetic_intensity: float  # FLOP/byte
    achieved_tflops: float
    bottleneck: str  # "compute-bound" or "memory-bound"


class RooflineAnalyzer:
    """Build an empirical roofline model from measured bandwidth and compute peaks."""

    def __init__(self, peak_bandwidth_gb_s: float, peak_compute_tflops: float):
        self.peak_bw = peak_bandwidth_gb_s
        self.peak_compute = peak_compute_tflops
        # Ridge point: where memory roof meets compute roof
        self.ridge_point = peak_compute_tflops / (peak_bandwidth_gb_s / 1e3)

    @classmethod
    def from_benchmarks(cls, bw_bench: MemoryBandwidthBenchmark,
                        compute_bench: ComputeThroughputBenchmark) -> "RooflineAnalyzer":
        bw_result = bw_bench.measure(size_mb=256.0)
        compute_result = compute_bench.measure(n=4096)
        return cls(bw_result.bandwidth_gb_s, compute_result.tflops)

    def attainable_tflops(self, arithmetic_intensity: float) -> float:
        """Theoretical attainable performance at a given arithmetic intensity."""
        memory_roof = arithmetic_intensity * (self.peak_bw / 1e3)  # GB/s -> TB/s
        return min(memory_roof, self.peak_compute)

    def classify(self, name: str, flops: float, bytes_accessed: float,
                 achieved_tflops: float) -> RooflinePoint:
        ai = flops / bytes_accessed if bytes_accessed > 0 else float('inf')
        bottleneck = "compute-bound" if ai >= self.ridge_point else "memory-bound"
        return RooflinePoint(name, ai, achieved_tflops, bottleneck)

    def analyze_common_ops(self) -> List[RooflinePoint]:
        """Classify common DL operations by their arithmetic intensity."""
        ops = [
            ("Elementwise (ReLU)", 1, 8),          # 1 FLOP per 2 reads (4B each)
            ("Vector Add", 1, 12),                  # 1 FLOP per 3 accesses
            ("Reduction (sum)", 1, 4),              # 1 FLOP per 1 read
            ("LayerNorm", 5, 8),                    # ~5 FLOPs per element
            ("BatchNorm", 7, 8),                    # ~7 FLOPs per element
            ("MatMul 1024x1024", 2 * 1024, 4 * 2), # 2N FLOP per 2*4 bytes
            ("MatMul 4096x4096", 2 * 4096, 4 * 2),
            ("Conv2d 3x3", 2 * 9, 4 * 2),          # 2*K^2 FLOP per 2 accesses
            ("Attention (N=512,d=64)", 2 * 512, 4 * 2),
            ("Attention (N=4096,d=64)", 2 * 4096, 4 * 2),
        ]
        points = []
        for name, flops_per_elem, bytes_per_elem in ops:
            ai = flops_per_elem / bytes_per_elem
            attainable = self.attainable_tflops(ai)
            bottleneck = "compute-bound" if ai >= self.ridge_point else "memory-bound"
            points.append(RooflinePoint(name, ai, attainable, bottleneck))
        return points

    def print_roofline(self) -> None:
        print(f"\n{'=' * 65}")
        print(f"  Empirical Roofline Model")
        print(f"  Peak Bandwidth: {self.peak_bw:.1f} GB/s")
        print(f"  Peak Compute:   {self.peak_compute:.2f} TFLOPS")
        print(f"  Ridge Point:    {self.ridge_point:.1f} FLOP/Byte")
        print(f"{'=' * 65}")
        print(f"  {'Operation':<30} {'AI (F/B)':>10} {'Attain (TF)':>12} {'Bottleneck':>15}")
        print(f"  {'-' * 67}")
        for pt in self.analyze_common_ops():
            print(f"  {pt.operation:<30} {pt.arithmetic_intensity:>10.1f}"
                  f" {pt.achieved_tflops:>12.3f} {pt.bottleneck:>15}")
        print()


if __name__ == "__main__":
    print("GPU Architecture — PyTorch Introspection & Benchmarking\n")

    inspector = GPUInspector()
    inspector.print_summary()

    device = torch.device("cuda" if HAS_CUDA else "cpu")
    print(f"\nRunning benchmarks on: {device}\n")

    print("--- Memory Bandwidth ---")
    bw_bench = MemoryBandwidthBenchmark(device)
    for r in bw_bench.sweep([16, 64, 256]):
        print(f"  {r.size_mb:>6.0f} MB  |  {r.time_ms:>8.3f} ms  |  {r.bandwidth_gb_s:>8.1f} GB/s")

    print("\n--- Compute Throughput ---")
    compute_bench = ComputeThroughputBenchmark(device)
    for r in compute_bench.sweep([256, 512, 1024]):
        print(f"  {r.matrix_size:>5}x{r.matrix_size:<5}  |  {r.time_ms:>8.3f} ms  |  {r.tflops:>8.4f} TFLOPS")

    roofline = RooflineAnalyzer.from_benchmarks(bw_bench, compute_bench)
    roofline.print_roofline()

    if HAS_CUDA:
        print(inspector.memory_summary())
