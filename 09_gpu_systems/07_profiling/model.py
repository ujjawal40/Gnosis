"""
Profiling & Performance Analysis Tools in PyTorch
==================================================
Tools for profiling neural network performance: operator-level timing,
FLOPS counting, memory tracking, roofline analysis, and bottleneck
identification.
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# PART 1: Model Profiler — wraps torch.profiler
# ---------------------------------------------------------------------------

@dataclass
class ProfileResult:
    """Results from a profiling run."""
    total_cpu_time_ms: float = 0.0
    total_cuda_time_ms: float = 0.0
    operator_times: Dict[str, float] = field(default_factory=dict)
    memory_allocated_bytes: int = 0
    memory_freed_bytes: int = 0
    peak_memory_bytes: int = 0
    num_kernel_launches: int = 0


class ModelProfiler:
    """Profile a model's forward/backward pass using torch.profiler.

    Extracts per-operator timing, memory allocation, and kernel launch counts.
    Works on both CPU and CUDA — GPU kernel details available only with CUDA.
    """

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)

    def profile(self, input_tensor: torch.Tensor, loss_fn=None,
                target: Optional[torch.Tensor] = None,
                warmup: int = 2, active: int = 3) -> ProfileResult:
        """Run profiling over forward (and optionally backward) pass."""
        x = input_tensor.to(self.device)
        if target is not None:
            target = target.to(self.device)

        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            mem_before = torch.cuda.memory_allocated(self.device)

        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            for _ in range(warmup + active):
                out = self.model(x)
                if loss_fn is not None and target is not None:
                    loss = loss_fn(out, target)
                    loss.backward()
                    self.model.zero_grad()

        result = ProfileResult()

        op_times: Dict[str, float] = defaultdict(float)
        total_cpu = 0.0
        total_cuda = 0.0
        kernel_count = 0

        for evt in prof.key_averages():
            op_times[evt.key] += evt.cpu_time_total / 1000.0  # us -> ms
            total_cpu += evt.cpu_time_total / 1000.0
            if evt.device_type == torch.autograd.DeviceType.CUDA:
                total_cuda += (evt.cuda_time_total or 0) / 1000.0
                kernel_count += evt.count

        result.total_cpu_time_ms = total_cpu / max(active, 1)
        result.total_cuda_time_ms = total_cuda / max(active, 1)
        result.operator_times = dict(sorted(
            op_times.items(), key=lambda kv: kv[1], reverse=True
        )[:20])
        result.num_kernel_launches = kernel_count

        if self.device.type == "cuda":
            result.peak_memory_bytes = torch.cuda.max_memory_allocated(self.device)
            mem_after = torch.cuda.memory_allocated(self.device)
            result.memory_allocated_bytes = max(0, mem_after - mem_before)

        return result

    def print_report(self, result: ProfileResult):
        print("\n=== Model Profile Report ===")
        print(f"  Total CPU time : {result.total_cpu_time_ms:.2f} ms")
        if result.total_cuda_time_ms > 0:
            print(f"  Total CUDA time: {result.total_cuda_time_ms:.2f} ms")
            print(f"  Kernel launches: {result.num_kernel_launches}")
        print(f"  Peak memory    : {result.peak_memory_bytes / 1e6:.1f} MB")
        print("\n  Top operators by CPU time:")
        for name, t in list(result.operator_times.items())[:10]:
            print(f"    {name:40s} {t:.3f} ms")


# ---------------------------------------------------------------------------
# PART 2: FLOPS Counter
# ---------------------------------------------------------------------------

class FLOPSCounter:
    """Count floating-point operations for a model given an input shape.

    Uses manual estimation: 2*M*N*K for linear/matmul, standard counts for
    conv2d, batchnorm, etc.  Works on CPU and CUDA.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._flops = 0
        self._hooks: List[Any] = []

    def _linear_hook(self, module, inp, out):
        batch = inp[0].shape[0]
        in_f = module.in_features
        out_f = module.out_features
        self._flops += 2 * batch * in_f * out_f
        if module.bias is not None:
            self._flops += batch * out_f

    def _conv2d_hook(self, module, inp, out):
        batch, _, h_out, w_out = out.shape
        k_h, k_w = module.kernel_size
        c_in = module.in_channels // module.groups
        c_out = module.out_channels
        self._flops += 2 * batch * c_out * h_out * w_out * c_in * k_h * k_w

    def _bn_hook(self, module, inp, out):
        self._flops += 4 * inp[0].numel()

    def _ln_hook(self, module, inp, out):
        self._flops += 5 * inp[0].numel()

    def count(self, input_tensor: torch.Tensor) -> int:
        """Return total FLOPS for a single forward pass."""
        self._flops = 0
        self._hooks.clear()

        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                self._hooks.append(module.register_forward_hook(self._linear_hook))
            elif isinstance(module, nn.Conv2d):
                self._hooks.append(module.register_forward_hook(self._conv2d_hook))
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                self._hooks.append(module.register_forward_hook(self._bn_hook))
            elif isinstance(module, nn.LayerNorm):
                self._hooks.append(module.register_forward_hook(self._ln_hook))

        with torch.no_grad():
            self.model(input_tensor)

        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        return self._flops


# ---------------------------------------------------------------------------
# PART 3: Memory Timeline — per-layer memory tracking
# ---------------------------------------------------------------------------

@dataclass
class LayerMemoryInfo:
    name: str
    activation_bytes: int = 0
    parameter_bytes: int = 0


class MemoryTimeline:
    """Track memory allocation per layer during forward/backward.

    Uses forward hooks to record memory before and after each module.
    Reports peak memory and per-layer breakdown.
    """

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)
        self._timeline: List[Tuple[str, int]] = []
        self._layer_info: Dict[str, LayerMemoryInfo] = {}

    def _make_hook(self, name: str):
        def hook(module, inp, out):
            if self.device.type == "cuda":
                mem = torch.cuda.memory_allocated(self.device)
            else:
                out_tensors = out if isinstance(out, (tuple, list)) else [out]
                mem = sum(t.nelement() * t.element_size()
                          for t in out_tensors if isinstance(t, torch.Tensor))
            self._timeline.append((name, mem))

            param_bytes = sum(p.nelement() * p.element_size() for p in module.parameters(recurse=False))
            if name not in self._layer_info:
                self._layer_info[name] = LayerMemoryInfo(name=name, parameter_bytes=param_bytes)
            self._layer_info[name].activation_bytes = mem
        return hook

    def track(self, input_tensor: torch.Tensor) -> Dict[str, LayerMemoryInfo]:
        """Run forward pass and collect per-layer memory info."""
        self._timeline.clear()
        self._layer_info.clear()
        hooks = []

        x = input_tensor.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        for name, module in self.model.named_modules():
            if name and list(module.children()) == []:
                hooks.append(module.register_forward_hook(self._make_hook(name)))

        with torch.no_grad():
            self.model(x)

        for h in hooks:
            h.remove()
        return dict(self._layer_info)

    def print_report(self):
        print("\n=== Memory Timeline ===")
        if self.device.type == "cuda":
            print(f"  Peak GPU memory: {torch.cuda.max_memory_allocated(self.device) / 1e6:.1f} MB")
        total_params = sum(info.parameter_bytes for info in self._layer_info.values())
        print(f"  Total parameter memory: {total_params / 1e6:.2f} MB")
        print(f"\n  {'Layer':<40s} {'Params (KB)':>12s} {'Activation':>12s}")
        print("  " + "-" * 66)
        for name, info in self._layer_info.items():
            print(f"  {name:<40s} {info.parameter_bytes / 1024:>10.1f} KB"
                  f" {info.activation_bytes / 1024:>10.1f} KB")


# ---------------------------------------------------------------------------
# PART 4: Roofline Profiler
# ---------------------------------------------------------------------------

class RooflineProfiler:
    """Combine FLOPS and memory-transfer measurements to compute arithmetic
    intensity and place operations on the roofline chart.

    Arithmetic intensity = FLOPS / bytes_transferred.
    If AI < peak_flops / peak_bandwidth, the op is memory-bound; otherwise
    compute-bound.
    """

    def __init__(self, peak_flops: float = 10e12, peak_bandwidth: float = 900e9):
        self.peak_flops = peak_flops          # FLOP/s
        self.peak_bandwidth = peak_bandwidth   # bytes/s
        self.ridge_point = peak_flops / peak_bandwidth  # FLOP/byte

    def analyze_operation(self, flops: int, bytes_transferred: int,
                          elapsed_seconds: float) -> Dict[str, float]:
        """Analyze a single operation."""
        ai = flops / max(bytes_transferred, 1)
        achieved_flops = flops / max(elapsed_seconds, 1e-12)
        roof = min(self.peak_flops, ai * self.peak_bandwidth)
        utilization = achieved_flops / max(roof, 1)
        bound = "compute-bound" if ai >= self.ridge_point else "memory-bound"
        return {
            "arithmetic_intensity": ai,
            "achieved_TFLOPS": achieved_flops / 1e12,
            "roofline_TFLOPS": roof / 1e12,
            "utilization_pct": utilization * 100,
            "bound": bound,
        }

    def profile_model(self, model: nn.Module, input_tensor: torch.Tensor,
                      device: Optional[torch.device] = None) -> Dict[str, float]:
        """Full roofline analysis for a model forward pass."""
        device = device or get_device()
        model = model.to(device)
        x = input_tensor.to(device)

        flops_counter = FLOPSCounter(model)
        flops = flops_counter.count(x.clone())

        param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
        act_bytes = x.nelement() * x.element_size()
        total_bytes = param_bytes + act_bytes

        if device.type == "cuda":
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                model(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        else:
            start = time.perf_counter()
            with torch.no_grad():
                model(x)
            elapsed = time.perf_counter() - start

        return self.analyze_operation(flops, total_bytes, elapsed)

    def print_report(self, result: Dict[str, float]):
        print("\n=== Roofline Analysis ===")
        print(f"  Arithmetic intensity : {result['arithmetic_intensity']:.1f} FLOP/byte")
        print(f"  Achieved throughput  : {result['achieved_TFLOPS']:.3f} TFLOPS")
        print(f"  Roofline ceiling     : {result['roofline_TFLOPS']:.3f} TFLOPS")
        print(f"  Utilization          : {result['utilization_pct']:.1f}%")
        print(f"  Classification       : {result['bound']}")
        print(f"  Ridge point          : {self.ridge_point:.1f} FLOP/byte")


# ---------------------------------------------------------------------------
# PART 5: Bottleneck Analyzer
# ---------------------------------------------------------------------------

class BottleneckAnalyzer:
    """Identify whether a model is compute-bound or memory-bound.

    Runs the model multiple times with varying batch sizes to see if
    throughput scales with compute (compute-bound) or saturates early
    (memory-bound).  Also uses arithmetic intensity as a heuristic.
    """

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)

    def _time_forward(self, x: torch.Tensor, repeats: int = 5) -> float:
        x = x.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            with torch.no_grad():
                self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - start) / repeats

    def analyze(self, base_input: torch.Tensor,
                batch_sizes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Run scaling analysis across batch sizes."""
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16]

        input_shape = base_input.shape[1:]
        results = []
        for bs in batch_sizes:
            x = torch.randn(bs, *input_shape)
            t = self._time_forward(x)
            throughput = bs / t
            results.append({"batch_size": bs, "time_ms": t * 1000, "throughput": throughput})

        flops_counter = FLOPSCounter(self.model)
        x_single = torch.randn(1, *input_shape).to(self.device)
        flops_per_sample = flops_counter.count(x_single)
        param_bytes = sum(p.nelement() * p.element_size() for p in self.model.parameters())

        ai = flops_per_sample / max(param_bytes + base_input[0:1].nelement() * base_input.element_size(), 1)
        heuristic_bound = "compute-bound" if ai > 50 else "memory-bound"

        throughputs = [r["throughput"] for r in results]
        if len(throughputs) >= 3:
            scaling = throughputs[-1] / max(throughputs[0], 1e-12)
            scaling_bound = "compute-bound" if scaling > 0.5 * (batch_sizes[-1] / batch_sizes[0]) else "memory-bound"
        else:
            scaling_bound = heuristic_bound

        return {
            "scaling_results": results,
            "flops_per_sample": flops_per_sample,
            "arithmetic_intensity": ai,
            "heuristic_classification": heuristic_bound,
            "scaling_classification": scaling_bound,
        }

    def print_report(self, result: Dict[str, Any]):
        print("\n=== Bottleneck Analysis ===")
        print(f"  FLOPS per sample       : {result['flops_per_sample'] / 1e6:.1f} MFLOPS")
        print(f"  Arithmetic intensity   : {result['arithmetic_intensity']:.1f} FLOP/byte")
        print(f"  Heuristic (AI-based)   : {result['heuristic_classification']}")
        print(f"  Scaling test result    : {result['scaling_classification']}")
        print(f"\n  {'Batch':>6s} {'Time (ms)':>10s} {'Throughput':>12s}")
        print("  " + "-" * 30)
        for r in result["scaling_results"]:
            print(f"  {r['batch_size']:>6d} {r['time_ms']:>10.2f} {r['throughput']:>12.1f} samples/s")
