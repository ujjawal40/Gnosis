"""
Profiling & Performance Analysis from First Principles
======================================================

Build the analytical tools that GPU engineers use to reason about performance
*before* touching a profiler. Pure NumPy — no CUDA, no torch.

PART 1 — Roofline Model
PART 2 — Arithmetic Intensity Calculator
PART 3 — Amdahl's Law
PART 4 — Communication Bottleneck Estimation
PART 5 — Performance Modeling for Neural Networks
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# PART 1: Roofline Model
# ---------------------------------------------------------------------------

@dataclass
class GPUSpec:
    """Hardware specification for a GPU."""
    name: str
    peak_flops_tflops: float      # peak FP32 TFLOPS
    peak_bandwidth_tb_s: float    # peak memory bandwidth in TB/s
    tensor_core_tflops: float = 0.0  # peak FP16 tensor-core TFLOPS

    @property
    def peak_flops(self) -> float:
        """Peak FLOPS (raw float)."""
        return self.peak_flops_tflops * 1e12

    @property
    def peak_bandwidth(self) -> float:
        """Peak bandwidth in bytes/s."""
        return self.peak_bandwidth_tb_s * 1e12

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity (FLOP/byte) where compute == memory ceiling."""
        return self.peak_flops / self.peak_bandwidth


KNOWN_GPUS = {
    "A100_80GB": GPUSpec("A100-80GB-SXM", 19.5, 2.039, 312.0),
    "H100_SXM":  GPUSpec("H100-SXM",      66.9, 3.35,  989.0),
    "RTX_4090":  GPUSpec("RTX 4090",       82.6, 1.008, 330.0),
    "V100":      GPUSpec("V100-32GB",      15.7, 0.9,   125.0),
}


class RooflineModel:
    """Roofline performance model for a given GPU."""

    def __init__(self, gpu: GPUSpec):
        self.gpu = gpu

    def attainable_flops(self, arithmetic_intensity: float) -> float:
        """Maximum FLOPS for a kernel with given arithmetic intensity (FLOP/byte)."""
        memory_ceiling = arithmetic_intensity * self.gpu.peak_bandwidth
        return min(self.gpu.peak_flops, memory_ceiling)

    def is_compute_bound(self, arithmetic_intensity: float) -> bool:
        return arithmetic_intensity >= self.gpu.ridge_point

    def efficiency(self, arithmetic_intensity: float, achieved_flops: float) -> float:
        """Fraction of attainable peak actually achieved."""
        return achieved_flops / self.attainable_flops(arithmetic_intensity)

    def classify_operations(self) -> Dict[str, dict]:
        """Classify common DL operations as compute- or memory-bound."""
        ops = {
            "matmul_large":    {"ai": 128.0,  "desc": "GEMM (M=N=K=4096)"},
            "matmul_small":    {"ai": 16.0,   "desc": "GEMM (M=N=K=256)"},
            "elementwise_add": {"ai": 0.083,  "desc": "C = A + B (FP32)"},
            "elementwise_mul": {"ai": 0.083,  "desc": "C = A * B (FP32)"},
            "softmax":         {"ai": 0.4,    "desc": "softmax over last dim"},
            "layer_norm":      {"ai": 0.5,    "desc": "layer normalization"},
            "reduction_sum":   {"ai": 0.25,   "desc": "sum reduction"},
            "attention_512":   {"ai": 8.0,    "desc": "attention seq_len=512, d=64"},
            "attention_4096":  {"ai": 64.0,   "desc": "attention seq_len=4096, d=64"},
            "gelu":            {"ai": 0.167,  "desc": "GELU activation (FP32)"},
        }
        for name, op in ops.items():
            ai = op["ai"]
            op["bound"] = "compute" if self.is_compute_bound(ai) else "memory"
            op["attainable_tflops"] = self.attainable_flops(ai) / 1e12
        return ops

    def roofline_curve(self, ai_range: np.ndarray) -> np.ndarray:
        """Vectorised attainable FLOPS across arithmetic intensities."""
        mem_ceiling = ai_range * self.gpu.peak_bandwidth
        return np.minimum(self.gpu.peak_flops, mem_ceiling)


# ---------------------------------------------------------------------------
# PART 2: Arithmetic Intensity Calculator
# ---------------------------------------------------------------------------

class ArithmeticIntensityCalculator:
    """Exact arithmetic-intensity formulas for common DL operations.

    Arithmetic intensity  =  FLOPs / bytes_moved
    Higher AI → more likely to be compute-bound.
    """

    @staticmethod
    def matmul(M: int, N: int, K: int, dtype_bytes: int = 4) -> dict:
        """Matrix multiply C[M,N] = A[M,K] @ B[K,N]."""
        flops = 2 * M * N * K                     # multiply-add
        bytes_moved = (M * K + K * N + M * N) * dtype_bytes
        return {"op": f"matmul({M},{K},{N})", "flops": flops,
                "bytes": bytes_moved, "ai": flops / bytes_moved}

    @staticmethod
    def convolution(batch: int, C_in: int, C_out: int,
                    H: int, W: int, K: int, dtype_bytes: int = 4) -> dict:
        """2-D convolution (stride=1, same padding)."""
        flops = 2 * batch * C_out * H * W * C_in * K * K
        input_bytes = batch * C_in * H * W * dtype_bytes
        weight_bytes = C_out * C_in * K * K * dtype_bytes
        output_bytes = batch * C_out * H * W * dtype_bytes
        total_bytes = input_bytes + weight_bytes + output_bytes
        return {"op": f"conv2d(B={batch},Cin={C_in},Cout={C_out},K={K})",
                "flops": flops, "bytes": total_bytes, "ai": flops / total_bytes}

    @staticmethod
    def batch_norm(batch: int, channels: int, H: int, W: int,
                   dtype_bytes: int = 4) -> dict:
        """Batch normalisation (inference)."""
        numel = batch * channels * H * W
        flops = 4 * numel    # subtract mean, div std, scale, shift
        bytes_moved = (numel + 2 * channels + numel) * dtype_bytes  # in + params + out
        return {"op": f"batch_norm(B={batch},C={channels})",
                "flops": flops, "bytes": bytes_moved, "ai": flops / bytes_moved}

    @staticmethod
    def layer_norm(batch: int, seq_len: int, d_model: int,
                   dtype_bytes: int = 4) -> dict:
        """Layer normalisation."""
        numel = batch * seq_len * d_model
        flops = 5 * numel    # mean, variance, subtract, div, scale+shift
        bytes_moved = (numel + 2 * d_model + numel) * dtype_bytes
        return {"op": f"layer_norm(B={batch},S={seq_len},D={d_model})",
                "flops": flops, "bytes": bytes_moved, "ai": flops / bytes_moved}

    @staticmethod
    def softmax(batch: int, seq_len: int, dtype_bytes: int = 4) -> dict:
        """Softmax over last dimension."""
        flops = 5 * batch * seq_len  # max, sub, exp, sum, div
        bytes_moved = 2 * batch * seq_len * dtype_bytes  # read + write
        return {"op": f"softmax(B={batch},N={seq_len})",
                "flops": flops, "bytes": bytes_moved, "ai": flops / bytes_moved}

    @staticmethod
    def gelu(numel: int, dtype_bytes: int = 4) -> dict:
        """GELU activation (approximate: x * sigmoid(1.702 * x))."""
        flops = 5 * numel  # mul, sigmoid(~3 ops), mul
        bytes_moved = 2 * numel * dtype_bytes
        return {"op": f"gelu({numel})", "flops": flops,
                "bytes": bytes_moved, "ai": flops / bytes_moved}

    @staticmethod
    def attention(batch: int, heads: int, seq_len: int, d_head: int,
                  dtype_bytes: int = 4) -> dict:
        """Scaled dot-product attention (single head, fused)."""
        qk_flops = 2 * batch * heads * seq_len * seq_len * d_head
        softmax_flops = 5 * batch * heads * seq_len * seq_len
        av_flops = 2 * batch * heads * seq_len * seq_len * d_head
        total_flops = qk_flops + softmax_flops + av_flops

        q_bytes = batch * heads * seq_len * d_head * dtype_bytes
        kv_bytes = 2 * q_bytes
        attn_matrix_bytes = batch * heads * seq_len * seq_len * dtype_bytes
        out_bytes = q_bytes
        total_bytes = q_bytes + kv_bytes + attn_matrix_bytes + out_bytes
        return {"op": f"attention(B={batch},H={heads},N={seq_len},d={d_head})",
                "flops": total_flops, "bytes": total_bytes,
                "ai": total_flops / total_bytes}


# ---------------------------------------------------------------------------
# PART 3: Amdahl's Law
# ---------------------------------------------------------------------------

class AmdahlsLaw:
    """Model parallel speedup with Amdahl's law."""

    @staticmethod
    def speedup(parallel_fraction: float, num_processors: int) -> float:
        """S(p, N) = 1 / ((1 - p) + p / N)."""
        serial_fraction = 1.0 - parallel_fraction
        return 1.0 / (serial_fraction + parallel_fraction / num_processors)

    @staticmethod
    def max_speedup(parallel_fraction: float) -> float:
        """Theoretical maximum as N → ∞: 1 / (1 - p)."""
        return 1.0 / (1.0 - parallel_fraction)

    @staticmethod
    def training_loop_analysis() -> Dict[str, dict]:
        """Break a typical training loop into components and analyse speedup.

        Typical breakdown (single-GPU):
            Forward:      40 %  — parallelisable across data
            Backward:     40 %  — parallelisable across data
            Data loading: 10 %  — parallelisable with prefetch / multi-worker
            Optimiser:    10 %  — mostly serial (parameter update)
        """
        components = {
            "forward":     {"fraction": 0.40, "parallelisable": True},
            "backward":    {"fraction": 0.40, "parallelisable": True},
            "data_load":   {"fraction": 0.10, "parallelisable": True},
            "optimiser":   {"fraction": 0.10, "parallelisable": False},
        }
        parallel_fraction = sum(
            c["fraction"] for c in components.values() if c["parallelisable"]
        )
        gpu_counts = [1, 2, 4, 8, 16, 32, 64]
        results = []
        for n in gpu_counts:
            s = AmdahlsLaw.speedup(parallel_fraction, n)
            eff = s / n * 100
            results.append({"gpus": n, "speedup": s, "efficiency_pct": eff})
        return {
            "components": components,
            "parallel_fraction": parallel_fraction,
            "max_speedup": AmdahlsLaw.max_speedup(parallel_fraction),
            "scaling": results,
        }


# ---------------------------------------------------------------------------
# PART 4: Communication Bottleneck Estimation
# ---------------------------------------------------------------------------

@dataclass
class InterconnectSpec:
    name: str
    bandwidth_gb_s: float   # unidirectional GB/s per link
    latency_us: float       # per-message latency in µs

INTERCONNECTS = {
    "NVLink_A100":  InterconnectSpec("NVLink (A100)", 300, 1.0),
    "NVLink_H100":  InterconnectSpec("NVLink (H100)", 450, 0.7),
    "PCIe_4":       InterconnectSpec("PCIe 4.0 x16",  25,  2.5),
    "InfiniBand":   InterconnectSpec("InfiniBand HDR", 25,  1.5),
}


class CommunicationBottleneck:
    """Estimate when communication dominates in distributed training."""

    @staticmethod
    def ring_allreduce_time(data_bytes: int, num_gpus: int,
                            link: InterconnectSpec) -> float:
        """Time for ring all-reduce in seconds.

        Ring all-reduce transfers 2(N-1)/N * data in two phases.
        """
        volume = 2 * (num_gpus - 1) / num_gpus * data_bytes
        transfer_s = volume / (link.bandwidth_gb_s * 1e9)
        latency_s = 2 * (num_gpus - 1) * link.latency_us * 1e-6
        return transfer_s + latency_s

    @staticmethod
    def compute_comm_overlap(compute_time_s: float, comm_time_s: float,
                             overlap_fraction: float = 0.0) -> dict:
        """Effective step time with optional overlap of backward and allreduce.

        With gradient bucketing, communication of earlier gradients can overlap
        with computation of later gradients.
        """
        overlapped_comm = comm_time_s * (1 - overlap_fraction)
        total_time = compute_time_s + overlapped_comm
        comm_pct = overlapped_comm / total_time * 100
        return {
            "compute_s": compute_time_s,
            "comm_s": comm_time_s,
            "overlap": overlap_fraction,
            "effective_step_s": total_time,
            "comm_overhead_pct": comm_pct,
            "is_comm_bottleneck": comm_time_s > compute_time_s,
        }

    @staticmethod
    def scaling_efficiency(model_params: int, batch_time_s: float,
                           num_gpus_list: List[int],
                           link: InterconnectSpec,
                           overlap: float = 0.5,
                           dtype_bytes: int = 4) -> List[dict]:
        """Predict scaling efficiency across GPU counts."""
        data_bytes = model_params * dtype_bytes
        results = []
        for n in num_gpus_list:
            if n == 1:
                results.append({"gpus": n, "step_s": batch_time_s,
                                "speedup": 1.0, "efficiency_pct": 100.0})
                continue
            comm = CommunicationBottleneck.ring_allreduce_time(
                data_bytes, n, link)
            info = CommunicationBottleneck.compute_comm_overlap(
                batch_time_s, comm, overlap)
            ideal_speedup = n
            actual_speedup = batch_time_s / info["effective_step_s"] * n
            eff = actual_speedup / ideal_speedup * 100
            results.append({"gpus": n, "step_s": info["effective_step_s"],
                            "speedup": actual_speedup, "efficiency_pct": eff,
                            "comm_overhead_pct": info["comm_overhead_pct"]})
        return results


# ---------------------------------------------------------------------------
# PART 5: Performance Modeling for Neural Networks
# ---------------------------------------------------------------------------

@dataclass
class TransformerConfig:
    num_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    d_ff: int = 3072        # feed-forward hidden dim (usually 4 * d_model)
    seq_len: int = 512
    batch_size: int = 32
    dtype_bytes: int = 4    # 4 = FP32, 2 = FP16


class PerformanceModeler:
    """Estimate FLOPS, memory, and runtime for a Transformer model."""

    def __init__(self, config: TransformerConfig, gpu: GPUSpec):
        self.cfg = config
        self.gpu = gpu

    def layer_flops(self) -> dict:
        """FLOPs per transformer layer (forward pass only)."""
        B, S, D, H = (self.cfg.batch_size, self.cfg.seq_len,
                       self.cfg.d_model, self.cfg.n_heads)
        d_head = D // H
        d_ff = self.cfg.d_ff

        qkv_proj  = 3 * 2 * B * S * D * D            # Q, K, V projections
        attn_qk   = 2 * B * H * S * S * d_head        # Q @ K^T
        attn_soft  = 5 * B * H * S * S                 # softmax
        attn_v    = 2 * B * H * S * S * d_head         # attn @ V
        out_proj  = 2 * B * S * D * D                  # output projection
        ff_up     = 2 * B * S * D * d_ff               # FFN first linear
        ff_act    = 5 * B * S * d_ff                    # GELU
        ff_down   = 2 * B * S * d_ff * D               # FFN second linear
        ln        = 2 * 5 * B * S * D                   # 2 layer norms

        return {
            "qkv_proj": qkv_proj, "attn_qk": attn_qk,
            "attn_softmax": attn_soft, "attn_v": attn_v,
            "out_proj": out_proj, "ff_up": ff_up,
            "ff_activation": ff_act, "ff_down": ff_down,
            "layer_norm": ln,
        }

    def total_flops(self, include_backward: bool = True) -> int:
        """Total FLOPs for one training step (forward + backward)."""
        layer = sum(self.layer_flops().values())
        total_fwd = layer * self.cfg.num_layers
        multiplier = 3 if include_backward else 1  # backward ≈ 2× forward
        return total_fwd * multiplier

    def parameter_count(self) -> int:
        D, d_ff = self.cfg.d_model, self.cfg.d_ff
        per_layer = (4 * D * D     # QKV + out proj
                     + 2 * D * d_ff  # FFN up + down
                     + 4 * D)        # biases + layer norm
        return per_layer * self.cfg.num_layers

    def activation_memory(self) -> dict:
        """Peak activation memory per layer (bytes)."""
        B, S, D, H = (self.cfg.batch_size, self.cfg.seq_len,
                       self.cfg.d_model, self.cfg.n_heads)
        bpe = self.cfg.dtype_bytes

        qkv        = 3 * B * S * D * bpe
        attn_scores = B * H * S * S * bpe
        attn_probs  = B * H * S * S * bpe
        attn_out    = B * S * D * bpe
        ff_hidden   = B * S * self.cfg.d_ff * bpe
        residuals   = 2 * B * S * D * bpe

        per_layer = qkv + attn_scores + attn_probs + attn_out + ff_hidden + residuals
        return {
            "per_layer_bytes": per_layer,
            "per_layer_mb": per_layer / 1e6,
            "total_bytes": per_layer * self.cfg.num_layers,
            "total_mb": per_layer * self.cfg.num_layers / 1e6,
        }

    def estimated_runtime_ms(self, include_backward: bool = True) -> float:
        """Estimated runtime assuming perfect GPU utilisation (theoretical min)."""
        flops = self.total_flops(include_backward)
        return flops / self.gpu.peak_flops * 1000  # ms

    def memory_breakdown(self) -> dict:
        """Full memory breakdown: params + optim + activations."""
        params = self.parameter_count()
        bpe = self.cfg.dtype_bytes
        param_mem = params * bpe
        grad_mem = params * bpe
        optim_mem = params * 8  # Adam: 2 FP32 states per param = 8 bytes
        act_mem = self.activation_memory()["total_bytes"]

        total = param_mem + grad_mem + optim_mem + act_mem
        return {
            "parameters_mb": param_mem / 1e6,
            "gradients_mb": grad_mem / 1e6,
            "optimizer_mb": optim_mem / 1e6,
            "activations_mb": act_mem / 1e6,
            "total_mb": total / 1e6,
        }

    def summary(self) -> dict:
        return {
            "model": f"{self.cfg.num_layers}L-{self.cfg.d_model}D",
            "params": f"{self.parameter_count()/1e6:.1f}M",
            "total_tflops": self.total_flops() / 1e12,
            "est_runtime_ms": self.estimated_runtime_ms(),
            "memory": self.memory_breakdown(),
        }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def demo():
    print("=" * 70)
    print(" PROFILING & PERFORMANCE ANALYSIS FROM FIRST PRINCIPLES")
    print("=" * 70)

    # --- Part 1: Roofline ---
    gpu = KNOWN_GPUS["A100_80GB"]
    roof = RooflineModel(gpu)
    print(f"\n--- PART 1: Roofline Model ({gpu.name}) ---")
    print(f"Peak compute : {gpu.peak_flops_tflops:.1f} TFLOPS (FP32)")
    print(f"Peak bandwidth: {gpu.peak_bandwidth_tb_s:.3f} TB/s")
    print(f"Ridge point   : {gpu.ridge_point:.1f} FLOP/byte")
    print(f"\nOperation classification:")
    print(f"  {'Operation':<25} {'AI (F/B)':<12} {'Bound':<10} {'Attainable TFLOPS'}")
    print(f"  {'-'*25} {'-'*12} {'-'*10} {'-'*18}")
    for name, info in roof.classify_operations().items():
        print(f"  {info['desc']:<25} {info['ai']:<12.3f} {info['bound']:<10} "
              f"{info['attainable_tflops']:.2f}")

    # --- Part 2: Arithmetic intensity ---
    calc = ArithmeticIntensityCalculator
    print(f"\n--- PART 2: Arithmetic Intensity ---")
    ops = [
        calc.matmul(4096, 4096, 4096),
        calc.matmul(256, 256, 256),
        calc.convolution(32, 64, 128, 32, 32, 3),
        calc.layer_norm(32, 512, 768),
        calc.softmax(32, 1024),
        calc.gelu(32 * 512 * 768),
        calc.attention(32, 12, 512, 64),
        calc.attention(32, 12, 2048, 64),
    ]
    print(f"  {'Operation':<45} {'FLOPS':<14} {'Bytes':<14} {'AI (F/B)'}")
    print(f"  {'-'*45} {'-'*14} {'-'*14} {'-'*10}")
    for op in ops:
        print(f"  {op['op']:<45} {op['flops']:<14.2e} {op['bytes']:<14.2e} "
              f"{op['ai']:.2f}")

    # --- Part 3: Amdahl's law ---
    print(f"\n--- PART 3: Amdahl's Law (Training Loop) ---")
    analysis = AmdahlsLaw.training_loop_analysis()
    print(f"Parallelisable fraction: {analysis['parallel_fraction']:.0%}")
    print(f"Theoretical max speedup: {analysis['max_speedup']:.1f}x")
    print(f"\n  {'GPUs':<6} {'Speedup':<10} {'Efficiency'}")
    print(f"  {'-'*6} {'-'*10} {'-'*10}")
    for r in analysis["scaling"]:
        print(f"  {r['gpus']:<6} {r['speedup']:<10.2f} {r['efficiency_pct']:.1f}%")

    # --- Part 4: Communication bottleneck ---
    print(f"\n--- PART 4: Communication Bottleneck ---")
    link = INTERCONNECTS["NVLink_A100"]
    model_params = 125_000_000  # 125M params (GPT-2 small)
    batch_time = 0.05           # 50 ms per step
    print(f"Model: 125M params, batch step: {batch_time*1000:.0f} ms")
    print(f"Interconnect: {link.name} ({link.bandwidth_gb_s} GB/s)")
    results = CommunicationBottleneck.scaling_efficiency(
        model_params, batch_time, [1, 2, 4, 8, 16, 32], link, overlap=0.5)
    print(f"\n  {'GPUs':<6} {'Step (ms)':<12} {'Speedup':<10} {'Efficiency':<12} {'Comm %'}")
    print(f"  {'-'*6} {'-'*12} {'-'*10} {'-'*12} {'-'*8}")
    for r in results:
        comm_pct = r.get("comm_overhead_pct", 0)
        print(f"  {r['gpus']:<6} {r['step_s']*1000:<12.2f} {r['speedup']:<10.2f} "
              f"{r['efficiency_pct']:<12.1f} {comm_pct:.1f}%")

    # --- Part 5: Performance modelling ---
    print(f"\n--- PART 5: Performance Modeling ---")
    configs = [
        TransformerConfig(6, 512, 8, 2048, 512, 32),     # small
        TransformerConfig(12, 768, 12, 3072, 512, 32),    # GPT-2 small-ish
        TransformerConfig(24, 1024, 16, 4096, 1024, 16),  # medium
    ]
    gpu = KNOWN_GPUS["A100_80GB"]
    print(f"GPU: {gpu.name}")
    print(f"\n  {'Model':<14} {'Params':<10} {'TFLOPS':<10} {'Est (ms)':<10} "
          f"{'Params MB':<10} {'Act MB':<10} {'Total MB'}")
    print(f"  {'-'*14} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for cfg in configs:
        pm = PerformanceModeler(cfg, gpu)
        s = pm.summary()
        mem = s["memory"]
        print(f"  {s['model']:<14} {s['params']:<10} {s['total_tflops']:<10.3f} "
              f"{s['est_runtime_ms']:<10.2f} {mem['parameters_mb']:<10.1f} "
              f"{mem['activations_mb']:<10.1f} {mem['total_mb']:.1f}")

    print(f"\nDetailed breakdown for GPT-2–class (12L-768D):")
    pm = PerformanceModeler(configs[1], gpu)
    layer_f = pm.layer_flops()
    total_layer = sum(layer_f.values())
    for name, flops in layer_f.items():
        pct = flops / total_layer * 100
        print(f"  {name:<20} {flops/1e9:>8.2f} GFLOPS  ({pct:5.1f}%)")

    mem = pm.memory_breakdown()
    print(f"\nMemory breakdown:")
    for k, v in mem.items():
        print(f"  {k:<20} {v:>10.1f} MB")

    print("\n" + "=" * 70)
    print(" All profiling analyses complete.")
    print("=" * 70)


if __name__ == "__main__":
    demo()
