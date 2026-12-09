"""
Profiling Deep Learning Models — Experiments
=============================================
Profile a Transformer forward/backward pass to identify bottlenecks,
compute arithmetic intensity, and classify operations as compute-bound
or memory-bound using the roofline model.
"""

import time
import numpy as np
import torch
import torch.nn as nn


def get_device():
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name()}")
        return torch.device("cuda")
    print("Using CPU (GPU profiling features will be limited)")
    return torch.device("cpu")


# ── Minimal Transformer for profiling ────────────────────────────────

class ProfiledTransformer(nn.Module):
    def __init__(self, d_model=256, n_heads=4, n_layers=2, d_ff=1024, seq_len=128):
        super().__init__()
        self.embedding = nn.Linear(d_model, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
                dropout=0.0, batch_first=True,
            )
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, 10)

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x.mean(dim=1))


# ── FLOP estimation ─────────────────────────────────────────────────

def estimate_transformer_flops(batch, seq, d_model, n_heads, d_ff, n_layers):
    """Estimate forward-pass FLOPs for one transformer encoder layer."""
    d_k = d_model // n_heads
    qkv_proj = 3 * 2 * batch * seq * d_model * d_model
    attn_scores = 2 * batch * n_heads * seq * seq * d_k
    attn_values = 2 * batch * n_heads * seq * d_k * seq
    out_proj = 2 * batch * seq * d_model * d_model
    ff1 = 2 * batch * seq * d_model * d_ff
    ff2 = 2 * batch * seq * d_ff * d_model
    per_layer = qkv_proj + attn_scores + attn_values + out_proj + ff1 + ff2
    return per_layer * n_layers


def estimate_attention_flops(batch, seq, d_model, n_heads):
    d_k = d_model // n_heads
    qkv = 3 * 2 * batch * seq * d_model * d_model
    scores = 2 * batch * n_heads * seq * seq * d_k
    values = 2 * batch * n_heads * seq * d_k * seq
    proj = 2 * batch * seq * d_model * d_model
    return qkv + scores + values + proj


def estimate_ffn_flops(batch, seq, d_model, d_ff):
    return 2 * (2 * batch * seq * d_model * d_ff)


# ── Timing helpers ───────────────────────────────────────────────────

def time_fn(fn, *args, warmup=2, repeats=5, device=None):
    for _ in range(warmup):
        fn(*args)
    if device and device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(repeats):
        if device and device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = fn(*args)
        if device and device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.median(times), result


# ── Experiment 1: Per-operation profiling ────────────────────────────

def profile_operations(device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Per-Operation Profiling")
    print("=" * 70)

    B, S, D, H, D_FF = 16, 128, 256, 4, 1024
    x = torch.randn(B, S, D, device=device)
    w_qkv = nn.Linear(D, 3 * D).to(device)
    w_out = nn.Linear(D, D).to(device)
    ff1 = nn.Linear(D, D_FF).to(device)
    ff2 = nn.Linear(D_FF, D).to(device)
    ln = nn.LayerNorm(D).to(device)

    ops = {}

    # QKV projection
    t, _ = time_fn(lambda: w_qkv(x), warmup=3, repeats=10, device=device)
    ops["QKV Projection"] = {
        "time_ms": t * 1000,
        "flops": 2 * B * S * D * 3 * D,
        "bytes": (B * S * D + B * S * 3 * D + D * 3 * D) * 4,
    }

    # Attention scores
    d_k = D // H
    q = torch.randn(B, H, S, d_k, device=device)
    k = torch.randn(B, H, S, d_k, device=device)
    v = torch.randn(B, H, S, d_k, device=device)
    t, _ = time_fn(lambda: torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5),
                   warmup=3, repeats=10, device=device)
    ops["Attention Scores"] = {
        "time_ms": t * 1000,
        "flops": 2 * B * H * S * S * d_k,
        "bytes": (B * H * S * d_k * 2 + B * H * S * S) * 4,
    }

    # Softmax
    scores = torch.randn(B, H, S, S, device=device)
    t, _ = time_fn(lambda: torch.softmax(scores, dim=-1),
                   warmup=3, repeats=10, device=device)
    ops["Softmax"] = {
        "time_ms": t * 1000,
        "flops": B * H * S * S * 5,  # max, sub, exp, sum, div
        "bytes": B * H * S * S * 4 * 2,
    }

    # Attention @ Values
    attn = torch.randn(B, H, S, S, device=device)
    t, _ = time_fn(lambda: torch.matmul(attn, v), warmup=3, repeats=10, device=device)
    ops["Attn x Values"] = {
        "time_ms": t * 1000,
        "flops": 2 * B * H * S * d_k * S,
        "bytes": (B * H * S * S + B * H * S * d_k * 2) * 4,
    }

    # FFN layer 1
    t, _ = time_fn(lambda: torch.relu(ff1(x)), warmup=3, repeats=10, device=device)
    ops["FFN Layer 1"] = {
        "time_ms": t * 1000,
        "flops": 2 * B * S * D * D_FF + B * S * D_FF,
        "bytes": (B * S * D + B * S * D_FF + D * D_FF) * 4,
    }

    # FFN layer 2
    h = torch.randn(B, S, D_FF, device=device)
    t, _ = time_fn(lambda: ff2(h), warmup=3, repeats=10, device=device)
    ops["FFN Layer 2"] = {
        "time_ms": t * 1000,
        "flops": 2 * B * S * D_FF * D,
        "bytes": (B * S * D_FF + B * S * D + D_FF * D) * 4,
    }

    # LayerNorm
    t, _ = time_fn(lambda: ln(x), warmup=3, repeats=10, device=device)
    ops["LayerNorm"] = {
        "time_ms": t * 1000,
        "flops": B * S * D * 5,
        "bytes": B * S * D * 4 * 2,
    }

    # Classify each operation
    if device.type == "cuda":
        peak_flops = 19.5e12   # ~A100 FP32 TFLOPS
        peak_bw = 2039e9       # A100 HBM bandwidth
    else:
        peak_flops = 500e9
        peak_bw = 50e9

    print(f"\n{'Operation':<20} {'Time (ms)':>10} {'GFLOPS':>10} {'AI':>10} {'Bound':>12}")
    print("-" * 65)
    for name, info in ops.items():
        ai = info["flops"] / max(info["bytes"], 1)
        ridge = peak_flops / peak_bw
        bound = "compute" if ai > ridge else "memory"
        gflops = info["flops"] / max(info["time_ms"] * 1e-3, 1e-9) / 1e9
        print(f"{name:<20} {info['time_ms']:>10.3f} {gflops:>10.1f} {ai:>10.1f} {bound:>12}")

    print(f"\nRidge point (AI where compute=memory bound): {peak_flops / peak_bw:.1f} FLOP/byte")
    return ops


# ── Experiment 2: Forward vs backward profiling ─────────────────────

def profile_forward_backward(device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Forward vs Backward Pass Timing")
    print("=" * 70)

    B, S, D = 16, 128, 256
    model = ProfiledTransformer(d_model=D, n_heads=4, n_layers=2).to(device)
    x = torch.randn(B, S, D, device=device)
    target = torch.randint(0, 10, (B,), device=device)
    criterion = nn.CrossEntropyLoss()

    # Forward
    fwd_time, out = time_fn(lambda: model(x), warmup=3, repeats=10, device=device)

    # Backward
    def fwd_bwd():
        model.zero_grad()
        out = model(x)
        loss = criterion(out, target)
        loss.backward()
        return loss

    total_time, _ = time_fn(fwd_bwd, warmup=3, repeats=10, device=device)
    bwd_time = total_time - fwd_time

    total_flops = estimate_transformer_flops(B, S, D, 4, 1024, 2)
    bwd_flops = total_flops * 2  # backward ≈ 2× forward FLOPs

    print(f"\nForward:  {fwd_time*1000:.2f} ms  |  {total_flops/fwd_time/1e9:.1f} GFLOPS")
    print(f"Backward: {bwd_time*1000:.2f} ms  |  {bwd_flops/bwd_time/1e9:.1f} GFLOPS")
    print(f"Ratio:    backward/forward = {bwd_time/fwd_time:.2f}x")
    print("(Backward is typically 2-3x forward due to gradient computation)")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        model.zero_grad()
        out = model(x)
        fwd_mem = torch.cuda.max_memory_allocated() / 1e6
        loss = criterion(out, target)
        loss.backward()
        total_mem = torch.cuda.max_memory_allocated() / 1e6
        print(f"\nPeak memory — forward: {fwd_mem:.1f} MB, total: {total_mem:.1f} MB")


# ── Experiment 3: Naive vs optimized ─────────────────────────────────

def compare_naive_vs_optimized(device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Naive vs Optimized (torch.compile)")
    print("=" * 70)

    B, S, D = 16, 128, 256
    model = ProfiledTransformer(d_model=D, n_heads=4, n_layers=2).to(device)
    x = torch.randn(B, S, D, device=device)

    naive_time, _ = time_fn(lambda: model(x), warmup=3, repeats=10, device=device)

    compiled = None
    try:
        compiled = torch.compile(model, mode="reduce-overhead")
        # Extra warm-up for compile
        comp_time, _ = time_fn(lambda: compiled(x), warmup=5, repeats=10, device=device)
    except Exception as e:
        print(f"torch.compile not available or failed: {e}")
        comp_time = None

    print(f"\nNaive forward:    {naive_time*1000:.2f} ms")
    if comp_time is not None:
        print(f"Compiled forward: {comp_time*1000:.2f} ms")
        speedup = naive_time / comp_time
        print(f"Speedup:          {speedup:.2f}x")
        print("(torch.compile fuses elementwise ops, reducing kernel launches)")
    else:
        print("Compiled forward: N/A")
        print("Install PyTorch 2.0+ with inductor backend for torch.compile")


# ── Experiment 4: Attention vs FFN breakdown ─────────────────────────

def attention_vs_ffn_breakdown(device):
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Attention vs FFN Time Breakdown")
    print("=" * 70)

    configs = [
        {"seq": 64, "d": 256, "ff": 1024},
        {"seq": 128, "d": 256, "ff": 1024},
        {"seq": 256, "d": 256, "ff": 1024},
        {"seq": 512, "d": 256, "ff": 1024},
    ]
    B, H = 8, 4

    print(f"\n{'Seq Len':>8} {'Attn ms':>10} {'FFN ms':>10} {'Attn %':>8} {'Dominant':>10}")
    print("-" * 50)

    for cfg in configs:
        S, D, D_FF = cfg["seq"], cfg["d"], cfg["ff"]
        x = torch.randn(B, S, D, device=device)
        attn_layer = nn.MultiheadAttention(D, H, batch_first=True, dropout=0.0).to(device)
        ff = nn.Sequential(nn.Linear(D, D_FF), nn.ReLU(), nn.Linear(D_FF, D)).to(device)

        t_attn, _ = time_fn(lambda: attn_layer(x, x, x), warmup=3, repeats=10, device=device)
        t_ffn, _ = time_fn(lambda: ff(x), warmup=3, repeats=10, device=device)

        attn_pct = t_attn / (t_attn + t_ffn) * 100
        dominant = "Attention" if t_attn > t_ffn else "FFN"
        print(f"{S:>8} {t_attn*1000:>10.3f} {t_ffn*1000:>10.3f} {attn_pct:>7.1f}% {dominant:>10}")

    print("\nAs sequence length grows, attention's O(N^2) cost dominates over FFN's O(N).")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  PROFILING DEEP LEARNING MODELS")
    print("  Identify bottlenecks using timing, FLOPs, and roofline analysis")
    print("=" * 70)

    device = get_device()

    profile_operations(device)
    profile_forward_backward(device)
    compare_naive_vs_optimized(device)
    attention_vs_ffn_breakdown(device)

    print("\n" + "=" * 70)
    print("  KEY TAKEAWAYS")
    print("=" * 70)
    print("1. MatMul ops (QKV, FFN) are compute-bound → benefit from tensor cores")
    print("2. Softmax, LayerNorm are memory-bound → benefit from kernel fusion")
    print("3. Backward pass ≈ 2-3x forward in time and FLOPs")
    print("4. Attention cost grows quadratically with sequence length")
    print("5. torch.compile fuses memory-bound ops for significant speedup")


if __name__ == "__main__":
    main()
