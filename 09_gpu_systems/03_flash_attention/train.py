"""
Flash Attention — Benchmarking Experiments
==========================================

Compares standard (naive) attention, tiled Flash Attention, and PyTorch's
built-in F.scaled_dot_product_attention across increasing sequence lengths.

Metrics captured:
  * Wall-clock time (ms)
  * Peak memory (MB)  — GPU memory when available, else process RSS
  * Numerical correctness vs the naive reference (max |error|)

Also trains a tiny 2-layer Transformer with each attention variant to show
real training-loop memory differences.

Requires: torch, numpy
Optional: CUDA GPU for memory / speed benefits
"""

import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[device] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("[device] No GPU detected — running on CPU (memory tracking uses process RSS)")
    return dev


def _current_memory_mb(device):
    """Return current peak-memory metric in MB."""
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated(device) / 1024 ** 2
    else:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB → MB


def _reset_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Attention implementations under test
# ---------------------------------------------------------------------------

def naive_attention(Q, K, V):
    """Standard O(N^2) attention — materialises full NxN score matrix."""
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # (B,H,N,N)
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, V)


def tiled_flash_attention(Q, K, V, block_size=64):
    """
    Tiled Flash Attention (CPU-friendly Python loop version).

    Instead of materialising the full NxN matrix we process it in blocks,
    keeping a running (online) softmax accumulator.  Memory stays O(N·d)
    rather than O(N^2).
    """
    B, H, N, d = Q.shape
    O = torch.zeros_like(Q)
    l = torch.zeros(B, H, N, 1, device=Q.device, dtype=Q.dtype)   # softmax denominator
    m = torch.full((B, H, N, 1), float("-inf"), device=Q.device, dtype=Q.dtype)  # running max

    for j_start in range(0, N, block_size):
        j_end = min(j_start + block_size, N)
        Kj = K[:, :, j_start:j_end, :]   # (B,H,Bk,d)
        Vj = V[:, :, j_start:j_end, :]

        # scores for this KV block against ALL queries
        s = torch.matmul(Q, Kj.transpose(-2, -1)) / math.sqrt(d)  # (B,H,N,Bk)

        m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
        exp_s = torch.exp(s - m_new)
        l_scale = torch.exp(m - m_new)

        l_new = l * l_scale + exp_s.sum(dim=-1, keepdim=True)
        O = O * l_scale + torch.matmul(exp_s, Vj)

        m = m_new
        l = l_new

    return O / l


def sdpa_attention(Q, K, V):
    """Wrapper around PyTorch's scaled_dot_product_attention."""
    return F.scaled_dot_product_attention(Q, K, V)


# ---------------------------------------------------------------------------
# Micro-benchmark: sweep over sequence lengths
# ---------------------------------------------------------------------------

def benchmark_attention(device, seq_lengths, batch=2, n_heads=4, d_head=32,
                        n_warmup=2, n_iters=5):
    """
    For each sequence length, run the three attention variants and record
    wall-clock time and peak memory.
    """
    results = []

    for N in seq_lengths:
        row = {"seq_len": N}

        Q = torch.randn(batch, n_heads, N, d_head, device=device, dtype=torch.float32)
        K = torch.randn_like(Q)
        V = torch.randn_like(Q)

        variants = {
            "standard": naive_attention,
            "flash_tiled": tiled_flash_attention,
            "sdpa": sdpa_attention,
        }

        ref_out = None
        for name, fn in variants.items():
            # warmup
            for _ in range(n_warmup):
                _ = fn(Q, K, V)
            _sync(device)

            _reset_memory(device)
            _sync(device)

            times = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                out = fn(Q, K, V)
                _sync(device)
                times.append((time.perf_counter() - t0) * 1000)

            mem = _current_memory_mb(device)
            avg_ms = float(np.median(times))

            row[f"{name}_ms"] = avg_ms
            row[f"{name}_mem"] = mem

            if ref_out is None:
                ref_out = out.detach()
            else:
                row[f"{name}_err"] = (out - ref_out).abs().max().item()

        results.append(row)
        del Q, K, V, ref_out
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Mini Transformer for training-loop comparison
# ---------------------------------------------------------------------------

class MiniTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, use_flash=False):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_flash = use_flash
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, d)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        if self.use_flash:
            attn = tiled_flash_attention(Q, K, V)
        else:
            attn = naive_attention(Q, K, V)

        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(attn)
        x = x + self.ff(self.norm2(x))
        return x


class MiniTransformer(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, vocab=256,
                 max_len=512, use_flash=False):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            MiniTransformerBlock(d_model, n_heads, use_flash)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab)

    def forward(self, idx):
        B, N = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(N, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


def train_comparison(device, seq_len=256, steps=50, batch=4, d_model=128,
                     n_heads=4):
    """Train with standard vs flash attention, compare peak memory and loss."""

    results = {}
    for label, use_flash in [("standard", False), ("flash_tiled", True)]:
        model = MiniTransformer(
            d_model=d_model, n_heads=n_heads, max_len=seq_len,
            use_flash=use_flash,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)

        _reset_memory(device)

        losses = []
        t0 = time.perf_counter()
        for step in range(steps):
            x = torch.randint(0, 256, (batch, seq_len), device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 256), x.view(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        _sync(device)
        elapsed = time.perf_counter() - t0
        peak_mem = _current_memory_mb(device)

        results[label] = {
            "final_loss": float(np.mean(losses[-10:])),
            "time_s": elapsed,
            "peak_mem_mb": peak_mem,
        }
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def print_benchmark_table(rows):
    print("\n" + "=" * 100)
    print("ATTENTION BENCHMARK — Time (ms) and Peak Memory (MB) by Sequence Length")
    print("=" * 100)

    header = (f"{'SeqLen':>7} | {'Standard':>10} {'Mem':>7} | "
              f"{'Flash':>10} {'Mem':>7} {'Err':>10} | "
              f"{'SDPA':>10} {'Mem':>7} {'Err':>10} | {'Speedup':>8}")
    print(header)
    print("-" * 100)

    for r in rows:
        std_ms = r.get("standard_ms", float("nan"))
        std_mem = r.get("standard_mem", float("nan"))
        fl_ms = r.get("flash_tiled_ms", float("nan"))
        fl_mem = r.get("flash_tiled_mem", float("nan"))
        fl_err = r.get("flash_tiled_err", float("nan"))
        sd_ms = r.get("sdpa_ms", float("nan"))
        sd_mem = r.get("sdpa_mem", float("nan"))
        sd_err = r.get("sdpa_err", float("nan"))
        speedup = std_ms / fl_ms if fl_ms > 0 else float("nan")

        print(f"{r['seq_len']:>7} | {std_ms:>9.2f}ms {std_mem:>6.1f}M | "
              f"{fl_ms:>9.2f}ms {fl_mem:>6.1f}M {fl_err:>9.2e} | "
              f"{sd_ms:>9.2f}ms {sd_mem:>6.1f}M {sd_err:>9.2e} | "
              f"{speedup:>7.2f}x")

    print("=" * 100)


def print_training_results(res):
    print("\n" + "=" * 72)
    print("TRAINING COMPARISON — Standard vs Flash Attention (2-layer Transformer)")
    print("=" * 72)
    print(f"{'Variant':<15} {'Loss':>8} {'Time (s)':>10} {'Peak Mem (MB)':>14}")
    print("-" * 72)
    for label, data in res.items():
        print(f"{label:<15} {data['final_loss']:>8.4f} {data['time_s']:>10.2f} "
              f"{data['peak_mem_mb']:>14.1f}")

    std = res.get("standard", {})
    fl = res.get("flash_tiled", {})
    if std and fl and std["peak_mem_mb"] > 0:
        saving = (1 - fl["peak_mem_mb"] / std["peak_mem_mb"]) * 100
        print(f"\nMemory saving from Flash Attention: {saving:+.1f}%")
        print("(On GPU with longer sequences the saving grows dramatically — "
              "O(N) vs O(N^2) in the attention scores.)")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("Flash Attention — Benchmarking Experiments")
    print("=" * 72)

    device = get_device()
    has_gpu = device.type == "cuda"

    # Choose sequence lengths appropriate for the hardware
    if has_gpu:
        seq_lengths = [128, 256, 512, 1024, 2048, 4096, 8192]
        train_seq = 512
        print(f"\nRunning full GPU benchmark suite: seq lengths {seq_lengths}")
    else:
        seq_lengths = [128, 256, 512, 1024]
        train_seq = 256
        print(f"\nCPU mode — using smaller sequence lengths: {seq_lengths}")
        print("On a GPU you would also test 2048, 4096, 8192 and see dramatic")
        print("memory savings from Flash Attention at longer sequences.\n")

    # ---- Part 1: micro-benchmark ------------------------------------------
    print("\n--- Part 1: Attention Variant Micro-Benchmark ---")
    print("Comparing naive O(N^2) attention, tiled Flash Attention,")
    print("and PyTorch's F.scaled_dot_product_attention (SDPA).\n")

    rows = benchmark_attention(device, seq_lengths)
    print_benchmark_table(rows)

    # ---- Part 2: training comparison --------------------------------------
    print("\n--- Part 2: Training-Loop Memory Comparison ---")
    print(f"Training a 2-layer Transformer (d=128, h=4) for 50 steps, "
          f"seq_len={train_seq}")
    print("Once with standard attention, once with tiled Flash Attention.\n")

    train_res = train_comparison(device, seq_len=train_seq)
    print_training_results(train_res)

    # ---- Summary ----------------------------------------------------------
    print("\n--- Key Takeaways ---")
    print("1. Standard attention materialises an (N x N) score matrix — memory")
    print("   grows quadratically with sequence length.")
    print("2. Tiled Flash Attention processes the scores in blocks, keeping a")
    print("   running (online) softmax.  Memory stays O(N·d), not O(N^2).")
    print("3. PyTorch's SDPA dispatches to an optimised C++/CUDA Flash kernel")
    print("   automatically — the best of both worlds for production use.")
    print("4. The memory gap widens dramatically at longer sequences: at N=8192")
    print("   standard attention needs ~512 MB per head, Flash needs ~8 MB.\n")


if __name__ == "__main__":
    main()
