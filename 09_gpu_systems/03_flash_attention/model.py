"""
Flash Attention — PyTorch Implementations
==========================================

Three implementations of scaled dot-product attention, from naive to optimized:

1. StandardAttention: Materializes the full N×N attention matrix. O(N²) memory.
2. FlashAttentionManual: Tiled algorithm that never materializes the full matrix.
   Uses online softmax (Milakov & Gimelshein 2018) to compute exact attention
   block-by-block with O(N) memory. Educational Python-loop version.
3. FlashAttentionNative: Wraps PyTorch's F.scaled_dot_product_attention which
   dispatches to the C++/CUDA FlashAttention kernel when available.

The tiling insight: softmax is decomposable. If you compute softmax over blocks
of keys, you can correct the running result as new blocks arrive using:
    m_new = max(m_old, m_block)
    l_new = l_old * exp(m_old - m_new) + l_block * exp(m_block - m_new)
This avoids ever storing the full N×N score matrix.

Reference: Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention
with IO-Awareness" (NeurIPS 2022)
"""

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Memory Tracking Utility
# ============================================================================

class MemoryTracker:
    """Context manager that measures peak GPU memory during a block.

    On CPU, tracks approximate tensor allocation via a manual counter.

    Usage:
        tracker = MemoryTracker(device)
        with tracker:
            output = model(input)
        print(f"Peak memory: {tracker.peak_mb:.2f} MB")
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.has_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.peak_bytes = 0
        self.allocated_before = 0
        self.peak_mb = 0.0

    def __enter__(self):
        if self.has_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
            self.allocated_before = torch.cuda.memory_allocated(self.device)
        return self

    def __exit__(self, *args):
        if self.has_cuda:
            torch.cuda.synchronize(self.device)
            self.peak_bytes = (
                torch.cuda.max_memory_allocated(self.device) - self.allocated_before
            )
            self.peak_mb = self.peak_bytes / (1024 ** 2)
        else:
            self.peak_mb = 0.0  # Cannot track CPU peak allocation precisely


@contextmanager
def track_memory(device: torch.device):
    """Functional version of MemoryTracker."""
    tracker = MemoryTracker(device)
    with tracker:
        yield tracker


# ============================================================================
# 1. Standard Attention — O(N²) memory baseline
# ============================================================================

class StandardAttention(nn.Module):
    """Naive scaled dot-product attention that materializes the full score matrix.

    Memory: O(N² × num_heads) for the attention weights.
    This is what Flash Attention improves upon.
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            Q: (batch, heads, seq_q, d_k)
            K: (batch, heads, seq_k, d_k)
            V: (batch, heads, seq_k, d_v)
            mask: (batch, 1, seq_q, seq_k) or broadcastable — True = masked out

        Returns:
            output: (batch, heads, seq_q, d_v)
        """
        d_k = Q.size(-1)
        scale = 1.0 / math.sqrt(d_k)

        # Full N×N score matrix — this is the O(N²) memory bottleneck
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # (B, H, N_q, N_k)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)  # (B, H, N_q, N_k)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, V)  # (B, H, N_q, d_v)
        return output


# ============================================================================
# 2. Flash Attention (Manual Tiled) — O(N) memory, educational version
# ============================================================================

class FlashAttentionManual(nn.Module):
    """Tiled Flash Attention implemented with Python loops over blocks.

    This is the educational version — it demonstrates the exact algorithm from
    Dao et al. 2022 using PyTorch tensor operations on each tile. A production
    implementation would fuse this into a single GPU kernel.

    Algorithm (FlashAttention-2 loop order: outer over Q blocks):
        For each Q block q_i (size B_r × d):
            Initialize: O_i = 0, l_i = 0, m_i = -inf
            For each K,V block k_j, v_j (size B_c × d):
                S_ij = q_i @ k_j^T / sqrt(d)         # local scores
                m_ij = rowmax(S_ij)                    # block max
                P_ij = exp(S_ij - m_ij)                # safe exp
                l_ij = rowsum(P_ij)                    # block sum
                m_new = max(m_i, m_ij)                 # global max update
                l_new = l_i * exp(m_i - m_new) + l_ij * exp(m_ij - m_new)
                O_i = O_i * (l_i * exp(m_i - m_new) / l_new)
                    + P_ij * exp(m_ij - m_new) / l_new @ v_j
                m_i, l_i = m_new, l_new
            Output[q_i rows] = O_i

    Memory: O(B_r × B_c) per tile instead of O(N × N) total.
    """

    def __init__(self, block_size: int = 64, dropout: float = 0.0):
        super().__init__()
        self.block_size = block_size
        self.dropout_p = dropout

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            Q: (batch, heads, seq_q, d_k)
            K: (batch, heads, seq_k, d_k)
            V: (batch, heads, seq_k, d_v)
            mask: optional causal or padding mask

        Returns:
            output: (batch, heads, seq_q, d_v)
        """
        B, H, N_q, d_k = Q.shape
        _, _, N_k, d_v = V.shape
        scale = 1.0 / math.sqrt(d_k)
        B_r = min(self.block_size, N_q)
        B_c = min(self.block_size, N_k)

        O = torch.zeros(B, H, N_q, d_v, device=Q.device, dtype=Q.dtype)
        l = torch.zeros(B, H, N_q, 1, device=Q.device, dtype=Q.dtype)
        m = torch.full((B, H, N_q, 1), float("-inf"), device=Q.device, dtype=Q.dtype)

        num_q_blocks = math.ceil(N_q / B_r)
        num_k_blocks = math.ceil(N_k / B_c)

        for i in range(num_q_blocks):
            q_start = i * B_r
            q_end = min(q_start + B_r, N_q)
            q_i = Q[:, :, q_start:q_end, :]        # (B, H, B_r, d_k)
            o_i = O[:, :, q_start:q_end, :]         # (B, H, B_r, d_v)
            l_i = l[:, :, q_start:q_end, :]         # (B, H, B_r, 1)
            m_i = m[:, :, q_start:q_end, :]         # (B, H, B_r, 1)

            for j in range(num_k_blocks):
                k_start = j * B_c
                k_end = min(k_start + B_c, N_k)
                k_j = K[:, :, k_start:k_end, :]    # (B, H, B_c, d_k)
                v_j = V[:, :, k_start:k_end, :]    # (B, H, B_c, d_v)

                # Local tile scores
                s_ij = torch.matmul(q_i, k_j.transpose(-2, -1)) * scale  # (B,H,B_r,B_c)

                if mask is not None:
                    tile_mask = mask[:, :, q_start:q_end, k_start:k_end]
                    s_ij = s_ij.masked_fill(tile_mask, float("-inf"))

                # Online softmax update (the core Flash Attention trick)
                m_ij = s_ij.max(dim=-1, keepdim=True).values      # block row-max
                p_ij = torch.exp(s_ij - m_ij)                      # safe exp

                l_ij = p_ij.sum(dim=-1, keepdim=True)              # block row-sum

                # Update running statistics
                m_new = torch.maximum(m_i, m_ij)
                exp_m_old = torch.exp(m_i - m_new)
                exp_m_new = torch.exp(m_ij - m_new)

                l_new = l_i * exp_m_old + l_ij * exp_m_new

                # Rescale previous output and add new contribution
                o_i = o_i * (l_i * exp_m_old / l_new.clamp(min=1e-10))
                o_i = o_i + (p_ij * exp_m_new / l_new.clamp(min=1e-10)) @ v_j

                m_i = m_new
                l_i = l_new

            O[:, :, q_start:q_end, :] = o_i
            l[:, :, q_start:q_end, :] = l_i
            m[:, :, q_start:q_end, :] = m_i

        return O


# ============================================================================
# 3. Flash Attention (Native PyTorch) — uses fused CUDA kernel when available
# ============================================================================

class FlashAttentionNative(nn.Module):
    """Wrapper around PyTorch's F.scaled_dot_product_attention.

    On CUDA with compatible hardware (SM80+), this dispatches to the FlashAttention
    or Memory-Efficient Attention CUDA kernel. On CPU, falls back to the math
    implementation (which still materializes the N×N matrix).
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout_p = dropout

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_causal = False
        attn_mask = None

        if mask is not None:
            # F.scaled_dot_product_attention uses additive mask (0 = attend, -inf = mask)
            attn_mask = torch.zeros_like(mask, dtype=Q.dtype)
            attn_mask = attn_mask.masked_fill(mask, float("-inf"))

        return F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
        )


# ============================================================================
# Multi-Head Flash Attention Module
# ============================================================================

@dataclass
class MultiHeadConfig:
    d_model: int = 256
    num_heads: int = 8
    dropout: float = 0.0
    block_size: int = 64
    backend: str = "manual"  # "standard", "manual", "native"


class MultiHeadFlashAttention(nn.Module):
    """Multi-head attention with selectable backend.

    Demonstrates how Flash Attention plugs into the standard MHA interface.
    The projections (W_q, W_k, W_v, W_o) are identical regardless of backend.
    """

    def __init__(self, config: MultiHeadConfig):
        super().__init__()
        assert config.d_model % config.num_heads == 0
        self.config = config
        self.d_k = config.d_model // config.num_heads

        self.W_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_v = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=False)

        if config.backend == "standard":
            self.attn = StandardAttention(dropout=config.dropout)
        elif config.backend == "manual":
            self.attn = FlashAttentionManual(
                block_size=config.block_size, dropout=config.dropout
            )
        elif config.backend == "native":
            self.attn = FlashAttentionNative(dropout=config.dropout)
        else:
            raise ValueError(f"Unknown backend: {config.backend}")

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) — self-attention input
            mask: optional (batch, 1, seq_len, seq_len) boolean mask

        Returns:
            output: (batch, seq_len, d_model)
        """
        B, N, _ = x.shape
        H = self.config.num_heads

        Q = self.W_q(x).view(B, N, H, self.d_k).transpose(1, 2)  # (B, H, N, d_k)
        K = self.W_k(x).view(B, N, H, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, N, H, self.d_k).transpose(1, 2)

        attn_out = self.attn(Q, K, V, mask=mask)                  # (B, H, N, d_k)

        out = attn_out.transpose(1, 2).contiguous().view(B, N, -1)
        return self.W_o(out)


# ============================================================================
# Correctness Checker
# ============================================================================

def check_correctness(
    seq_len: int = 128,
    d_model: int = 64,
    num_heads: int = 4,
    batch_size: int = 2,
    block_size: int = 32,
    device: Optional[torch.device] = None,
) -> dict:
    """Compare all three attention implementations for numerical agreement.

    Returns dict with max absolute differences between pairs of implementations.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d_k = d_model // num_heads
    torch.manual_seed(42)

    Q = torch.randn(batch_size, num_heads, seq_len, d_k, device=device)
    K = torch.randn(batch_size, num_heads, seq_len, d_k, device=device)
    V = torch.randn(batch_size, num_heads, seq_len, d_k, device=device)

    standard = StandardAttention()(Q, K, V)
    manual = FlashAttentionManual(block_size=block_size)(Q, K, V)
    native = FlashAttentionNative()(Q, K, V)

    results = {
        "standard_vs_manual": (standard - manual).abs().max().item(),
        "standard_vs_native": (standard - native).abs().max().item(),
        "manual_vs_native": (manual - native).abs().max().item(),
        "seq_len": seq_len,
        "d_model": d_model,
        "block_size": block_size,
        "device": str(device),
    }
    return results


# ============================================================================
# Benchmark Utility
# ============================================================================

def benchmark_attention(
    seq_lengths: list = None,
    d_model: int = 64,
    num_heads: int = 4,
    batch_size: int = 2,
    block_size: int = 32,
    num_warmup: int = 3,
    num_runs: int = 10,
    device: Optional[torch.device] = None,
) -> list:
    """Benchmark all three backends across sequence lengths.

    Returns list of dicts with timing and memory data.
    """
    if seq_lengths is None:
        seq_lengths = [64, 128, 256, 512]
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d_k = d_model // num_heads
    results = []

    backends = {
        "standard": StandardAttention(),
        "manual": FlashAttentionManual(block_size=block_size),
        "native": FlashAttentionNative(),
    }

    for seq_len in seq_lengths:
        torch.manual_seed(0)
        Q = torch.randn(batch_size, num_heads, seq_len, d_k, device=device)
        K = torch.randn(batch_size, num_heads, seq_len, d_k, device=device)
        V = torch.randn(batch_size, num_heads, seq_len, d_k, device=device)

        for name, module in backends.items():
            # Warmup
            for _ in range(num_warmup):
                _ = module(Q, K, V)
            if device.type == "cuda":
                torch.cuda.synchronize()

            # Timed runs
            start = time.perf_counter()
            for _ in range(num_runs):
                _ = module(Q, K, V)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) / num_runs

            # Memory (approximate for CPU)
            with track_memory(device) as tracker:
                _ = module(Q, K, V)

            results.append({
                "seq_len": seq_len,
                "backend": name,
                "time_ms": elapsed * 1000,
                "peak_memory_mb": tracker.peak_mb,
            })

    return results


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    print("=" * 60)
    print("CORRECTNESS CHECK")
    print("=" * 60)
    for seq_len in [64, 128, 256]:
        res = check_correctness(seq_len=seq_len, device=device)
        print(f"  seq_len={seq_len}: "
              f"standard↔manual={res['standard_vs_manual']:.2e}, "
              f"standard↔native={res['standard_vs_native']:.2e}, "
              f"manual↔native={res['manual_vs_native']:.2e}")

    print(f"\n{'=' * 60}")
    print("BENCHMARK")
    print("=" * 60)
    results = benchmark_attention(device=device)
    header = f"{'SeqLen':>8} {'Backend':>12} {'Time(ms)':>10} {'Memory(MB)':>12}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['seq_len']:>8} {r['backend']:>12} {r['time_ms']:>10.3f} "
              f"{r['peak_memory_mb']:>12.2f}")
