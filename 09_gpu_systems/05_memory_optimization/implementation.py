"""
Memory Optimization for Deep Learning — From Scratch in NumPy
=============================================================

Activation memory dominates GPU usage during training. This module builds
the core ideas behind gradient checkpointing, selective recomputation,
and ZeRO-style parameter sharding entirely in NumPy so you can see the
numbers before touching a GPU.

Key insight: for a transformer with L layers, storing every activation
costs O(L) memory.  Gradient checkpointing drops that to O(sqrt(L)) by
recomputing intermediate activations during the backward pass, at the
cost of one extra forward pass.

Topics covered:
  1. Activation memory analysis for a transformer block
  2. Gradient checkpointing algorithm
  3. Full forward-backward with and without checkpointing
  4. Selective checkpointing (attention vs FFN)
  5. ZeRO-style memory sharding across GPUs
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import math


# ============================================================================
# PART 1: Activation Memory Analysis
# ============================================================================

@dataclass
class TransformerMemoryProfile:
    """Calculate exact activation memory for one transformer block.

    For a single forward pass through one transformer block the intermediate
    tensors are:

        Multi-Head Attention
        --------------------
        Q, K, V projections          : 3 × (B, N, H, d_k)  — but stored as (B, H, N, d_k)
        Attention scores  QK^T       : (B, H, N, N)         — the O(N^2) bottleneck
        Softmax output               : (B, H, N, N)         — same shape, kept for backward
        Attention-weighted values     : (B, H, N, d_k)
        Output projection            : (B, N, D)

        Feed-Forward Network
        --------------------
        FFN intermediate (after W1)  : (B, N, 4D)           — 4× expansion is standard
        GELU / activation output     : (B, N, 4D)
        FFN output (after W2)        : (B, N, D)

        Residual & LayerNorm
        --------------------
        Two residual connections store input tensors: 2 × (B, N, D)
        Two LayerNorm store mean + var: 2 × 2 × (B, N, 1)

    All values stored in bytes (float32 = 4 bytes, float16 = 2 bytes).
    """
    batch_size: int = 1
    seq_len: int = 1024          # N
    d_model: int = 512           # D
    n_heads: int = 8
    ffn_mult: int = 4
    dtype_bytes: int = 4         # float32

    def d_k(self) -> int:
        return self.d_model // self.n_heads

    def profile(self) -> Dict[str, int]:
        B, N, D, H = self.batch_size, self.seq_len, self.d_model, self.n_heads
        dk = self.d_k()
        bpe = self.dtype_bytes  # bytes per element

        tensors = {}
        # --- Multi-Head Attention ---
        tensors["Q, K, V projections"] = 3 * B * H * N * dk * bpe
        tensors["Attention scores (QK^T)"] = B * H * N * N * bpe
        tensors["Softmax output"] = B * H * N * N * bpe
        tensors["Attn-weighted values"] = B * H * N * dk * bpe
        tensors["Output projection"] = B * N * D * bpe

        # --- FFN ---
        tensors["FFN intermediate (4D)"] = B * N * (self.ffn_mult * D) * bpe
        tensors["GELU activation"] = B * N * (self.ffn_mult * D) * bpe
        tensors["FFN output"] = B * N * D * bpe

        # --- Residual + LayerNorm ---
        tensors["Residual inputs (×2)"] = 2 * B * N * D * bpe
        tensors["LayerNorm stats (×2)"] = 2 * 2 * B * N * 1 * bpe

        return tensors

    def parameter_memory(self) -> int:
        """Total parameter memory for one transformer block (weights only)."""
        D = self.d_model
        ffn_dim = self.ffn_mult * D
        # QKV projection + output projection
        attn_params = 4 * D * D
        # FFN: W1 (D→4D) + W2 (4D→D) + biases
        ffn_params = D * ffn_dim + ffn_dim * D + ffn_dim + D
        # LayerNorm: 2 × (gamma + beta)
        ln_params = 2 * 2 * D
        total = attn_params + ffn_params + ln_params
        return total * self.dtype_bytes

    def summarize(self) -> None:
        tensors = self.profile()
        act_total = sum(tensors.values())
        param_total = self.parameter_memory()

        print("=" * 65)
        print("  Activation Memory Analysis — One Transformer Block")
        print(f"  B={self.batch_size}  N={self.seq_len}  D={self.d_model}  "
              f"H={self.n_heads}  dtype={'fp32' if self.dtype_bytes == 4 else 'fp16'}")
        print("=" * 65)
        for name, nbytes in tensors.items():
            print(f"  {name:35s}  {nbytes / 1024**2:8.2f} MB")
        print("-" * 65)
        print(f"  {'Total activations':35s}  {act_total / 1024**2:8.2f} MB")
        print(f"  {'Total parameters':35s}  {param_total / 1024**2:8.2f} MB")
        ratio = act_total / max(param_total, 1)
        print(f"  Activation / Parameter ratio: {ratio:.1f}×")
        print("  → Activations dominate memory during training!\n")


# ============================================================================
# PART 2: Gradient Checkpointing Algorithm
# ============================================================================

class CheckpointingAnalyzer:
    """Analyze the time-memory tradeoff of gradient checkpointing.

    Standard training stores all L layer activations → O(L) memory.

    Checkpointing strategy:
      • Divide L layers into segments of size S = ceil(sqrt(L)).
      • During forward: store activations only at segment boundaries
        (the "checkpoints").  Discard all others.
      • During backward: recompute activations from the nearest
        checkpoint for the segment that is currently being differentiated.

    Memory:  O(S) for checkpoint storage + O(S) for recomputed segment
             = O(sqrt(L))
    Compute: One full forward + one extra segment forward per segment
             ≈ 1.33× total forward compute (since each activation is
             computed at most twice).
    """

    @staticmethod
    def analyze(n_layers: int) -> Dict[str, float]:
        S = math.ceil(math.sqrt(n_layers))
        n_segments = math.ceil(n_layers / S)

        standard_memory = n_layers          # store all activations
        ckpt_memory = n_segments + S        # checkpoints + one segment buffer
        memory_ratio = ckpt_memory / standard_memory

        standard_compute = 1.0              # one forward pass
        ckpt_compute = 1.0 + (n_layers / n_layers)  # forward + recompute ≈ 2 forwards total worst case
        # More precisely: each layer is computed once in forward, then at
        # most once again during backward recomputation.  On average the
        # recompute cost is (S-1)/2 per segment × n_segments ≈ L/2.
        avg_recompute_layers = n_segments * (S - 1) / 2
        precise_compute = 1.0 + avg_recompute_layers / n_layers
        compute_ratio = precise_compute

        return {
            "n_layers": n_layers,
            "segment_size": S,
            "n_segments": n_segments,
            "standard_memory": standard_memory,
            "checkpoint_memory": ckpt_memory,
            "memory_reduction": 1.0 - memory_ratio,
            "compute_overhead": compute_ratio - 1.0,
        }

    @staticmethod
    def print_scaling_table():
        print("=" * 70)
        print("  Gradient Checkpointing: Memory vs Compute Tradeoff")
        print("=" * 70)
        print(f"  {'Layers':>7} {'Seg Size':>9} {'Std Mem':>8} {'Ckpt Mem':>9} "
              f"{'Mem Saved':>9} {'Extra FWD':>10}")
        print("-" * 70)
        for L in [4, 12, 24, 48, 96, 192]:
            r = CheckpointingAnalyzer.analyze(L)
            print(f"  {L:7d} {r['segment_size']:9d} {r['standard_memory']:8d} "
                  f"{r['checkpoint_memory']:9d} "
                  f"{r['memory_reduction']:8.1%} "
                  f"{r['compute_overhead']:9.1%}")
        print()


# ============================================================================
# PART 3: Full Forward-Backward with Checkpointing
# ============================================================================

class DenseLayer:
    """A single dense layer: y = relu(Wx + b)."""

    def __init__(self, in_dim: int, out_dim: int):
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim).astype(np.float32) * scale
        self.b = np.zeros(out_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        z = x @ self.W + self.b
        a = np.maximum(z, 0)   # ReLU
        cache = {"x": x, "z": z}
        return a, cache

    def backward(self, da: np.ndarray, cache: dict) -> Tuple[np.ndarray, dict]:
        x, z = cache["x"], cache["z"]
        dz = da * (z > 0).astype(np.float32)
        dW = x.T @ dz
        db = dz.sum(axis=0)
        dx = dz @ self.W.T
        return dx, {"dW": dW, "db": db}


class MLPStandard:
    """Standard MLP — stores all intermediate activations."""

    def __init__(self, dims: List[int]):
        self.layers = [DenseLayer(dims[i], dims[i + 1])
                       for i in range(len(dims) - 1)]

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        caches = []
        for layer in self.layers:
            x, cache = layer.forward(x)
            caches.append(cache)
        return x, caches

    def backward(self, dloss: np.ndarray, caches: List[dict]) -> List[dict]:
        grads = []
        dx = dloss
        for layer, cache in zip(reversed(self.layers), reversed(caches)):
            dx, g = layer.backward(dx, cache)
            grads.insert(0, g)
        return grads

    def memory_activations(self, caches: List[dict]) -> int:
        total = 0
        for c in caches:
            total += c["x"].nbytes + c["z"].nbytes
        return total


class MLPCheckpointed:
    """MLP with gradient checkpointing — O(sqrt(L)) activation memory."""

    def __init__(self, dims: List[int]):
        self.layers = [DenseLayer(dims[i], dims[i + 1])
                       for i in range(len(dims) - 1)]
        self.segment_size = max(1, math.ceil(math.sqrt(len(self.layers))))

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Store only checkpoint activations at segment boundaries."""
        checkpoints = {0: x.copy()}
        h = x
        for i, layer in enumerate(self.layers):
            h, _ = layer.forward(h)
            if (i + 1) % self.segment_size == 0:
                checkpoints[i + 1] = h.copy()
        return h, {"checkpoints": checkpoints, "input": x}

    def _recompute_segment(self, start_layer: int, end_layer: int,
                           x: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """Recompute activations for layers [start_layer, end_layer)."""
        caches = []
        h = x
        for i in range(start_layer, end_layer):
            h, cache = self.layers[i].forward(h)
            caches.append(cache)
        return h, caches

    def backward(self, dloss: np.ndarray, fwd_state: dict) -> List[dict]:
        checkpoints = fwd_state["checkpoints"]
        L = len(self.layers)
        S = self.segment_size
        all_grads: List[Optional[dict]] = [None] * L
        dx = dloss

        # Walk backward through segments
        seg_starts = list(range(0, L, S))
        for seg_start in reversed(seg_starts):
            seg_end = min(seg_start + S, L)

            # Find nearest checkpoint at or before seg_start
            ckpt_input = checkpoints[seg_start]

            # Recompute forward through this segment
            _, caches = self._recompute_segment(seg_start, seg_end, ckpt_input)

            # Backward through this segment
            for j in range(seg_end - 1, seg_start - 1, -1):
                local_idx = j - seg_start
                dx, g = self.layers[j].backward(dx, caches[local_idx])
                all_grads[j] = g

        return all_grads

    def memory_checkpoints(self, fwd_state: dict) -> int:
        total = 0
        for arr in fwd_state["checkpoints"].values():
            total += arr.nbytes
        return total


def compare_checkpointing():
    """Run both MLP variants and compare memory usage."""
    np.random.seed(42)
    n_layers = 24
    dim = 256
    batch = 32

    dims = [dim] * (n_layers + 1)
    x = np.random.randn(batch, dim).astype(np.float32)
    target = np.random.randn(batch, dim).astype(np.float32)

    # --- Standard ---
    std = MLPStandard(dims)
    out_s, caches_s = std.forward(x)
    loss_s = np.mean((out_s - target) ** 2)
    dloss_s = 2 * (out_s - target) / target.size
    grads_s = std.backward(dloss_s, caches_s)
    mem_std = std.memory_activations(caches_s)

    # --- Checkpointed ---
    ckpt = MLPCheckpointed(dims)
    # Share weights so outputs match
    for sl, cl in zip(std.layers, ckpt.layers):
        cl.W = sl.W
        cl.b = sl.b
    out_c, state_c = ckpt.forward(x)
    dloss_c = 2 * (out_c - target) / target.size
    grads_c = ckpt.backward(dloss_c, state_c)
    mem_ckpt = ckpt.memory_checkpoints(state_c)
    # Add one segment buffer (worst case)
    seg_buf = ckpt.segment_size * x.nbytes
    mem_ckpt_total = mem_ckpt + seg_buf

    # Verify correctness
    max_err = max(np.max(np.abs(gs["dW"] - gc["dW"]))
                  for gs, gc in zip(grads_s, grads_c))

    print("=" * 60)
    print("  Standard vs Checkpointed MLP — Memory Comparison")
    print(f"  {n_layers} layers, dim={dim}, batch={batch}")
    print("=" * 60)
    print(f"  Standard activation memory:      {mem_std / 1024:.1f} KB")
    print(f"  Checkpointed memory (ckpts+buf): {mem_ckpt_total / 1024:.1f} KB")
    print(f"  Memory reduction:                {1.0 - mem_ckpt_total / mem_std:.1%}")
    print(f"  Segment size (sqrt({n_layers})):          {ckpt.segment_size}")
    print(f"  Gradient max error:              {max_err:.2e}")
    print(f"  Outputs match: {np.allclose(out_s, out_c)}")
    print()


# ============================================================================
# PART 4: Selective Checkpointing
# ============================================================================

@dataclass
class LayerCost:
    """Memory cost model for a transformer sub-layer."""
    name: str
    activation_bytes: int
    is_expensive: bool = False   # flag for selective checkpointing

def selective_checkpointing_analysis(
    seq_len: int = 1024, d_model: int = 512, n_heads: int = 8,
    n_layers: int = 12, batch: int = 1, dtype_bytes: int = 4
):
    """Show that checkpointing only attention layers is nearly as good
    as checkpointing everything but much cheaper in recompute cost.

    Attention stores O(N^2) attention matrices — the dominant cost.
    FFN stores O(N × 4D) — large but linear in N.
    """
    B, N, D, H = batch, seq_len, d_model, n_heads

    attn_act = B * H * N * N * dtype_bytes * 2  # scores + softmax
    attn_act += 3 * B * N * D * dtype_bytes      # QKV
    ffn_act = B * N * 4 * D * dtype_bytes * 2    # intermediate + activation

    sub_layers = []
    for i in range(n_layers):
        sub_layers.append(LayerCost(f"Attn-{i}", attn_act, is_expensive=True))
        sub_layers.append(LayerCost(f"FFN-{i}", ffn_act, is_expensive=False))

    total_all = sum(sl.activation_bytes for sl in sub_layers)
    total_expensive = sum(sl.activation_bytes for sl in sub_layers if sl.is_expensive)
    total_cheap = total_all - total_expensive

    # Strategy 1: checkpoint everything
    ckpt_all_mem = 0  # recompute everything → store nothing
    ckpt_all_recompute = total_all  # must redo all

    # Strategy 2: checkpoint only attention
    selective_mem = total_cheap  # keep FFN activations
    selective_recompute = total_expensive  # redo only attention

    # Strategy 3: no checkpointing
    no_ckpt_mem = total_all

    print("=" * 65)
    print("  Selective Checkpointing Analysis")
    print(f"  {n_layers} transformer layers, N={seq_len}, D={d_model}")
    print("=" * 65)
    print(f"  Attention activation / layer: {attn_act / 1024**2:8.2f} MB")
    print(f"  FFN activation / layer:       {ffn_act / 1024**2:8.2f} MB")
    print(f"  Attn fraction of total:       {total_expensive / total_all:.1%}")
    print()
    print(f"  {'Strategy':30s} {'Memory':>10} {'Recompute':>12}")
    print("-" * 65)
    print(f"  {'No checkpointing':30s} {no_ckpt_mem / 1024**2:9.1f} MB {'0 MB':>12}")
    print(f"  {'Checkpoint everything':30s} {'~0 MB':>10} "
          f"{ckpt_all_recompute / 1024**2:10.1f} MB")
    print(f"  {'Checkpoint attn only':30s} {selective_mem / 1024**2:9.1f} MB "
          f"{selective_recompute / 1024**2:10.1f} MB")
    selective_savings = 1.0 - selective_mem / no_ckpt_mem
    print(f"\n  Selective saves {selective_savings:.0%} of memory while "
          f"recomputing only attention layers.")
    print()


# ============================================================================
# PART 5: ZeRO-Style Memory Sharding
# ============================================================================

@dataclass
class ZeROAnalysis:
    """Calculate per-GPU memory under ZeRO stages 0–3.

    For a model with P parameters trained with Adam in mixed precision:

    Per-parameter memory breakdown (bytes):
      Parameters (fp16):         2P
      Gradients (fp16):          2P
      Optimizer state (fp32):
        - Master weights:        4P
        - Momentum (m):          4P
        - Variance (v):          4P
                                ----
      Total per GPU (no ZeRO):  16P bytes

    ZeRO stages:
      Stage 0: No sharding (baseline)
      Stage 1: Shard optimizer states → each GPU holds 12P/N_gpu (opt) + 4P (params+grads)
      Stage 2: Shard optimizer + gradients → 14P/N_gpu + 2P (params)
      Stage 3: Shard everything → 16P/N_gpu
    """
    n_params_billions: float = 1.0
    n_gpus_list: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])

    def per_gpu_memory_gb(self, n_gpus: int, stage: int) -> float:
        P = self.n_params_billions * 1e9
        if stage == 0:
            mem = 16 * P
        elif stage == 1:
            # Shard optimizer states (12P) across GPUs; keep params+grads local
            mem = 12 * P / n_gpus + 4 * P
        elif stage == 2:
            # Shard optimizer states (12P) + gradients (2P)
            mem = 14 * P / n_gpus + 2 * P
        elif stage == 3:
            # Shard everything
            mem = 16 * P / n_gpus
        else:
            raise ValueError(f"Unknown ZeRO stage: {stage}")
        return mem / 1024**3  # bytes → GB

    def print_table(self) -> None:
        P_b = self.n_params_billions
        print("=" * 75)
        print(f"  ZeRO Memory Analysis — {P_b:.1f}B Parameter Model (Adam, Mixed Precision)")
        print("=" * 75)
        header = f"  {'GPUs':>5}"
        for stage in range(4):
            header += f"  {'Stage ' + str(stage):>12}"
        print(header)
        print("-" * 75)
        for ng in self.n_gpus_list:
            row = f"  {ng:5d}"
            for stage in range(4):
                mem = self.per_gpu_memory_gb(ng, stage)
                row += f"  {mem:10.1f} GB"
            print(row)
        print()
        print("  Stage 0: No sharding (baseline)")
        print("  Stage 1: Shard optimizer states")
        print("  Stage 2: + Shard gradients")
        print("  Stage 3: + Shard parameters (full ZeRO)")
        print()

        # Practical example: fitting on 80 GB A100s
        a100_mem = 80.0
        print(f"  Can a {P_b:.0f}B model fit on 80 GB A100s?")
        for stage in range(4):
            for ng in self.n_gpus_list:
                mem = self.per_gpu_memory_gb(ng, stage)
                if mem <= a100_mem:
                    print(f"    Stage {stage}: Yes, with {ng} GPUs "
                          f"({mem:.1f} GB/GPU)")
                    break
            else:
                print(f"    Stage {stage}: No, needs >{self.n_gpus_list[-1]} GPUs")
        print()


# ============================================================================
# Demo
# ============================================================================

def demo():
    """Run all memory optimization analyses."""

    # --- Part 1: Activation memory breakdown ---
    print("\n" + "=" * 65)
    print("  PART 1: Activation Memory Analysis")
    print("=" * 65 + "\n")
    for N in [512, 1024, 2048]:
        prof = TransformerMemoryProfile(batch_size=8, seq_len=N, d_model=512)
        prof.summarize()

    # --- Part 2: Checkpointing scaling table ---
    print("\n" + "=" * 65)
    print("  PART 2: Gradient Checkpointing Scaling")
    print("=" * 65 + "\n")
    CheckpointingAnalyzer.print_scaling_table()

    # --- Part 3: Actual forward-backward comparison ---
    print("\n" + "=" * 65)
    print("  PART 3: Standard vs Checkpointed MLP")
    print("=" * 65 + "\n")
    compare_checkpointing()

    # --- Part 4: Selective checkpointing ---
    print("\n" + "=" * 65)
    print("  PART 4: Selective Checkpointing")
    print("=" * 65 + "\n")
    selective_checkpointing_analysis(seq_len=1024, d_model=512, n_layers=12)
    selective_checkpointing_analysis(seq_len=4096, d_model=1024, n_layers=24)

    # --- Part 5: ZeRO sharding ---
    print("\n" + "=" * 65)
    print("  PART 5: ZeRO Memory Sharding")
    print("=" * 65 + "\n")
    ZeROAnalysis(n_params_billions=1.0).print_table()
    ZeROAnalysis(n_params_billions=7.0).print_table()

    print("All memory optimization analyses complete.")


if __name__ == "__main__":
    demo()
