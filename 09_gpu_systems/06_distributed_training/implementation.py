"""
Distributed Training Algorithms from Scratch
=============================================

Implements the core algorithms behind multi-GPU training entirely in NumPy:
ring all-reduce, data parallelism, pipeline parallelism, tensor parallelism,
and ZeRO optimizer memory sharding. Each concept is simulated so you can
see exactly how data moves between devices without needing actual GPUs.

Key insight: distributed training is fundamentally about *communication patterns*.
The compute on each device is identical to single-GPU training — the hard part
is efficiently synchronizing gradients, activations, or parameters.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


# ============================================================================
# PART 1: AllReduce Algorithms
# ============================================================================
# AllReduce: every GPU ends up with the sum (or average) of all GPUs' data.
# This is THE core primitive of data-parallel training.

def naive_allreduce(gpu_data: List[np.ndarray]) -> List[np.ndarray]:
    """
    Naive all-reduce: every GPU sends its data to every other GPU.

    Communication cost:
      - Each GPU sends its data to (N-1) peers → N*(N-1) messages
      - Total bytes transferred: N * (N-1) * data_size
      - This is O(N²) in the number of GPUs — doesn't scale.
    """
    n_gpus = len(gpu_data)
    data_size = gpu_data[0].nbytes
    total_bytes = n_gpus * (n_gpus - 1) * data_size

    summed = sum(gpu_data)
    result = [summed.copy() for _ in range(n_gpus)]

    return result, {
        "algorithm": "naive",
        "messages": n_gpus * (n_gpus - 1),
        "total_bytes": total_bytes,
        "steps": 1,
    }


def ring_allreduce(gpu_data: List[np.ndarray]) -> List[np.ndarray]:
    """
    Ring all-reduce: GPUs arranged in a ring, each sends/receives from neighbors.

    Two phases, each taking (N-1) steps:
      Phase 1 — Reduce-Scatter: each GPU accumulates a chunk of the final sum.
        At each step, GPU i sends chunk (i - step) to GPU (i+1) and receives
        chunk (i - step - 1) from GPU (i-1), adding to its local copy.
      Phase 2 — All-Gather: each GPU broadcasts its fully-reduced chunk around
        the ring so every GPU ends up with the complete result.

    Communication cost:
      - 2*(N-1) steps total
      - Each step transfers data_size/N bytes per GPU
      - Total per-GPU bytes: 2 * (N-1)/N * data_size ≈ 2 * data_size for large N
      - This is O(data_size), independent of N — it scales!
    """
    n_gpus = len(gpu_data)
    chunk_size = len(gpu_data[0]) // n_gpus
    data_size = gpu_data[0].nbytes
    bytes_per_step = data_size // n_gpus

    buffers = [d.copy() for d in gpu_data]

    # Phase 1: Reduce-Scatter
    # After this phase, GPU i owns the fully-reduced chunk i.
    for step in range(n_gpus - 1):
        new_buffers = [b.copy() for b in buffers]
        for gpu_id in range(n_gpus):
            send_chunk_idx = (gpu_id - step) % n_gpus
            recv_chunk_idx = (gpu_id - step - 1) % n_gpus
            dest = (gpu_id + 1) % n_gpus

            start = send_chunk_idx * chunk_size
            end = start + chunk_size
            sent = buffers[gpu_id][start:end]

            r_start = recv_chunk_idx * chunk_size
            r_end = r_start + chunk_size
            new_buffers[dest][r_start:r_end] += sent
        buffers = new_buffers

    # Phase 2: All-Gather
    # Broadcast each GPU's reduced chunk to all others.
    for step in range(n_gpus - 1):
        new_buffers = [b.copy() for b in buffers]
        for gpu_id in range(n_gpus):
            send_chunk_idx = (gpu_id - step + 1) % n_gpus
            dest = (gpu_id + 1) % n_gpus

            start = send_chunk_idx * chunk_size
            end = start + chunk_size
            new_buffers[dest][start:end] = buffers[gpu_id][start:end]
        buffers = new_buffers

    total_steps = 2 * (n_gpus - 1)
    total_bytes_per_gpu = total_steps * bytes_per_step

    return buffers, {
        "algorithm": "ring",
        "steps": total_steps,
        "bytes_per_step_per_gpu": bytes_per_step,
        "total_bytes_per_gpu": total_bytes_per_gpu,
        "total_bytes_all": total_bytes_per_gpu * n_gpus,
    }


# ============================================================================
# PART 2: Data Parallelism
# ============================================================================
# Each GPU holds a full copy of the model, processes a different mini-batch,
# computes gradients locally, then all-reduce averages them.
# Mathematically equivalent to training on the combined large batch.

class SimpleMLP:
    """Tiny MLP for demonstrating data parallelism."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 seed: int = 42):
        rng = np.random.RandomState(seed)
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        self.W1 = rng.randn(input_dim, hidden_dim).astype(np.float32) * scale1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.randn(hidden_dim, output_dim).astype(np.float32) * scale2
        self.b2 = np.zeros(output_dim, dtype=np.float32)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, dict]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)  # ReLU
        z2 = a1 @ self.W2 + self.b2
        # softmax
        exp_z = np.exp(z2 - z2.max(axis=1, keepdims=True))
        probs = exp_z / exp_z.sum(axis=1, keepdims=True)
        cache = {"X": X, "z1": z1, "a1": a1, "probs": probs}
        return probs, cache

    def backward(self, y_true: np.ndarray, cache: dict) -> dict:
        batch_size = y_true.shape[0]
        dz2 = cache["probs"].copy()
        dz2[np.arange(batch_size), y_true] -= 1
        dz2 /= batch_size

        dW2 = cache["a1"].T @ dz2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (cache["z1"] > 0).astype(np.float32)

        dW1 = cache["X"].T @ dz1
        db1 = dz1.sum(axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def get_params(self) -> Dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def set_params(self, params: Dict[str, np.ndarray]):
        for k, v in params.items():
            setattr(self, k, v.copy())

    def copy(self) -> "SimpleMLP":
        clone = SimpleMLP.__new__(SimpleMLP)
        for k, v in self.get_params().items():
            setattr(clone, k, v.copy())
        return clone


def simulate_data_parallel(
    model: SimpleMLP,
    X: np.ndarray,
    y: np.ndarray,
    n_gpus: int,
    lr: float = 0.01,
) -> Tuple[SimpleMLP, dict]:
    """
    Simulate data-parallel training across n_gpus.

    Each GPU:
      1. Receives a shard of the mini-batch (X_i, y_i).
      2. Runs forward + backward on its local shard → local gradients.
      3. All-reduce averages gradients across GPUs.
      4. Each GPU applies the identical averaged gradient → models stay in sync.

    This is mathematically equivalent to computing gradients on the full batch,
    because averaging per-shard gradients equals the full-batch gradient:
        (1/N) * Σ ∇L_i = ∇L_full  when each shard has N/n_gpus samples.
    """
    batch_size = X.shape[0]
    shard_size = batch_size // n_gpus

    # Create model replicas (one per GPU)
    replicas = [model.copy() for _ in range(n_gpus)]

    # Each GPU computes gradients on its shard
    all_grads = []
    for gpu_id in range(n_gpus):
        start = gpu_id * shard_size
        end = start + shard_size
        X_shard = X[start:end]
        y_shard = y[start:end]

        _, cache = replicas[gpu_id].forward(X_shard)
        grads = replicas[gpu_id].backward(y_shard, cache)
        all_grads.append(grads)

    # All-reduce: average gradients across GPUs
    avg_grads = {}
    for key in all_grads[0]:
        stacked = np.stack([g[key] for g in all_grads])
        avg_grads[key] = stacked.mean(axis=0)

    # Every GPU applies the same averaged gradient
    for replica in replicas:
        for key, grad in avg_grads.items():
            param = getattr(replica, key)
            setattr(replica, key, param - lr * grad)

    # Verify all replicas are identical
    max_diff = 0.0
    for i in range(1, n_gpus):
        for key in replicas[0].get_params():
            diff = np.abs(getattr(replicas[0], key) - getattr(replicas[i], key)).max()
            max_diff = max(max_diff, diff)

    # Compare with single-GPU full-batch gradient
    single_model = model.copy()
    _, cache_full = single_model.forward(X[:shard_size * n_gpus])
    full_grads = single_model.backward(y[:shard_size * n_gpus], cache_full)
    grad_diff = max(
        np.abs(avg_grads[k] - full_grads[k]).max() for k in avg_grads
    )

    return replicas[0], {
        "n_gpus": n_gpus,
        "shard_size": shard_size,
        "replica_max_diff": float(max_diff),
        "grad_vs_fullbatch_diff": float(grad_diff),
    }


# ============================================================================
# PART 3: Pipeline Parallelism
# ============================================================================
# Split the model into stages, each on a different GPU.
# Microbatching (GPipe) reduces the pipeline bubble.

class PipelineStage:
    """One stage of a pipeline-parallel model (a single linear + ReLU layer)."""

    def __init__(self, in_dim: int, out_dim: int, seed: int = 0):
        rng = np.random.RandomState(seed)
        self.W = rng.randn(in_dim, out_dim).astype(np.float32) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros(out_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z = x @ self.W + self.b
        a = np.maximum(0, z)
        return a, x  # output, cached input

    def backward(self, grad_out: np.ndarray, cached_input: np.ndarray):
        grad_relu = grad_out * (cached_input @ self.W + self.b > 0).astype(np.float32)
        dW = cached_input.T @ grad_relu
        db = grad_relu.sum(axis=0)
        grad_in = grad_relu @ self.W.T
        return grad_in, dW, db


def simulate_pipeline_parallel(
    stages: List[PipelineStage],
    X: np.ndarray,
    n_microbatches: int,
) -> dict:
    """
    GPipe-style pipeline parallelism with microbatching.

    The key idea: instead of sending the full mini-batch through each stage
    sequentially (which leaves all but one GPU idle), we split the mini-batch
    into microbatches and pipeline them. This reduces the bubble from
    (S-1)/S of idle time to (S-1)/(M+S-1).

    Timeline for 4 stages, 4 microbatches (F=forward, B=backward):
      Stage 0: F0 F1 F2 F3 __ __ __ B3 B2 B1 B0
      Stage 1: __ F0 F1 F2 F3 __ B3 B2 B1 B0 __
      Stage 2: __ __ F0 F1 F2 F3 B3 B2 B1 B0 __
      Stage 3: __ __ __ F0 F1 F2 B3 B2 B1 B0 __
    """
    n_stages = len(stages)
    mb_size = X.shape[0] // n_microbatches
    total_time_slots = 2 * n_microbatches + 2 * (n_stages - 1)
    bubble_slots = 2 * (n_stages - 1)
    compute_slots = 2 * n_microbatches * n_stages
    bubble_fraction = (n_stages - 1) / (n_microbatches + n_stages - 1)

    # Forward pass: pipe microbatches through stages
    activations = {}  # (stage, mb_idx) -> (output, cached_input)
    for mb_idx in range(n_microbatches):
        x = X[mb_idx * mb_size:(mb_idx + 1) * mb_size]
        for s_idx, stage in enumerate(stages):
            out, cached = stage.forward(x)
            activations[(s_idx, mb_idx)] = (out, cached)
            x = out

    # Backward pass: reverse order
    grad_norms = []
    for mb_idx in reversed(range(n_microbatches)):
        grad = np.ones_like(activations[(n_stages - 1, mb_idx)][0]) / mb_size
        for s_idx in reversed(range(n_stages)):
            _, cached = activations[(s_idx, mb_idx)]
            grad, dW, db = stages[s_idx].backward(grad, cached)
            grad_norms.append(float(np.linalg.norm(dW)))

    return {
        "n_stages": n_stages,
        "n_microbatches": n_microbatches,
        "bubble_fraction": bubble_fraction,
        "total_time_slots": total_time_slots,
        "bubble_slots": bubble_slots,
        "avg_grad_norm": float(np.mean(grad_norms)),
    }


# ============================================================================
# PART 4: Tensor Parallelism
# ============================================================================
# Split individual layers across GPUs (Megatron-LM style).
# Two patterns: column-parallel and row-parallel.

def column_parallel_linear(
    X: np.ndarray, W: np.ndarray, b: np.ndarray, n_gpus: int
) -> np.ndarray:
    """
    Column-parallel linear: split weight columns across GPUs.

    Each GPU i holds W[:, cols_i] and computes Y_i = X @ W_i + b_i.
    Outputs are concatenated (all-gather) to form the full output.

    Use case: first linear in an FFN block (before activation).
    After this, each GPU has a partition of the hidden dimension.

    Communication: one all-gather of size (batch, out_dim/N) from each GPU.
    """
    out_dim = W.shape[1]
    chunk_size = out_dim // n_gpus

    partial_outputs = []
    for gpu_id in range(n_gpus):
        start = gpu_id * chunk_size
        end = start + chunk_size
        W_chunk = W[:, start:end]
        b_chunk = b[start:end]
        Y_i = X @ W_chunk + b_chunk
        partial_outputs.append(Y_i)

    # All-gather: concatenate partial outputs
    full_output = np.concatenate(partial_outputs, axis=1)
    return full_output


def row_parallel_linear(
    X_partitions: List[np.ndarray], W: np.ndarray, b: np.ndarray, n_gpus: int
) -> np.ndarray:
    """
    Row-parallel linear: split weight rows across GPUs.

    Each GPU i holds W[rows_i, :] and has the corresponding partition of the
    input X_i. Computes Y_i = X_i @ W_i. Then all-reduce sums the partial
    results: Y = Σ Y_i + b.

    Use case: second linear in an FFN block (after activation).
    The input is already partitioned from the column-parallel layer.

    Communication: one all-reduce of size (batch, out_dim).
    """
    in_dim = W.shape[0]
    chunk_size = in_dim // n_gpus

    partial_outputs = []
    for gpu_id in range(n_gpus):
        start = gpu_id * chunk_size
        end = start + chunk_size
        W_chunk = W[start:end, :]
        Y_i = X_partitions[gpu_id] @ W_chunk
        partial_outputs.append(Y_i)

    # All-reduce: sum partial outputs
    full_output = sum(partial_outputs) + b
    return full_output


def demonstrate_tensor_parallelism(
    batch_size: int = 4, in_dim: int = 8, hidden_dim: int = 16,
    out_dim: int = 8, n_gpus: int = 4
) -> dict:
    """
    Full Megatron-style tensor-parallel FFN:
      Y = dropout(GeLU(X @ W1 + b1)) @ W2 + b2

    With tensor parallelism:
      1. Column-parallel W1: each GPU computes part of hidden activations
      2. Apply activation (no communication needed — it's elementwise)
      3. Row-parallel W2: each GPU has its partition, all-reduce to get output

    Total communication: 1 all-reduce per FFN block (at the row-parallel output).
    """
    rng = np.random.RandomState(42)
    X = rng.randn(batch_size, in_dim).astype(np.float32)
    W1 = rng.randn(in_dim, hidden_dim).astype(np.float32) * np.sqrt(2.0 / in_dim)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = rng.randn(hidden_dim, out_dim).astype(np.float32) * np.sqrt(2.0 / hidden_dim)
    b2 = np.zeros(out_dim, dtype=np.float32)

    # Reference: single-GPU computation
    hidden = np.maximum(0, X @ W1 + b1)
    ref_output = hidden @ W2 + b2

    # Tensor-parallel computation
    tp_hidden = column_parallel_linear(X, W1, b1, n_gpus)
    tp_hidden = np.maximum(0, tp_hidden)  # activation (no comm needed)

    # Split hidden for row-parallel
    chunk = hidden_dim // n_gpus
    hidden_parts = [tp_hidden[:, i * chunk:(i + 1) * chunk] for i in range(n_gpus)]
    tp_output = row_parallel_linear(hidden_parts, W2, b2, n_gpus)

    max_error = float(np.abs(ref_output - tp_output).max())

    # Communication analysis
    allgather_bytes = batch_size * hidden_dim * 4  # float32
    allreduce_bytes = batch_size * out_dim * 4
    comm_per_ffn = allgather_bytes + allreduce_bytes

    return {
        "max_error_vs_reference": max_error,
        "comm_bytes_per_ffn": comm_per_ffn,
        "allgather_bytes": allgather_bytes,
        "allreduce_bytes": allreduce_bytes,
        "n_gpus": n_gpus,
    }


# ============================================================================
# PART 5: ZeRO Optimizer Stages
# ============================================================================
# ZeRO (Zero Redundancy Optimizer) shards optimizer state, gradients,
# and/or parameters across GPUs to reduce per-GPU memory.
#
# Without ZeRO, every GPU stores:
#   - Parameters: P * 4 bytes (float32)
#   - Gradients: P * 4 bytes
#   - Optimizer state (Adam): P * 8 bytes (momentum + variance, both float32)
#   Total: P * 16 bytes per GPU
#
# ZeRO Stage 1: shard optimizer states → each GPU stores P*8/N optimizer bytes
# ZeRO Stage 2: + shard gradients → each GPU stores P*4/N gradient bytes
# ZeRO Stage 3: + shard parameters → each GPU stores P*4/N parameter bytes

def zero_memory_analysis(
    num_params_billions: float,
    n_gpus: int,
    dtype_bytes: int = 4,
) -> Dict[str, dict]:
    """
    Calculate per-GPU memory for each ZeRO stage.

    Assumes Adam optimizer (2 states per param: momentum + variance in fp32).
    Mixed-precision training: parameters in fp16 (2 bytes) + fp32 master copy.

    Model memory breakdown without ZeRO (per GPU):
      - fp16 parameters:    P * 2 bytes
      - fp32 master copy:   P * 4 bytes
      - fp32 gradients:     P * 4 bytes  (accumulated in fp32 for precision)
      - Adam momentum:      P * 4 bytes
      - Adam variance:      P * 4 bytes
      Total:                P * 18 bytes per GPU
    """
    P = num_params_billions * 1e9
    bytes_to_gb = 1 / (1024 ** 3)

    param_fp16 = P * 2
    master_fp32 = P * 4
    grad_fp32 = P * 4
    adam_m = P * 4
    adam_v = P * 4

    # No sharding (DDP baseline)
    baseline = {
        "params_fp16_GB": param_fp16 * bytes_to_gb,
        "master_fp32_GB": master_fp32 * bytes_to_gb,
        "gradients_GB": grad_fp32 * bytes_to_gb,
        "optimizer_GB": (adam_m + adam_v) * bytes_to_gb,
        "total_per_gpu_GB": (param_fp16 + master_fp32 + grad_fp32 + adam_m + adam_v) * bytes_to_gb,
    }

    # ZeRO Stage 1: shard optimizer states (momentum + variance + master weights)
    stage1_opt = (adam_m + adam_v + master_fp32) / n_gpus
    stage1 = {
        "params_fp16_GB": param_fp16 * bytes_to_gb,
        "gradients_GB": grad_fp32 * bytes_to_gb,
        "optimizer_GB": stage1_opt * bytes_to_gb,
        "total_per_gpu_GB": (param_fp16 + grad_fp32 + stage1_opt) * bytes_to_gb,
    }

    # ZeRO Stage 2: + shard gradients
    stage2_grad = grad_fp32 / n_gpus
    stage2 = {
        "params_fp16_GB": param_fp16 * bytes_to_gb,
        "gradients_GB": stage2_grad * bytes_to_gb,
        "optimizer_GB": stage1_opt * bytes_to_gb,
        "total_per_gpu_GB": (param_fp16 + stage2_grad + stage1_opt) * bytes_to_gb,
    }

    # ZeRO Stage 3: + shard parameters
    stage3_param = param_fp16 / n_gpus
    stage3 = {
        "params_fp16_GB": stage3_param * bytes_to_gb,
        "gradients_GB": stage2_grad * bytes_to_gb,
        "optimizer_GB": stage1_opt * bytes_to_gb,
        "total_per_gpu_GB": (stage3_param + stage2_grad + stage1_opt) * bytes_to_gb,
    }

    # Communication cost per training step
    # Stage 1: same as DDP (all-reduce gradients)
    # Stage 2: reduce-scatter gradients + all-gather for optimizer step
    # Stage 3: + all-gather parameters for forward/backward
    comm_ddp = 2 * grad_fp32  # all-reduce = reduce-scatter + all-gather
    comm_stage3 = comm_ddp + 2 * param_fp16  # extra all-gather for fwd + bwd

    return {
        "baseline_ddp": baseline,
        "zero_stage1": stage1,
        "zero_stage2": stage2,
        "zero_stage3": stage3,
        "comm_ddp_GB": comm_ddp * bytes_to_gb,
        "comm_stage3_GB": comm_stage3 * bytes_to_gb,
    }


# ============================================================================
# Demo
# ============================================================================

def demo():
    print("=" * 70)
    print("DISTRIBUTED TRAINING ALGORITHMS FROM SCRATCH")
    print("=" * 70)

    # --- PART 1: AllReduce ---
    print("\n" + "=" * 70)
    print("PART 1: AllReduce Algorithms")
    print("=" * 70)

    n_gpus = 4
    data_size = 1024
    gpu_data = [np.random.randn(data_size).astype(np.float32) for _ in range(n_gpus)]
    expected_sum = sum(gpu_data)

    naive_result, naive_stats = naive_allreduce(gpu_data)
    ring_result, ring_stats = ring_allreduce(gpu_data)

    print(f"\nSimulating {n_gpus} GPUs, each with {data_size} float32 values")
    print(f"  Data per GPU: {data_size * 4} bytes")

    print(f"\nNaive AllReduce:")
    print(f"  Messages: {naive_stats['messages']}")
    print(f"  Total bytes transferred: {naive_stats['total_bytes']:,}")
    naive_err = max(np.abs(r - expected_sum).max() for r in naive_result)
    print(f"  Correctness (max error): {naive_err:.2e}")

    print(f"\nRing AllReduce:")
    print(f"  Steps: {ring_stats['steps']}")
    print(f"  Bytes per step per GPU: {ring_stats['bytes_per_step_per_gpu']:,}")
    print(f"  Total bytes per GPU: {ring_stats['total_bytes_per_gpu']:,}")
    print(f"  Total bytes all GPUs: {ring_stats['total_bytes_all']:,}")
    ring_err = max(np.abs(r - expected_sum).max() for r in ring_result)
    print(f"  Correctness (max error): {ring_err:.2e}")

    print(f"\n  Scaling comparison (total bytes for N GPUs, 1MB data):")
    print(f"  {'GPUs':>6} {'Naive':>14} {'Ring':>14} {'Ring Savings':>14}")
    for n in [2, 4, 8, 16, 32, 64]:
        naive_bytes = n * (n - 1) * 1_000_000
        ring_bytes = 2 * (n - 1) * 1_000_000  # per-GPU, roughly same for all
        print(f"  {n:>6} {naive_bytes:>14,} {ring_bytes:>14,} {naive_bytes / ring_bytes:>13.1f}x")

    # --- PART 2: Data Parallelism ---
    print("\n" + "=" * 70)
    print("PART 2: Data Parallelism")
    print("=" * 70)

    rng = np.random.RandomState(42)
    X = rng.randn(128, 16).astype(np.float32)
    y = rng.randint(0, 4, size=128)

    model = SimpleMLP(16, 32, 4, seed=42)
    updated, dp_stats = simulate_data_parallel(model, X, y, n_gpus=4)

    print(f"\n  Model: MLP(16 → 32 → 4)")
    print(f"  Batch size: 128, split across {dp_stats['n_gpus']} GPUs "
          f"({dp_stats['shard_size']} per GPU)")
    print(f"  Max difference between replicas: {dp_stats['replica_max_diff']:.2e}")
    print(f"  Gradient diff vs full-batch: {dp_stats['grad_vs_fullbatch_diff']:.2e}")
    print(f"  → Data parallelism is mathematically equivalent to full-batch SGD ✓")

    # --- PART 3: Pipeline Parallelism ---
    print("\n" + "=" * 70)
    print("PART 3: Pipeline Parallelism (GPipe)")
    print("=" * 70)

    stages = [
        PipelineStage(16, 32, seed=0),
        PipelineStage(32, 32, seed=1),
        PipelineStage(32, 32, seed=2),
        PipelineStage(32, 8, seed=3),
    ]
    X_pipe = rng.randn(32, 16).astype(np.float32)

    print(f"\n  Model: 4-stage pipeline (16→32→32→32→8)")
    print(f"  Batch size: 32")
    print(f"\n  {'Microbatches':>14} {'Bubble Fraction':>18} {'Efficiency':>12}")
    print(f"  {'-' * 44}")
    for n_mb in [1, 2, 4, 8, 16, 32]:
        result = simulate_pipeline_parallel(stages, X_pipe, n_microbatches=n_mb)
        eff = 1 - result["bubble_fraction"]
        print(f"  {n_mb:>14} {result['bubble_fraction']:>17.1%} {eff:>11.1%}")

    print(f"\n  → More microbatches = less bubble = better GPU utilization")
    print(f"  → Tradeoff: more microbatches = more memory for cached activations")

    # --- PART 4: Tensor Parallelism ---
    print("\n" + "=" * 70)
    print("PART 4: Tensor Parallelism (Megatron-LM style)")
    print("=" * 70)

    tp_result = demonstrate_tensor_parallelism(
        batch_size=4, in_dim=8, hidden_dim=16, out_dim=8, n_gpus=4
    )
    print(f"\n  FFN block: (4, 8) → (4, 16) → (4, 8), split across 4 GPUs")
    print(f"  Max error vs single-GPU: {tp_result['max_error_vs_reference']:.2e}")
    print(f"  Communication per FFN block: {tp_result['comm_bytes_per_ffn']} bytes")
    print(f"    - All-gather (column parallel): {tp_result['allgather_bytes']} bytes")
    print(f"    - All-reduce (row parallel): {tp_result['allreduce_bytes']} bytes")
    print(f"  → Only 2 communication ops per FFN, independent of GPU count")

    # --- PART 5: ZeRO Optimizer Stages ---
    print("\n" + "=" * 70)
    print("PART 5: ZeRO Optimizer Memory Analysis")
    print("=" * 70)

    for model_size in [1.0, 7.0, 13.0, 70.0]:
        for n in [1, 8, 64]:
            if n == 1 and model_size > 7:
                continue
            analysis = zero_memory_analysis(model_size, n)
            if model_size == 1.0 and n == 8:
                print(f"\n  Detailed breakdown for {model_size}B params on {n} GPUs:")
                for stage_name in ["baseline_ddp", "zero_stage1", "zero_stage2", "zero_stage3"]:
                    stage = analysis[stage_name]
                    print(f"    {stage_name:>15}: {stage['total_per_gpu_GB']:.1f} GB/GPU")

    print(f"\n  Memory per GPU (GB) — various model sizes and GPU counts:")
    print(f"  {'Model':>8} {'GPUs':>6} {'DDP':>8} {'ZeRO-1':>8} "
          f"{'ZeRO-2':>8} {'ZeRO-3':>8}")
    print(f"  {'-' * 54}")
    for model_size in [1.0, 7.0, 13.0, 70.0]:
        for n in [8, 64]:
            a = zero_memory_analysis(model_size, n)
            print(f"  {model_size:>7.0f}B {n:>6} "
                  f"{a['baseline_ddp']['total_per_gpu_GB']:>7.1f} "
                  f"{a['zero_stage1']['total_per_gpu_GB']:>7.1f} "
                  f"{a['zero_stage2']['total_per_gpu_GB']:>7.1f} "
                  f"{a['zero_stage3']['total_per_gpu_GB']:>7.1f}")

    print(f"\n  Key insight: ZeRO-3 with 64 GPUs can train a 70B model with")
    a70 = zero_memory_analysis(70.0, 64)
    print(f"  only {a70['zero_stage3']['total_per_gpu_GB']:.1f} GB/GPU "
          f"(vs {a70['baseline_ddp']['total_per_gpu_GB']:.1f} GB with plain DDP)")
    print(f"  Communication overhead: {a70['comm_stage3_GB']:.1f} GB per step (ZeRO-3)")
    print(f"  vs {a70['comm_ddp_GB']:.1f} GB per step (DDP)")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
  Data Parallelism:   Replicate model, shard data. AllReduce gradients.
                      Scales batch size, not model size.
  Pipeline Parallel:  Shard model by layers across GPUs. Microbatch to
                      reduce bubble overhead. Scales depth.
  Tensor Parallel:    Shard individual layers across GPUs. Scales width.
                      Needs fast interconnect (NVLink).
  ZeRO:              Shard optimizer/gradient/parameter memory. Combines
                      with data parallelism. Scales memory efficiency.

  Modern systems (e.g. Megatron-DeepSpeed) combine ALL of these:
    - Tensor parallel within a node (8 GPUs with NVLink)
    - Pipeline parallel across nodes
    - Data parallel across pipeline replicas
    - ZeRO-1 for optimizer state sharding
    """)


if __name__ == "__main__":
    demo()
