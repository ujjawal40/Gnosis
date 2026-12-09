"""
LoRA (Low-Rank Adaptation) from Scratch
========================================

Implements LoRA, QLoRA, and DoRA — the dominant paradigm for efficient
fine-tuning of large pretrained models.

Key insight: weight updates during fine-tuning are low-rank. Instead of
updating a d×d matrix (d² params), decompose the update as B@A where
B is d×r and A is r×d (2dr params, r << d).

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
"""

import numpy as np

# ============================================================================
# PART 1: Low-Rank Factorization
# ============================================================================

def low_rank_approximation_analysis():
    """
    Any matrix W can be decomposed via SVD: W = U @ diag(S) @ V^T.
    A rank-r approximation keeps only the top r singular values:
        W_r = U[:,:r] @ diag(S[:r]) @ V[:,:r]^T

    This is the best rank-r approximation (Eckart-Young theorem).
    A rank-r update requires 2*d*r parameters instead of d².
    """
    print("=" * 70)
    print("PART 1: Low-Rank Factorization")
    print("=" * 70)

    np.random.seed(42)
    d = 256

    # Simulate a "fine-tuning update" — the difference between pretrained
    # and fine-tuned weights. In practice this tends to be low-rank.
    # Create a deliberately low-rank-ish update (rank ~20 dominates).
    true_rank = 20
    U_true = np.random.randn(d, true_rank)
    V_true = np.random.randn(true_rank, d)
    delta_W = U_true @ V_true + 0.01 * np.random.randn(d, d)  # low-rank + noise

    U, S, Vt = np.linalg.svd(delta_W, full_matrices=False)

    print(f"\nWeight matrix size: {d}x{d} = {d*d:,} parameters")
    print(f"True underlying rank of update: ~{true_rank}")
    print(f"\nSingular value spectrum (top 30):")
    print(f"  {'Rank':>4}  {'Sigma':>10}  {'Energy%':>10}  {'LoRA params':>12}  {'Compression':>12}")
    print(f"  {'-'*4}  {'-'*10}  {'-'*10}  {'-'*12}  {'-'*12}")

    total_energy = np.sum(S ** 2)
    for r in [1, 2, 4, 8, 16, 20, 32, 64]:
        if r > len(S):
            break
        energy = np.sum(S[:r] ** 2) / total_energy * 100
        lora_params = 2 * d * r
        compression = d * d / lora_params

        # Reconstruct and measure error
        W_approx = U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]
        rel_error = np.linalg.norm(delta_W - W_approx) / np.linalg.norm(delta_W)

        print(f"  {r:>4}  {S[r-1]:>10.2f}  {energy:>9.2f}%  {lora_params:>12,}  {compression:>11.1f}x")

    print(f"\n  Full matrix: {d*d:,} params")
    print(f"  Rank-8 LoRA: {2*d*8:,} params ({d*d/(2*d*8):.1f}x compression)")
    print(f"  Rank-8 captures {np.sum(S[:8]**2)/total_energy*100:.1f}% of update energy")


# ============================================================================
# PART 2: LoRA Forward Pass
# ============================================================================

class LoRALayer:
    """
    LoRA layer: h = W @ x + (alpha / r) * B @ A @ x

    - W: frozen pretrained weight (d_out × d_in)
    - A: trainable down-projection (r × d_in), Kaiming init
    - B: trainable up-projection (d_out × r), zero init
    - alpha: scaling factor (typically equal to r or 2*r)

    At init, B @ A = 0 so the LoRA output is exactly the pretrained output.
    At inference, merge: W_merged = W + (alpha / r) * B @ A — zero overhead.
    """

    def __init__(self, d_in, d_out, rank=8, alpha=16):
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Pretrained weight (frozen)
        self.W = np.random.randn(d_out, d_in) * 0.02

        # LoRA adapters (trainable)
        # A: Kaiming uniform init
        bound = np.sqrt(1.0 / d_in)
        self.A = np.random.uniform(-bound, bound, (rank, d_in))
        # B: zero init — so LoRA starts as identity transform
        self.B = np.zeros((d_out, rank))

        # Cache for backward pass
        self._x = None
        self._a_out = None

    def forward(self, x):
        """x shape: (batch, d_in) -> (batch, d_out)"""
        self._x = x
        h_pretrained = x @ self.W.T                     # (batch, d_out)
        self._a_out = x @ self.A.T                      # (batch, r)
        h_lora = self._a_out @ self.B.T * self.scaling   # (batch, d_out)
        return h_pretrained + h_lora

    def merge(self):
        """Merge LoRA into base weights for zero-overhead inference."""
        return self.W + self.scaling * (self.B @ self.A)

    def forward_merged(self, x):
        """Inference with merged weights — mathematically identical, one matmul."""
        W_merged = self.merge()
        return x @ W_merged.T

    @property
    def trainable_params(self):
        return self.rank * self.d_in + self.d_out * self.rank

    @property
    def total_params(self):
        return self.d_out * self.d_in


def demonstrate_lora_forward():
    print("\n" + "=" * 70)
    print("PART 2: LoRA Forward Pass")
    print("=" * 70)

    np.random.seed(42)
    d_in, d_out, rank = 512, 512, 8
    layer = LoRALayer(d_in, d_out, rank=rank, alpha=16)

    x = np.random.randn(4, d_in)

    # At initialization, B=0 so LoRA output = pretrained output
    h_full = layer.forward(x)
    h_pretrained = x @ layer.W.T
    init_diff = np.max(np.abs(h_full - h_pretrained))
    print(f"\nAt init (B=0): max|LoRA - pretrained| = {init_diff:.2e} (should be ~0)")

    # Simulate some training (non-zero B)
    layer.B = np.random.randn(d_out, rank) * 0.01
    h_separate = layer.forward(x)
    h_merged = layer.forward_merged(x)
    merge_diff = np.max(np.abs(h_separate - h_merged))
    print(f"After training: max|separate - merged| = {merge_diff:.2e} (should be ~0)")

    print(f"\nParameter efficiency:")
    print(f"  Base weight:    {layer.total_params:>10,} params")
    print(f"  LoRA adapters:  {layer.trainable_params:>10,} params")
    print(f"  Ratio:          {layer.trainable_params/layer.total_params*100:.2f}%")


# ============================================================================
# PART 3: LoRA Training
# ============================================================================

def train_lora():
    """
    Train only A and B while W is frozen.

    Gradients via chain rule:
        L = loss(h), h = Wx + (alpha/r) * B @ A @ x

        dL/dB = (alpha/r) * (dL/dh)^T @ x @ A^T    ... outer product over batch
        dL/dA = (alpha/r) * B^T @ (dL/dh)^T @ x     ... depends on B
    """
    print("\n" + "=" * 70)
    print("PART 3: LoRA Training")
    print("=" * 70)

    np.random.seed(42)
    d_in, d_out = 128, 64
    rank = 4
    alpha = 8
    lr = 0.01
    scaling = alpha / rank

    layer = LoRALayer(d_in, d_out, rank=rank, alpha=alpha)

    # Target: a low-rank perturbation of the pretrained weight
    target_A = np.random.randn(rank, d_in) * 0.1
    target_B = np.random.randn(d_out, rank) * 0.1
    W_target = layer.W + scaling * (target_B @ target_A)

    print(f"\nTraining LoRA (rank={rank}) to match a rank-{rank} weight update")
    print(f"Trainable params: {layer.trainable_params:,} / {layer.total_params:,} "
          f"({layer.trainable_params/layer.total_params*100:.2f}%)")

    losses = []
    for step in range(200):
        # Mini-batch
        x = np.random.randn(32, d_in)
        y_target = x @ W_target.T

        # Forward
        h = layer.forward(x)
        loss = np.mean((h - y_target) ** 2)
        losses.append(loss)

        # Backward: dL/dh = 2/N * (h - y_target)
        dL_dh = 2.0 / len(x) * (h - y_target)  # (batch, d_out)

        # Gradients for LoRA parameters
        # dL/dB = scaling * dL_dh^T @ (x @ A^T)  averaged over batch
        a_out = layer._a_out                        # (batch, r)
        dL_dB = scaling * (dL_dh.T @ a_out)         # (d_out, r)

        # dL/dA = scaling * (B^T @ dL_dh^T) @ x  averaged over batch
        dL_dA = scaling * (layer.B.T @ dL_dh.T @ x)  # (r, d_in)

        # Update (W is frozen!)
        layer.A -= lr * dL_dA
        layer.B -= lr * dL_dB

        if step % 50 == 0 or step == 199:
            W_learned = layer.merge()
            weight_error = np.linalg.norm(W_learned - W_target) / np.linalg.norm(W_target)
            print(f"  Step {step:>3}: loss={loss:.6f}, weight_error={weight_error:.6f}")

    # Parameter savings at scale
    print(f"\nParameter savings at scale:")
    for d, name in [(768, "BERT-base"), (1024, "BERT-large"),
                     (4096, "LLaMA-7B"), (8192, "LLaMA-70B")]:
        for r in [4, 8, 16]:
            full = d * d
            lora = 2 * d * r
            print(f"  {name:>12} (d={d:>5}), rank={r:>2}: "
                  f"{lora:>8,} vs {full:>12,} ({lora/full*100:.3f}%)")


# ============================================================================
# PART 4: QLoRA Concepts
# ============================================================================

def quantize_uniform(W, bits=4):
    """Uniform quantization to n-bit integers."""
    n_levels = 2 ** bits
    w_min, w_max = W.min(), W.max()
    scale = (w_max - w_min) / (n_levels - 1)
    zero_point = -w_min / scale

    W_int = np.round(W / scale + zero_point).astype(np.int8)
    W_int = np.clip(W_int, 0, n_levels - 1)

    # Dequantize
    W_deq = (W_int.astype(np.float32) - zero_point) * scale
    return W_int, W_deq, scale, zero_point


def demonstrate_qlora():
    """
    QLoRA: 4-bit quantized base model + float16 LoRA adapters.

    Memory breakdown for a 7B parameter model:
      - FP32: 7B × 4 bytes = 28 GB
      - FP16: 7B × 2 bytes = 14 GB
      - 4-bit: 7B × 0.5 bytes = 3.5 GB
      - QLoRA (rank=16, applied to Q,K,V,O in all layers):
        Base: 3.5 GB + LoRA: ~20 MB = ~3.5 GB total
    """
    print("\n" + "=" * 70)
    print("PART 4: QLoRA Concepts")
    print("=" * 70)

    np.random.seed(42)
    d = 512

    # Simulate a pretrained weight
    W = np.random.randn(d, d).astype(np.float32) * 0.02

    # Quantize to 4-bit
    W_int, W_deq, scale, zp = quantize_uniform(W, bits=4)
    quant_error = np.linalg.norm(W - W_deq) / np.linalg.norm(W)
    print(f"\n4-bit quantization of {d}x{d} weight:")
    print(f"  Quantization error (relative): {quant_error:.4f}")
    print(f"  Max absolute error: {np.max(np.abs(W - W_deq)):.6f}")

    # QLoRA forward: dequantize W, add LoRA
    rank = 8
    alpha = 16
    A = np.random.uniform(-1/np.sqrt(d), 1/np.sqrt(d), (rank, d))
    B = np.zeros((d, rank))

    x = np.random.randn(4, d)

    h_full_precision = x @ W.T                                      # FP32 reference
    h_quantized = x @ W_deq.T                                       # 4-bit only
    h_qlora = x @ W_deq.T + (alpha / rank) * (x @ A.T @ B.T)       # QLoRA

    print(f"\n  FP32 output norm:      {np.linalg.norm(h_full_precision):.4f}")
    print(f"  4-bit output norm:     {np.linalg.norm(h_quantized):.4f}")
    print(f"  QLoRA output norm:     {np.linalg.norm(h_qlora):.4f}")
    print(f"  (At init B=0, so QLoRA = quantized-only)")

    # Memory analysis
    print(f"\nMemory analysis for LLaMA-scale models:")
    print(f"  {'Model':>10}  {'FP32':>8}  {'FP16':>8}  {'4-bit':>8}  {'QLoRA r=16':>12}")
    print(f"  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*12}")
    for name, params_b in [("7B", 7), ("13B", 13), ("70B", 70)]:
        fp32 = params_b * 4
        fp16 = params_b * 2
        q4 = params_b * 0.5
        # LoRA on Q,K,V,O per layer: 4 matrices × 2 adapters × d × r × 2 bytes
        # Estimate: ~0.3% of params are LoRA at rank 16
        n_lora_params = params_b * 1e9 * 0.003
        lora_mem = n_lora_params * 2 / 1e9
        qlora = q4 + lora_mem
        print(f"  {name:>10}  {fp32:>7.1f}G  {fp16:>7.1f}G  {q4:>7.1f}G  {qlora:>10.1f}G")


# ============================================================================
# PART 5: DoRA (Weight-Decomposed LoRA)
# ============================================================================

def demonstrate_dora():
    """
    DoRA decomposes weight W into magnitude m and direction V:
        W = m * (V / ||V||_col)

    where ||V||_col is the column-wise norm.

    Standard LoRA: W' = W + (alpha/r) * B @ A
        — both magnitude and direction change are coupled through B@A.

    DoRA: W' = (m + delta_m) * ((V + (alpha/r)*B@A) / ||V + (alpha/r)*B@A||_col)
        — magnitude m gets its own learnable update delta_m.
        — direction is updated via LoRA on V.
        — this decomposition better captures the geometry of weight updates.

    Reference: Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation" (2024)
    """
    print("\n" + "=" * 70)
    print("PART 5: DoRA (Weight-Decomposed LoRA)")
    print("=" * 70)

    np.random.seed(42)
    d = 128
    rank = 8
    alpha = 16
    scaling = alpha / rank

    # Pretrained weight
    W = np.random.randn(d, d).astype(np.float32) * 0.02

    # Decompose W = m * V_hat (column-wise)
    col_norms = np.linalg.norm(W, axis=0, keepdims=True)  # (1, d)
    V_hat = W / (col_norms + 1e-8)                          # unit direction
    m = col_norms.flatten()                                  # magnitude per column

    # Verify decomposition
    W_reconstructed = m[np.newaxis, :] * V_hat
    recon_error = np.max(np.abs(W - W_reconstructed))
    print(f"\nDecomposition W = m * V_hat: max error = {recon_error:.2e}")

    # Standard LoRA update
    A = np.random.randn(rank, d) * 0.1
    B = np.random.randn(d, rank) * 0.1
    delta_W_lora = scaling * (B @ A)
    W_lora = W + delta_W_lora

    # DoRA update: separate magnitude and direction
    delta_m = np.random.randn(d) * 0.01    # learnable magnitude update
    V_updated = W + scaling * (B @ A)        # direction updated via LoRA
    V_updated_norms = np.linalg.norm(V_updated, axis=0, keepdims=True)
    V_updated_hat = V_updated / (V_updated_norms + 1e-8)
    W_dora = (m + delta_m)[np.newaxis, :] * V_updated_hat

    # Analyze the difference
    lora_mag_change = np.linalg.norm(W_lora, axis=0) - np.linalg.norm(W, axis=0)
    dora_mag_change = delta_m

    lora_dir_change = np.array([
        1 - np.dot(W_lora[:, i], W[:, i]) /
        (np.linalg.norm(W_lora[:, i]) * np.linalg.norm(W[:, i]) + 1e-8)
        for i in range(d)
    ])
    dora_dir_change = np.array([
        1 - np.dot(W_dora[:, i], W[:, i]) /
        (np.linalg.norm(W_dora[:, i]) * np.linalg.norm(W[:, i]) + 1e-8)
        for i in range(d)
    ])

    print(f"\nLoRA vs DoRA weight update analysis:")
    print(f"  {'Metric':>30}  {'LoRA':>10}  {'DoRA':>10}")
    print(f"  {'-'*30}  {'-'*10}  {'-'*10}")
    print(f"  {'Magnitude change (mean)':>30}  "
          f"{np.mean(np.abs(lora_mag_change)):>10.6f}  "
          f"{np.mean(np.abs(dora_mag_change)):>10.6f}")
    print(f"  {'Direction change (mean)':>30}  "
          f"{np.mean(lora_dir_change):>10.6f}  "
          f"{np.mean(dora_dir_change):>10.6f}")
    print(f"  {'Trainable params':>30}  "
          f"{2*d*rank:>10,}  "
          f"{2*d*rank + d:>10,}")

    print(f"\n  Key insight: DoRA decouples magnitude and direction updates.")
    print(f"  Standard LoRA couples them through B@A, limiting expressiveness.")
    print(f"  DoRA adds only d={d} extra params for the magnitude vector.")


# ============================================================================
# Demo
# ============================================================================

def demo():
    """Run all LoRA demonstrations."""
    print("LoRA (Low-Rank Adaptation) from Scratch")
    print("=" * 70)
    print("Hu et al., 2021 — The dominant paradigm for parameter-efficient fine-tuning")
    print()

    low_rank_approximation_analysis()
    demonstrate_lora_forward()
    train_lora()
    demonstrate_qlora()
    demonstrate_dora()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    LoRA Key Ideas:
    1. Fine-tuning updates are inherently low-rank
    2. Decompose update as B@A with r << d: 2dr instead of d² params
    3. Zero init for B → training starts from pretrained behavior
    4. Merge at inference: W + (alpha/r)*B@A → zero overhead
    5. QLoRA: 4-bit base + float16 adapters → 7B model in 4 GB
    6. DoRA: separate magnitude/direction → more expressive updates

    Practical guidelines:
    - Rank 4-16 suffices for most tasks
    - Apply to attention Q, K, V, O projections (sometimes MLP too)
    - alpha typically 2× rank
    - QLoRA enables fine-tuning 70B models on a single GPU
    """)


if __name__ == "__main__":
    demo()
