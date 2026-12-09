# LoRA: Fine-Tuning Through a Low-Rank Bottleneck

## Motivation

Full fine-tuning of a 7B-parameter model with Adam needs memory for weights,
gradients, and two optimizer moments, roughly 16 bytes per parameter (over
100 GB). And every fine-tuned task produces another full copy of the model.

LoRA's bet: **the change you make during fine-tuning is low-rank**, even
though the weights themselves aren't. Train only that low-rank change.

---

## 1. Why Low Rank Is Plausible

### Intrinsic Dimension
Aghajanyan et al. (2020) found that fine-tuning can reach ~90% of full
performance while optimizing in a random subspace of only a few hundred to a
few thousand dimensions. Adapting a pretrained model to a new task is a
"small" change.

### The Eckart–Young Theorem
For any matrix ΔW with singular values σ₁ ≥ σ₂ ≥ …, the best rank-r
approximation (in Frobenius norm) is the truncated SVD, with error
```
‖ΔW − ΔW_r‖_F² = Σ_{i>r} σ_i²
```
If the spectrum decays quickly, a small r captures nearly everything.
`low_rank_approximation_analysis` in `implementation.py` shows this: it
measures reconstruction error against rank.

### Parameter Count
A rank-r factorization of a d_out × d_in matrix:
```
ΔW = B A,   B ∈ ℝ^{d_out × r},   A ∈ ℝ^{r × d_in}
params: r (d_in + d_out)   instead of   d_in · d_out
```
For a 4096 × 4096 layer at r = 8: 65,536 vs 16.8M, which is **0.39%**.

---

## 2. The LoRA Forward Pass

```
h = W x + (α / r) · B A x
```
- **W** is frozen (no gradient, no optimizer state).
- **A** is initialized randomly (Kaiming-style), **B** is initialized to zero.
  So BA = 0 at the start, and the model begins *exactly* at the pretrained
  function. Training starts from a known-good point instead of a random
  perturbation.
- **α / r** scales the update. Fixing α while changing r keeps the update's
  magnitude roughly constant, so you don't have to retune the learning rate
  for every rank. (rsLoRA argues α/√r is better at large r.)

### Merging: Zero Inference Overhead
Because the update is linear:
```
W_merged = W + (α / r) · B A
h = W_merged x
```
After training, fold the adapter into W. Inference is a single matmul, the
same as the original model. You can **unmerge** by subtracting, or store many
small adapters and swap them on one base model.

`LoRALayer.merge` and `forward_merged` implement this. The demo checks that
both paths give the same output.

---

## 3. Gradients

Let G = ∂L/∂h (shape batch × d_out), s = α/r, and u = x Aᵀ (batch × r, the
cached `_a_out`). Then
```
∂L/∂B = s · Gᵀ u           = s · Gᵀ (x Aᵀ)         (d_out × r)
∂L/∂A = s · (G B)ᵀ x                               (r × d_in)
∂L/∂W = not computed (frozen)
```
Two things follow:
- At initialization B = 0, so ∂L/∂A = 0. **Only B learns in the first
  step.** Once B is nonzero, A starts moving. This is why initializing both to
  zero would be fatal: neither would ever get a gradient.
- Memory savings come from not storing gradients or Adam moments for W.
  Activations still have to be stored, so LoRA reduces optimizer memory, not
  activation memory.

`train_lora` uses these exact gradients to fit a target rank-r update with
W frozen.

---

## 4. QLoRA: Quantize the Frozen Part

### The Idea (Dettmers et al., 2023)
W never changes, so store it in **4 bits**. Dequantize on the fly for the
forward pass, and keep A and B in 16-bit.

```
h = dequant(W_4bit) x + (α/r) · B A x
```

### Memory for a 7B Model
| Component | Full FT (fp16 + Adam) | LoRA (fp16) | QLoRA |
|-----------|----------------------|-------------|-------|
| Base weights | 14 GB | 14 GB | **~3.5 GB** |
| Gradients + optimizer state | ~84 GB | MBs | MBs |

That's what made fine-tuning a 65B model on a single 48 GB GPU possible.

### Connection to the Code
`quantize_uniform` does plain min–max **uniform** quantization to 2^bits
levels. Real QLoRA uses three refinements:
- **NF4 (4-bit NormalFloat):** quantization levels placed at quantiles of a
  normal distribution, since trained weights are roughly Gaussian. That's
  information-theoretically better than uniform levels.
- **Block-wise scales:** one scale per 64 weights, so a single outlier
  doesn't wreck the precision of the whole tensor.
- **Double quantization:** the scales themselves are quantized.

The LoRA adapters learn to compensate partly for quantization error, since
they're trained against the quantized base model.

---

## 5. DoRA: Separate Magnitude from Direction

### The Observation (Liu et al., 2024)
Decompose each column of a weight matrix into a length and a unit direction:
```
W = m · V / ‖V‖_c          m ∈ ℝ^{1 × d_in},  ‖·‖_c = column-wise norm
```
In full fine-tuning, magnitude and direction changes are only weakly
correlated. Plain LoRA tends to couple them, so it can't reproduce that
learning pattern.

### DoRA
```
W' = (m + Δm) · (V + (α/r) B A) / ‖V + (α/r) B A‖_c
```
- **Magnitude:** its own learnable vector (d_in extra parameters, almost
  nothing).
- **Direction:** updated with LoRA, then renormalized.

DoRA often closes much of the gap between LoRA and full fine-tuning at the
same rank. The cost is the normalization, which makes merging slightly more
involved and training a bit slower.

`demonstrate_dora` performs the decomposition and compares how LoRA and DoRA
update magnitude and direction.

---

## Practical Notes
- **Where to put adapters:** the original paper adapted only the attention
  query and value projections (W_q, W_v). Applying LoRA to *all* linear layers
  (including the MLP) usually helps more than raising r.
- **Rank:** r = 8–16 is a common default. Raising r has diminishing returns,
  consistent with the low intrinsic dimension of the update.
- **Learning rate:** typically ~10× higher than for full fine-tuning, since
  far fewer parameters move and B starts at zero.
- **Limits:** tasks that need a lot of new knowledge (continued pretraining,
  a new language) can exceed what a low-rank update can hold.

---

## Key Papers
- Aghajanyan, Zettlemoyer & Gupta (2020), *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*
- Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*
- Kalajdzievski (2023), *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* (rsLoRA)
- Liu et al. (2024), *DoRA: Weight-Decomposed Low-Rank Adaptation*
- Biderman et al. (2024), *LoRA Learns Less and Forgets Less*
