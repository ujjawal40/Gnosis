# Normalization — Keeping Activations Well-Behaved

## The Central Idea

Deep networks are compositions of many layers. If each layer slightly shifts or rescales the distribution of its outputs, those changes compound: activations explode or vanish, gradients follow, and the optimal learning rate for one layer is wrong for another.

Normalization layers fix the **first two moments** of activations (mean 0, variance 1) and then let the network learn whatever scale and shift it actually wants:

```
y = γ · (x - μ) / √(σ² + ε) + β
```

Every method in this module uses this same formula. **They differ only in which axes μ and σ² are computed over.**

---

## 1. Why Normalize At All?

Three complementary explanations, from oldest to most current:

1. **Internal covariate shift** (Ioffe & Szegedy, 2015): each layer's input distribution changes as earlier layers update, so each layer chases a moving target. Normalization pins the distribution down.
2. **Smoother loss landscape** (Santurkar et al., 2018): BatchNorm's real benefit is that it makes the loss and its gradients more Lipschitz, so larger learning rates are stable. Experiments show BN helps even when covariate shift is artificially *increased*.
3. **Scale invariance**: for normalized layers, `f(αW) = f(W)`. The gradient is orthogonal to W and shrinks as ‖W‖ grows, giving an implicit, self-tuning effective learning rate.

The practical result is the same: faster training, higher usable learning rates, and less sensitivity to initialization.

---

## 2. Batch Normalization

For an input of shape `(N, D)` (or `(N, C, H, W)` for conv nets), statistics are computed **across the batch** for each feature/channel:

```
μ_j  = (1/N) Σ_i x_ij
σ²_j = (1/N) Σ_i (x_ij - μ_j)²
x̂_ij = (x_ij - μ_j) / √(σ²_j + ε)
y_ij = γ_j · x̂_ij + β_j
```

**Train vs. inference.** At test time there may be a single example, so batch statistics are unavailable. During training BN keeps running averages:

```
running_μ  ← (1 - m) · running_μ  + m · μ_batch
running_σ² ← (1 - m) · running_σ² + m · σ²_batch
```

and uses them at inference. Forgetting to switch modes (`model.eval()`) is one of the most common bugs in deep learning — `experiment_training_vs_inference()` demonstrates the output difference.

**Backward pass.** Because μ and σ² depend on *every* example in the batch, the gradient couples examples together. With `x̂ = (x - μ)/σ` and upstream gradient `dy`:

```
dγ = Σ_i dy_i · x̂_i
dβ = Σ_i dy_i
dx̂ = dy · γ
dx = (1 / (N·σ)) · (N·dx̂ - Σ dx̂ - x̂ · Σ(dx̂ · x̂))
```

The last line is the compact form derived by pushing the chain rule through μ and σ². The two subtracted terms remove the components of the gradient along the mean and along x̂ — exactly the directions the normalization makes the output invariant to. `experiment_backward_pass()` checks this against numerical gradients.

**Weaknesses:** depends on batch size (noisy for small batches), awkward for RNNs and variable-length sequences, and train/inference behavior differs.

---

## 3. Layer Normalization

Statistics are computed **across features, per example**:

```
μ_i  = (1/D) Σ_j x_ij
σ²_i = (1/D) Σ_j (x_ij - μ_i)²
```

No dependence on the batch, identical behavior in training and inference, works for any sequence length. This is why every Transformer uses LayerNorm (or RMSNorm).

---

## 4. Group Normalization

For conv features `(N, C, H, W)`, split the C channels into G groups and normalize over `(C/G, H, W)` within each group, per example.

- G = 1 → LayerNorm over (C, H, W)
- G = C → InstanceNorm

GroupNorm (Wu & He, 2018) matches BatchNorm accuracy on detection/segmentation where the per-GPU batch size is only 1–2 images.

---

## 5. Instance Normalization

Normalize each channel of each example independently over `(H, W)`. This removes per-image contrast and color statistics — exactly the "style" information — which is why it is the standard choice in style transfer (Ulyanov et al., 2016) and many GAN generators.

---

## 6. RMSNorm

Drop the mean-centering and divide by the root mean square only:

```
RMS(x) = √( (1/D) Σ_j x_j² + ε )
y = γ · x / RMS(x)
```

Zhang & Sennrich (2019) found that the re-*scaling* is what matters; re-*centering* contributes little. RMSNorm is cheaper (one reduction instead of two, no β) and is used by LLaMA, Mistral, Gemma and most recent LLMs.

---

## 7. Summary: Which Axes?

For a tensor of shape `(N, C, H, W)`:

| Method | Statistics over | Depends on batch? | Typical use |
|--------|----------------|-------------------|-------------|
| BatchNorm | N, H, W (per C) | Yes | CNNs with large batches |
| LayerNorm | C, H, W (per N) | No | Transformers, RNNs |
| GroupNorm | C/G, H, W (per N, G) | No | Detection, small batches |
| InstanceNorm | H, W (per N, C) | No | Style transfer, GANs |
| RMSNorm | C (per N), no centering | No | Modern LLMs |

`experiment_norm_dimensions()` prints the shapes of μ and σ² for each method so you can see this table directly.

---

## 8. Connection to the Code

| Class / function | What it shows |
|------------------|---------------|
| `BatchNorm` | Forward, full backward, running statistics, train/eval modes |
| `LayerNorm`, `GroupNorm`, `InstanceNorm`, `RMSNorm` | Same formula, different reduction axes |
| `experiment_normalization_comparison()` | Output statistics after each method |
| `experiment_backward_pass()` | Analytical vs. numerical gradient check |
| `experiment_training_vs_inference()` | Why BN needs running statistics |
| `experiment_norm_dimensions()` | Which axes each method reduces over |

---

## Key Papers

- Ioffe & Szegedy (2015) — *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*
- Ba, Kiros & Hinton (2016) — *Layer Normalization*
- Ulyanov, Vedaldi & Lempitsky (2016) — *Instance Normalization: The Missing Ingredient for Fast Stylization*
- Wu & He (2018) — *Group Normalization*
- Santurkar et al. (2018) — *How Does Batch Normalization Help Optimization?*
- Zhang & Sennrich (2019) — *Root Mean Square Layer Normalization*
