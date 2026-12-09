# Transfer Learning — Reusing Learned Representations

## The Problem

Training from scratch needs a lot of labeled data. Most real tasks don't have it. But features learned on one large task (ImageNet, web text) are often useful for many others. Transfer learning reuses them.

## Why Features Transfer

Deep networks learn a **hierarchy**:

- Early layers: generic features (edges, textures; in text, character and word patterns).
- Middle layers: reusable parts and motifs.
- Late layers: task-specific features.

Yosinski et al. (2014) measured this directly: transferability decreases with depth, and the gap grows the more the source and target tasks differ.

## Strategies

**1. Feature extraction (linear probing)**
Freeze the whole pretrained network; train only a new head on its features.
```
min_W  L( W · φ_frozen(x), y )
```
Cheap, with little risk of overfitting. Best when the target data is small and similar to the source.

**2. Full fine-tuning**
Initialize from pretrained weights and train everything with a small learning rate.
Most accurate when you have enough data; can destroy pretrained features if the learning rate is too high ("catastrophic forgetting").

**3. Discriminative learning rates (ULMFiT)**
Give each layer its own learning rate, decaying toward the input:
```
η_l = η_base / γ^{(L − l)}      (e.g. γ = 2.6)
```
Generic early layers barely move; task-specific late layers adapt quickly.

**4. Gradual unfreezing**
Unfreeze one layer group at a time, top-down, across epochs.

## Choosing a Strategy

| Target data | Similar to source | Different from source |
|---|---|---|
| Small | Feature extraction | Feature extraction from earlier layers |
| Large | Fine-tune | Fine-tune (or train from scratch) |

## Negative Transfer

If source and target are unrelated, pretrained features can *hurt*. Always compare against a from-scratch baseline.

## Connection to the Code

- `PretrainedMLP` is trained on a source task and exposes its hidden features.
- `feature_extraction` freezes the backbone and fits a new softmax head.
- `fine_tuning` updates all layers with a small learning rate.
- `discriminative_lr` applies per-layer learning rates.
- `demo()` compares all three against training from scratch on a small target set.

## The Modern View

Foundation models make transfer learning the default. Parameter-efficient fine-tuning (LoRA, Module 08/06) is transfer learning where you update a tiny low-rank subspace instead of the full weights.

## References
- Yosinski et al. (2014) "How Transferable Are Features in Deep Neural Networks?"
- Howard & Ruder (2018) "Universal Language Model Fine-tuning for Text Classification" (ULMFiT)
- Kornblith, Shlens & Le (2019) "Do Better ImageNet Models Transfer Better?"
- Kumar et al. (2022) "Fine-Tuning Can Distort Pretrained Features and Underperform Out-of-Distribution"
