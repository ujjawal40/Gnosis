# Data Augmentation — More Data Without More Data

## The Central Idea

A model generalizes well when it has seen enough of the variation it will meet at test time. Collecting more labeled data is expensive. Augmentation creates new training examples by applying transformations that **change the input but not the label**.

Every augmentation encodes a belief: "the correct answer is invariant to this transformation." A flipped cat is still a cat. A flipped "6" might be a "9" — so the choice of augmentations is domain knowledge, not a free lunch.

---

## 1. Why It Works

**Vicinal Risk Minimization** (Chapelle et al., 2001). Standard training minimizes the empirical risk over training points — a sum of delta functions. Augmentation replaces each delta with a distribution over a *vicinity* of the point:

```
R_emp = (1/n) Σ L(f(xᵢ), yᵢ)
R_vic = (1/n) Σ E_{x̃ ~ ν(·|xᵢ)} [ L(f(x̃), yᵢ) ]
```

The model is forced to be correct on a neighborhood rather than a point, which smooths the decision function.

**Regularization view.** For small perturbations, training on `x + δ` adds a penalty on the model's sensitivity, roughly `E[(∇ₓf · δ)²]`. Augmenting with Gaussian noise is equivalent, to first order, to Tikhonov regularization (Bishop, 1995).

**Invariance view.** Augmentation teaches the network symmetries that the architecture doesn't build in. CNNs are translation-equivariant by construction but not rotation- or scale-invariant — augmentation fills that gap.

---

## 2. Geometric Augmentations

| Transform | Invariance it teaches | Caveat |
|-----------|----------------------|--------|
| Horizontal flip | Left-right symmetry | Wrong for text, digits |
| Vertical flip | Up-down symmetry | Only for aerial/medical images |
| Random crop / pad-and-crop | Small translations, partial views | Crop must keep the object |
| 90° rotation | Rotational symmetry | Wrong for natural scenes with gravity |
| Translation | Position invariance | Fill value matters at borders |

**Pad-and-crop** (pad 4 pixels, take a random 32×32 crop) plus horizontal flip is the standard CIFAR recipe — `standard_cifar_augmentation()` builds it.

---

## 3. Photometric Augmentations

```
brightness:  x' = x · f
contrast:    x' = (x - mean(x)) · f + mean(x)
```

Color jitter samples f randomly for each image. These teach invariance to lighting and camera differences. **Normalization** (subtract the per-channel mean, divide by std) is not an augmentation — it's a fixed preprocessing step applied after augmentation.

---

## 4. Noise and Occlusion

- **Gaussian noise:** `x' = x + N(0, σ²)` — robustness to sensor noise; ≈ L2 regularization.
- **Salt-and-pepper:** random pixels set to 0 or 1 — robustness to dead pixels.
- **Cutout** (DeVries & Taylor, 2017): zero a random square patch. The model can't rely on any single discriminative region and must use the whole object. It's like dropout applied to the input, in contiguous spatial blocks.

---

## 5. Mixing Augmentations

These change the **label** too, producing soft targets.

**Mixup** (Zhang et al., 2018):

```
λ ~ Beta(α, α)
x̃ = λ x₁ + (1 - λ) x₂
ỹ = λ y₁ + (1 - λ) y₂
```

Encourages the model to behave **linearly between training examples**, which reduces overconfidence and improves calibration and adversarial robustness. Small α (≈ 0.2) keeps most samples close to one of the originals.

**CutMix** (Yun et al., 2019): paste a rectangle from x₂ into x₁. Its area fraction is `1 - λ`, so the side lengths scale by `√(1 - λ)`, and the label is mixed by the actual pasted area. Unlike mixup, every pixel stays a real pixel, so local features remain natural — CutMix typically outperforms mixup on classification and localization.

Mixing methods relate closely to label smoothing (see `09_label_smoothing`): both replace hard one-hot targets with soft ones.

---

## 6. Pipelines and Learned Policies

`AugmentationPipeline` chains transforms, each applied with some probability. Choosing which transforms and magnitudes to use is itself a hyperparameter search:

- **AutoAugment** (Cubuk et al., 2019) learns a policy with reinforcement learning (very expensive).
- **RandAugment** (Cubuk et al., 2020) shows that picking N random transforms at a single global magnitude M works nearly as well, with only 2 hyperparameters.

---

## 7. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| Part 1 functions | Flips, crops, pad-and-crop, rotation, translation |
| Part 2 functions | Brightness, contrast, color jitter, normalization |
| Part 3 functions | Gaussian noise, salt-and-pepper, cutout |
| `mixup`, `cutmix` | Beta-sampled λ, input and label mixing |
| `AugmentationPipeline`, `standard_cifar_augmentation` | Composing stochastic transforms |
| `demo()` | Applies each augmentation and reports output statistics |

---

## Key Papers

- Chapelle, Weston, Bottou & Vapnik (2001) — *Vicinal Risk Minimization*
- Krizhevsky, Sutskever & Hinton (2012) — *ImageNet Classification with Deep CNNs* (crops + flips + PCA color)
- DeVries & Taylor (2017) — *Improved Regularization of CNNs with Cutout*
- Zhang, Cisse, Dauphin & Lopez-Paz (2018) — *mixup: Beyond Empirical Risk Minimization*
- Yun et al. (2019) — *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*
- Cubuk et al. (2019, 2020) — *AutoAugment*; *RandAugment*
- Shorten & Khoshgoftaar (2019) — *A survey on Image Data Augmentation for Deep Learning*
