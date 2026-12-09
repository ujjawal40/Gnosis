# Label Smoothing & Robust Classification Losses

## The Central Idea

Standard cross-entropy with one-hot targets asks the model to output probability **exactly 1** for the correct class. Under softmax, that requires the correct logit to be infinitely larger than the others. The model never gets there, but it keeps trying — logits grow without bound, predictions become overconfident, and the network becomes brittle to noisy labels.

The losses in this module all modify cross-entropy to answer one of three questions:
- **Label smoothing / confidence penalty:** how do we stop the model from becoming overconfident?
- **Focal loss:** how do we stop easy examples from dominating the gradient?
- **Symmetric cross-entropy:** how do we stay robust when some labels are wrong?

---

## 1. Why Cross-Entropy Overfits Confidence

For softmax probabilities p = softmax(z) and a one-hot target y, the gradient with respect to the logits is:

```
∂L/∂z_k = p_k - y_k
```

For the correct class this is `p_c - 1`, which is negative until `p_c = 1` exactly. So there is **always** pressure to push z_c up and the other logits down, even on examples the model already gets right with 99.9% confidence.

---

## 2. Label Smoothing

Replace the one-hot target with a mixture of one-hot and uniform (Szegedy et al., 2016):

```
y_smooth = (1 - ε) · y_onehot + ε / K
```

So the correct class gets `1 - ε + ε/K` and every other class gets `ε/K`. The loss decomposes as:

```
L_LS = (1 - ε) · CE(y_onehot, p) + ε · CE(uniform, p)
```

The second term is (up to a constant) the KL divergence from the uniform distribution — a pull toward less confident predictions.

**Optimal logits are now finite.** The gradient is `p_k - y_smooth,k`, which is zero when p equals the smoothed target. The logit gap between the correct class and the others settles at a finite value:

```
z_c - z_other = log( (1 - ε + ε/K) / (ε/K) )
```

**Effects (Müller, Kornblith & Hinton, 2019):**
- Better **calibration** — predicted confidence matches actual accuracy more closely.
- Penultimate-layer representations form tight, equidistant clusters per class.
- **Downside:** that clustering erases the information about which wrong classes are "similar", which makes smoothed teachers *worse* for knowledge distillation.

Typical ε = 0.1. Standard in Inception, Transformer machine translation, and many image classifiers.

---

## 3. Confidence Penalty

Instead of changing the targets, penalize low-entropy predictions directly (Pereyra et al., 2017):

```
L = CE(y, p) - β · H(p),      H(p) = -Σ_k p_k log p_k
```

Subtracting entropy rewards spreading probability mass. Label smoothing penalizes KL(uniform ‖ p); the confidence penalty penalizes KL(p ‖ uniform) — the same idea with the KL in the other direction. The code returns only the `-β·H(p)` term, to be added to the standard cross-entropy.

---

## 4. Focal Loss

In dense object detection, the overwhelming majority of candidate boxes are easy background. Each contributes a small loss, but there are so many that together they dominate the gradient. Focal loss (Lin et al., 2017) down-weights well-classified examples:

```
FL(p_t) = -α · (1 - p_t)^γ · log(p_t)
```

where p_t is the predicted probability of the true class.

| p_t | CE | FL (γ = 2) | Reduction |
|-----|-----|-----------|-----------|
| 0.9 (easy) | 0.105 | 0.00105 | 100× |
| 0.5 | 0.693 | 0.173 | 4× |
| 0.1 (hard) | 2.303 | 1.865 | ~1.2× |

- γ = 0 recovers (α-weighted) cross-entropy.
- γ = 2 is the standard choice.
- α is a class-balance weight; in the original paper α = 0.25 is applied to the foreground class.

Focal loss also helps calibration: it implicitly includes an entropy-increasing term, so it acts similarly to a confidence penalty (Mukhoti et al., 2020).

---

## 5. Symmetric Cross-Entropy

With noisy labels, cross-entropy overfits the wrong labels, because the loss on a confidently-wrong-labeled example is huge. Wang et al. (2019) add the **reverse** cross-entropy:

```
L_SCE = α · CE(q, p) + β · RCE(q, p)

CE  = -Σ_k q_k log p_k       (standard: label q, prediction p)
RCE = -Σ_k p_k log q_k       (reversed roles)
```

q is one-hot, so `log q_k = log 0` for the wrong classes. The fix is to clamp it to a constant A (the code uses `log(q + 1e-4)`, so A ≈ log(1e-4)). Then:

```
RCE = -A · (1 - p_y)
```

RCE is **bounded** and linear in p_y, so a mislabeled example can contribute at most a fixed amount of loss. Bounded losses like this (and MAE) are provably noise-tolerant; the CE term keeps learning fast on clean data.

---

## 6. Summary

| Loss | Changes | Fixes |
|------|---------|-------|
| Label smoothing | Targets | Overconfidence, calibration |
| Confidence penalty | Adds −βH(p) | Overconfidence |
| Focal loss | Per-example weight (1 − p_t)^γ | Easy-example dominance, class imbalance |
| Symmetric CE | Adds bounded reverse CE | Label noise |

---

## 7. Connection to the Code

| Function | What it shows |
|----------|---------------|
| `label_smoothing`, `smooth_cross_entropy` | Target construction and the resulting loss |
| `focal_loss` | Modulating factor (1 − p_t)^γ and α weighting |
| `confidence_penalty` | Entropy regularization term |
| `symmetric_cross_entropy` | CE + clamped reverse CE |
| `demo()` | Loss values on confident-correct, confident-wrong and uncertain predictions |

`model.py` provides PyTorch modules for each loss; `train.py` compares them on Fashion-MNIST, including calibration.

---

## Key Papers

- Szegedy et al. (2016) — *Rethinking the Inception Architecture for Computer Vision* (label smoothing)
- Pereyra et al. (2017) — *Regularizing Neural Networks by Penalizing Confident Output Distributions*
- Lin, Goyal, Girshick, He & Dollár (2017) — *Focal Loss for Dense Object Detection*
- Guo, Pleiss, Sun & Weinberger (2017) — *On Calibration of Modern Neural Networks*
- Müller, Kornblith & Hinton (2019) — *When Does Label Smoothing Help?*
- Wang et al. (2019) — *Symmetric Cross Entropy for Robust Learning with Noisy Labels*
- Mukhoti et al. (2020) — *Calibrating Deep Neural Networks using Focal Loss*
