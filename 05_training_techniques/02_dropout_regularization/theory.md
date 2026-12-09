# Dropout & Regularization — Fighting Overfitting

## The Central Idea

A network with enough parameters can memorize its training set. Regularization is anything that pushes the model toward solutions that **generalize** rather than memorize — by limiting effective capacity, adding noise, or stopping before memorization sets in.

Every technique here can be read in one of two ways:
- **Bayesian:** a prior over parameters (we believe small or sparse weights are more likely).
- **Ensemble / noise:** train many perturbed models and average them.

---

## 1. Dropout

During training, each unit is zeroed independently with probability p:

```
m_i ~ Bernoulli(1 - p)
h̃ = (m ⊙ h) / (1 - p)
```

The division by `(1 - p)` is **inverted dropout**: it keeps `E[h̃] = h`, so nothing needs to change at test time — dropout is simply turned off.

**Why it works:**
1. **Implicit ensemble.** A network with n droppable units defines 2ⁿ sub-networks sharing weights. Training with dropout trains all of them; inference approximates their geometric-mean prediction.
2. **Breaks co-adaptation.** A unit can't rely on a specific partner being present, so it must learn features that are useful on their own.
3. **Adaptive L2 penalty.** For linear/GLM models, Wager et al. (2013) showed dropout is equivalent to an L2 penalty scaled by the data's per-feature variance.

**Gradient:** the mask is applied in the backward pass too — `dh = m ⊙ dh̃ / (1 - p)`. Dropped units receive no gradient for that step.

---

## 2. DropConnect

Instead of zeroing activations, zero individual **weights**:

```
M_ij ~ Bernoulli(1 - p)
y = (M ⊙ W) x / (1 - p)
```

This is a strictly finer-grained noise: dropout is the special case where an entire row of the mask is zero. DropConnect (Wan et al., 2013) is more expensive (a fresh mask per weight) but conceptually shows that the regularizing effect comes from multiplicative noise, not from removing units per se.

---

## 3. L2 Regularization (Weight Decay)

```
L_total = L_data + (λ/2) Σ ‖W‖²
∂/∂W = ∂L_data/∂W + λ W
```

**Bayesian view:** L2 is the negative log of a Gaussian prior `W ~ N(0, 1/λ)`. Minimizing the total loss is MAP estimation.

**Geometric view:** every step shrinks weights by a factor `(1 - ηλ)` before applying the data gradient — hence "weight decay". Small weights mean smoother functions with smaller Lipschitz constants.

Note: with adaptive optimizers (Adam), adding λW to the gradient is *not* the same as decaying weights directly. That distinction is AdamW — see `03_optimizers`.

---

## 4. L1 Regularization

```
L_total = L_data + λ Σ |W|
∂/∂W = ∂L_data/∂W + λ · sign(W)
```

**Bayesian view:** a Laplace prior, which has a sharp peak at zero.

**Why L1 produces sparsity and L2 does not:** the L2 gradient λW vanishes as W → 0, so weights approach zero but never reach it. The L1 gradient has constant magnitude λ regardless of how small W is, so it pushes weights all the way to exactly zero. Geometrically, the L1 ball has corners on the axes, and the loss contours usually touch it there.

---

## 5. Elastic Net

```
L_total = L_data + λ₁ Σ |W| + (λ₂/2) Σ ‖W‖²
```

Combines L1's sparsity with L2's stability. When features are correlated, pure L1 arbitrarily picks one; the L2 term encourages correlated features to share weight (Zou & Hastie, 2005).

---

## 6. Max-Norm Constraint

After each update, project each unit's incoming weight vector back onto a ball:

```
if ‖w‖₂ > c:   w ← c · w / ‖w‖₂
```

This is a hard constraint rather than a penalty. Srivastava et al. (2014) found that dropout + max-norm allows very high learning rates without weights blowing up. Typical c is 3–4.

---

## 7. Early Stopping

Monitor validation loss; stop when it hasn't improved for `patience` epochs, and restore the best weights.

**Why it is regularization:** for a quadratic loss with gradient descent from small initial weights, stopping after t steps with learning rate η is approximately equivalent to L2 regularization with `λ ≈ 1/(ηt)` (Bishop, 1995). Fewer steps = stronger regularization. It is also the cheapest regularizer to tune.

---

## 8. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| `Dropout`, `DropConnect` | Inverted scaling, train/eval behavior, masks reused in backward |
| `l1_penalty/gradient`, `l2_penalty/gradient`, `elastic_net_*` | Penalty values and their gradients |
| `max_norm_constraint` | Projection onto the norm ball |
| `EarlyStopping` | Patience counter and best-weights tracking |
| `RegularizedMLP` | All of the above combined in one trainable model |
| `make_overfit_dataset`, `demo_regularization` | Few samples, many features — a setting that overfits without regularization |

---

## Key Papers

- Hinton et al. (2012) — *Improving neural networks by preventing co-adaptation of feature detectors*
- Srivastava et al. (2014) — *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*
- Wan et al. (2013) — *Regularization of Neural Networks using DropConnect*
- Wager, Wang & Liang (2013) — *Dropout Training as Adaptive Regularization*
- Tibshirani (1996) — *Regression Shrinkage and Selection via the Lasso*
- Zou & Hastie (2005) — *Regularization and Variable Selection via the Elastic Net*
- Prechelt (1998) — *Early Stopping — But When?*
