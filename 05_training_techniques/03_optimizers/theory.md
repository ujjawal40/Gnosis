# Optimizers — How Parameters Actually Move

## The Central Idea

Backpropagation gives us the gradient g = ∇L(θ). An optimizer decides **what to do with it**. Plain gradient descent uses the raw gradient; every improvement since adds one of two ideas:

1. **Momentum** — remember past gradients to smooth noise and build speed along consistent directions.
2. **Adaptivity** — give each parameter its own step size based on how large its gradients have been.

Adam combines both. Learning rate schedules then control the overall step size over time.

---

## 1. Stochastic Gradient Descent

```
θ ← θ - η · g
```

g is computed on a mini-batch, so it is an unbiased but noisy estimate of the full gradient. The noise is not only a cost — it helps escape sharp minima and saddle points.

**The ill-conditioning problem.** On a loss surface with curvatures λ_max and λ_min, stability requires `η < 2/λ_max`, but progress along the flattest direction is proportional to `η·λ_min`. Convergence speed is governed by the condition number κ = λ_max/λ_min. The Rosenbrock function used in `demo_rosenbrock_trajectories()` is a classic narrow curved valley with large κ — SGD zig-zags across it.

---

## 2. Momentum

```
v ← β v + g
θ ← θ - η v
```

v is an exponentially weighted sum of past gradients. Along directions where gradients agree, it grows to roughly `g/(1 - β)` (10× for β = 0.9). Along directions where they oscillate, they cancel. This damps the zig-zag and accelerates progress along the valley floor.

Physical picture: a heavy ball rolling downhill with friction `(1 - β)`.

---

## 3. Nesterov Accelerated Gradient

Evaluate the gradient at the **look-ahead** position:

```
v ← β v + ∇L(θ - η β v)
θ ← θ - η v
```

If momentum is about to overshoot, the look-ahead gradient already points back, giving an earlier correction. For convex problems Nesterov achieves the optimal O(1/t²) rate versus O(1/t) for plain gradient descent. In practice it is usually implemented with an equivalent reformulation that avoids a second gradient evaluation.

---

## 4. AdaGrad

```
G ← G + g²
θ ← θ - η · g / (√G + ε)
```

Each parameter's step is divided by the root of its accumulated squared gradient. Rarely-updated parameters (e.g. embeddings of rare words) keep large steps; frequently-updated ones get smaller steps. **Problem:** G only grows, so the effective learning rate decays to zero and training stalls.

---

## 5. RMSProp

Replace the sum with an exponential moving average:

```
s ← ρ s + (1 - ρ) g²
θ ← θ - η · g / (√s + ε)
```

The denominator now tracks the *recent* gradient magnitude, so step sizes stop shrinking forever. Proposed by Hinton in his Coursera lectures, never formally published.

---

## 6. Adam

Momentum (first moment) + RMSProp (second moment) + bias correction:

```
m ← β₁ m + (1 - β₁) g
v ← β₂ v + (1 - β₂) g²
m̂ = m / (1 - β₁ᵗ)
v̂ = v / (1 - β₂ᵗ)
θ ← θ - η · m̂ / (√v̂ + ε)
```

**Why bias correction?** m and v start at 0. After one step, `m = (1 - β₁) g = 0.1 g` — ten times too small. Dividing by `(1 - β₁ᵗ)` rescales the early estimates to be unbiased; the correction disappears as t grows.

**Interpretation:** `m̂/√v̂` is roughly a signal-to-noise ratio. The update magnitude is approximately bounded by η regardless of the gradient's scale, which makes Adam robust to badly scaled problems. Defaults: β₁ = 0.9, β₂ = 0.999, ε = 1e-8.

---

## 7. AdamW — Decoupled Weight Decay

Adding L2 to the loss gives a gradient `g + λθ`, and Adam then divides *that* by √v̂. Parameters with large gradient history get **less** regularization — not what we want.

AdamW (Loshchilov & Hutter, 2019) applies decay directly to the weights, outside the adaptive scaling:

```
θ ← θ - η · ( m̂ / (√v̂ + ε) + λ θ )
```

For SGD the two forms are equivalent; for Adam they are not. AdamW is the default optimizer for Transformers.

---

## 8. Learning Rate Schedules

The best learning rate changes during training: large early to make progress and explore, small late to settle into a minimum.

| Schedule | Formula / behavior |
|----------|-------------------|
| `StepLR` | Multiply η by γ every k epochs |
| `CosineAnnealingLR` | `η_t = η_min + ½(η_max - η_min)(1 + cos(πt/T))` |
| `WarmupCosineAnnealingLR` | Linear ramp from ~0 for the first steps, then cosine decay |
| `OneCycleLR` | Ramp up to a high η, then anneal far below the start (see `06_lr_finder`) |

**Why warmup?** Early in training Adam's v̂ estimates are based on very few samples, and in Transformers early gradients can be very large. A short linear warmup prevents early instability — it's essential for training Transformers with Adam.

---

## 9. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| `Optimizer` base class | Shared `step()` interface over a list of parameters |
| `SGD` … `AdamW` | Each update rule above, implemented with explicit state |
| `LRScheduler` subclasses | The four schedules |
| `demo_rosenbrock_trajectories()` | Optimizer paths in an ill-conditioned valley |
| `TinyMLP`, `demo_mlp_convergence()` | Loss curves of each optimizer on spiral data |
| `demo_lr_schedulers()` | Learning-rate curves over time |

---

## Key Papers

- Robbins & Monro (1951) — *A Stochastic Approximation Method*
- Polyak (1964) — *Some methods of speeding up the convergence of iteration methods* (momentum)
- Nesterov (1983) — *A method for solving the convex programming problem with convergence rate O(1/k²)*
- Duchi, Hazan & Singer (2011) — *Adaptive Subgradient Methods* (AdaGrad)
- Kingma & Ba (2015) — *Adam: A Method for Stochastic Optimization*
- Loshchilov & Hutter (2017) — *SGDR: Stochastic Gradient Descent with Warm Restarts*
- Loshchilov & Hutter (2019) — *Decoupled Weight Decay Regularization* (AdamW)
