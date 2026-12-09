# Learning Rate Finder & Cyclical Schedules

## The Central Idea

The learning rate is the single most important hyperparameter. Too small and training crawls; too large and it diverges. The usual approach — try several values, each for a full training run — is expensive.

Leslie Smith's observation: **you can find a good learning rate in a single short run** by sweeping it upward and watching the loss. And once you know the usable range, it pays to **move through that range** during training rather than sit at one value.

---

## 1. The LR Range Test

Train for a few hundred mini-batches while increasing the learning rate **exponentially** from a tiny value to a huge one:

```
η_k = η_min · (η_max / η_min)^(k / (K - 1)),    k = 0, …, K-1
```

Exponential spacing gives equal resolution per order of magnitude — 1e-6 to 1e-5 gets the same number of steps as 1 to 10.

Record the loss at every step. A typical curve has three regions:

```
loss
 │‾‾‾‾‾‾‾‾‾\                    /
 │          \                  /   ← diverging: LR too high
 │  too low  \_______________/
 │  (flat)     steepest   min
 └────────────────────────────────── log(η)
```

**Smoothing.** Per-batch losses are noisy, so the code tracks an exponential moving average:

```
s_k = β · loss_k + (1 - β) · s_{k-1}
```

**Picking η.** The minimum of the curve is already too aggressive — the loss is about to blow up there. Common heuristics:
- the point of **steepest descent** (most negative slope of the smoothed loss), or
- one order of magnitude below the minimum.

`suggest_lr()` takes the steepest-descent point and divides by 10 for safety. `is_diverging()` stops the test early once the loss exceeds a multiple of its minimum.

---

## 2. Cyclical Learning Rates (CLR)

Instead of decaying monotonically, oscillate between a lower and upper bound (Smith, 2017):

```
cycle = 1 + ⌊ t / (2s) ⌋
x     = | t/s - 2·cycle + 1 |
η_t   = η_base + (η_max - η_base) · max(0, 1 - x) · scale(t)
```

where s is the half-cycle length (`step_size`). This produces a triangle wave. Variants set `scale(t)`:
- **triangular:** scale = 1
- **triangular2:** halve the amplitude every cycle
- **exp_range:** scale = γᵗ

**Why oscillating helps:**
1. **Escaping saddle points.** Periods of high η inject energy to leave flat regions where gradients are tiny.
2. **Implicit search.** Cycling covers the good range repeatedly, so you don't need to know the exact optimum.
3. **Flat minima.** High-η phases can't settle in sharp minima; the model ends up in wide basins, which tend to generalize better.

Good bounds come straight from the range test: η_max near the steepest-descent point, η_base a factor of 3–10 below.

---

## 3. The 1cycle Policy

A single cycle over the whole of training, followed by an annihilation phase (Smith & Topin, 2019):

```
Phase 1 (≈ 45%):  η rises    η_max/div  →  η_max
Phase 2 (≈ 45%):  η falls    η_max      →  η_max/div
Phase 3 (≈ 10%):  η falls    η_max/div  →  far below (e.g. /1e4)
```

Momentum is cycled **inversely** (high when η is low, low when η is high) — when steps are big, less momentum keeps updates stable.

**Super-convergence.** With 1cycle and a large η_max, some networks reach the same accuracy in 5–10× fewer epochs. The large learning rate acts as a strong regularizer, so other regularization (weight decay, dropout) often needs to be *reduced*.

PyTorch's `OneCycleLR` and the fast.ai training loop are direct implementations of this policy.

---

## 4. Relation to Other Schedules

| Schedule | Shape | Idea |
|----------|-------|------|
| Step decay | Staircase down | Classic; needs hand-picked milestones |
| Cosine annealing | Smooth decay | No milestones; see `03_optimizers` |
| Warm restarts (SGDR) | Repeated cosine | Similar motivation to CLR |
| CLR | Triangle wave | Cover the good range repeatedly |
| 1cycle | Up, then far down | Fast convergence with regularization |

---

## 5. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| `LRRangeTest` | Exponential sweep, EMA smoothing, `suggest_lr`, divergence check |
| `CyclicalLR` | Triangle wave with `triangular`, `triangular2`, `exp_range` modes |
| `OneCycleLR` | Warmup, anneal, and annihilation phases |
| `demo_lr_finder()` | Runs the range test on a toy problem and prints the schedules |

`model.py` and `train.py` repeat the experiment in PyTorch on MNIST, comparing a constant learning rate against CLR and 1cycle.

---

## Key Papers

- Smith (2017) — *Cyclical Learning Rates for Training Neural Networks*
- Smith (2018) — *A disciplined approach to neural network hyper-parameters: Part 1*
- Smith & Topin (2019) — *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates*
- Loshchilov & Hutter (2017) — *SGDR: Stochastic Gradient Descent with Warm Restarts*
- Howard & Gugger (2020) — *Fastai: A Layered API for Deep Learning*
