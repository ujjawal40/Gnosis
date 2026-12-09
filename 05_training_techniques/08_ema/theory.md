# Weight Averaging — EMA, SWA, Polyak & Model Soups

## The Central Idea

SGD doesn't converge to a point; with a non-zero learning rate it keeps **bouncing around** a minimum, driven by mini-batch noise. Any single snapshot of the weights is a noisy sample from that bouncing.

**Averaging weights over time (or across runs) cancels that noise**, landing closer to the center of the basin. Models at the center of wide, flat basins tend to generalize better. And averaging is nearly free — no extra gradient computations.

---

## 1. Exponential Moving Average (EMA)

Keep a shadow copy of the parameters, updated after every optimizer step:

```
θ_ema ← d · θ_ema + (1 - d) · θ
```

Unrolled, this is a weighted average of all past iterates with geometrically decaying weights:

```
θ_ema(t) = (1 - d) Σ_k d^(t-k) θ_k
```

The effective window is about `1/(1 - d)` steps — 1,000 steps for d = 0.999, 10,000 for d = 0.9999.

**Warmup.** Early in training the shadow is dominated by the random initialization. The implementation follows the TensorFlow convention of capping the decay early on:

```
d_t = min(d, (1 + t) / (10 + t))
```

so the shadow tracks the model closely at first and only becomes a long-horizon average later.

**Usage:** train with θ, **evaluate and deploy with θ_ema**. EMA is standard in diffusion models, GANs (the generator), semi-supervised methods (Mean Teacher), and self-supervised methods like BYOL, where the target network is an EMA of the online network.

---

## 2. Polyak–Ruppert Averaging

The classical, uniform version (Polyak & Juditsky, 1992):

```
θ̄_T = (1 / (T - t₀)) Σ_{t=t₀}^{T} θ_t
```

For convex stochastic optimization, averaging SGD iterates achieves the **optimal statistical rate** even with a constant or slowly decaying learning rate — the average does the variance reduction that a decaying learning rate would otherwise have to do. `t₀` skips the early, far-from-optimum iterates (`start_step` in the code).

---

## 3. Stochastic Weight Averaging (SWA)

Izmailov et al. (2018) apply Polyak averaging to deep learning, with two changes:
1. Average only **once per epoch** (or per cycle), not every step, so the snapshots are diverse.
2. Use a **constant or cyclical high learning rate** during the averaging phase, so SGD explores the basin instead of settling in one corner.

Running mean (so only one copy is stored):

```
θ_swa ← (n · θ_swa + θ) / (n + 1)
```

**Geometric insight:** SGD iterates tend to lie near the *boundary* of a wide, low-loss region. Their average lies in the *interior*, where the loss is flatter — the train loss may barely change, but test accuracy improves.

**BatchNorm caveat:** running statistics collected for the individual snapshots don't match the averaged weights. After averaging, run one pass over the training data to recompute them (`torch.optim.swa_utils.update_bn`).

---

## 4. Model Soups

Wortsman et al. (2022): fine-tune the same pretrained model several times with different hyperparameters, then **average the final weights** — no ensembling at inference time.

```
uniform soup:  θ_soup = (1/K) Σ_k θ_k

greedy soup:   sort models by validation accuracy
               soup = [best]
               for each remaining model m:
                   if val_acc(avg(soup + [m])) ≥ val_acc(avg(soup)):
                       soup.append(m)
```

**Why can you average independently trained networks at all?** Normally you can't — two networks from different random initializations occupy different basins, and their average is garbage. But fine-tuned models that share a **pretrained initialization** stay in the same basin (they're *linearly mode connected*), so interpolating between them keeps loss low. The greedy variant guards against including a model that left the basin.

---

## 5. Comparison

| Method | Weights | When averaged | Typical use |
|--------|---------|---------------|-------------|
| EMA | Geometric decay | Every step | Diffusion, GANs, self-supervised |
| Polyak | Uniform | Every step after t₀ | Convex / theoretical |
| SWA | Uniform | Per epoch, high LR | Final epochs of supervised training |
| Model soup | Uniform or greedy | Across separate fine-tuning runs | Fine-tuning large pretrained models |

---

## 6. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| `EMA` | Shadow weights with decay warmup |
| `SWA` | Running uniform average of snapshots |
| `PolyakAveraging` | Uniform average starting at `start_step` |
| `model_soup_uniform`, `model_soup_greedy` | Averaging across runs, with validation-gated selection |
| `demo()` | Noisy SGD on a toy problem: raw vs. averaged parameters |

---

## Key Papers

- Polyak & Juditsky (1992) — *Acceleration of Stochastic Approximation by Averaging*
- Tarvainen & Valpola (2017) — *Mean teachers are better role models*
- Izmailov et al. (2018) — *Averaging Weights Leads to Wider Optima and Better Generalization* (SWA)
- Garipov et al. (2018) — *Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs*
- Frankle et al. (2020) — *Linear Mode Connectivity and the Lottery Ticket Hypothesis*
- Wortsman et al. (2022) — *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*
