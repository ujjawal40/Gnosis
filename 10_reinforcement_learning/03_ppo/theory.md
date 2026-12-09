# Proximal Policy Optimization (PPO)

## The Problem With Vanilla Policy Gradients

Policy gradients are **on-policy**: each batch of data is valid only for the policy that collected it. Two failure modes follow:
1. **Sample inefficiency:** you take one gradient step and then throw the data away
2. **Destructive updates:** a step that is too large moves the policy somewhere bad, and the next batch is collected by that bad policy, so it may never recover

We want to take **several** gradient steps on the same batch **without** moving too far from the policy that collected it.

---

## Importance Sampling

To reuse data from π_old while optimizing π_θ, reweight by the probability ratio:
```
r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)

L^CPI(θ) = E_t[ r_t(θ) Â_t ]
```
At θ = θ_old the ratio is 1, and this has the same gradient as the vanilla objective. But nothing stops r_t from growing very large.

**TRPO** (Schulman 2015) constrains KL(π_old || π_θ) ≤ δ, which requires second-order optimization (conjugate gradient, line search). PPO gets most of the benefit with first-order methods alone.

---

## The Clipped Surrogate Objective

```
L^CLIP(θ) = E_t[ min( r_t Â_t,  clip(r_t, 1−ε, 1+ε) Â_t ) ]
```

How the min plays out:

| Advantage | Ratio | Effect |
|---|---|---|
| Â > 0 (good action) | r > 1+ε | Clipped: no extra reward for raising the probability further |
| Â > 0 | r < 1−ε | Unclipped: still pushes the probability up |
| Â < 0 (bad action) | r < 1−ε | Clipped: no extra reward for lowering the probability further |
| Â < 0 | r > 1+ε | Unclipped: full penalty applies |

The min makes this a **pessimistic lower bound**. It never rewards moving outside the trust region, but it always corrects moves in the wrong direction. A typical value is ε = 0.2.

---

## Value Function Clipping

The critic gets the same treatment:
```
V_clip = V_old + clip(V_θ − V_old, −ε, ε)
L^VF   = max( (V_θ − V_targ)²,  (V_clip − V_targ)² )
```

---

## The Full Loss

```
L(θ) = −L^CLIP + c_1 L^VF − c_2 H[π_θ]
```
Typical values are c_1 = 0.5 and c_2 = 0.01.

### The Algorithm

```
for iteration = 1, 2, ...:
    collect T steps with π_old
    compute advantages Â with GAE(γ, λ); normalize them
    for epoch = 1..K:                      # K ≈ 3–10
        for minibatch in shuffle(data):
            gradient step on L(θ), clip grad norm
    π_old ← π_θ
```

---

## Diagnostics: Is Training Healthy?

| Metric | Formula | Healthy range | If wrong |
|---|---|---|---|
| Approx KL | E[log π_old − log π_θ] | < 0.02 | Too many epochs or LR too high |
| Clip fraction | fraction of samples with \|r−1\| > ε | 0.1–0.3 | Near 0 means updates are too timid |
| Entropy | H[π] | decreases slowly | Collapses early means premature convergence |
| Explained variance | 1 − Var(R − V)/Var(R) | → 1 | ≤ 0 means the critic is useless |

---

## Why PPO Won

It is simple (a few lines changed from A2C), first-order, robust to hyperparameters, and works on both discrete and continuous control. It was the default algorithm at OpenAI, and it is the RL step in **RLHF** for language models (InstructGPT, ChatGPT).

---

## In the Code

| Concept | Location |
|---|---|
| Clipped objective | `implementation.py`: `clipped_surrogate_objective` |
| Value clipping | `clipped_value_loss` |
| GAE | `compute_gae` |
| Full algorithm | `PPOAgent`, `collect_trajectory` |
| Diagnostics | `ppo_diagnostics`; `model.py`: `PPODiagnostics` |

---

## Key Papers

- Kakade & Langford (2002) — *Approximately Optimal Approximate RL* (conservative policy iteration)
- Schulman et al. (2015) — *Trust Region Policy Optimization*
- Schulman et al. (2017) — *Proximal Policy Optimization Algorithms*
- Engstrom et al. (2020) — *Implementation Matters in Deep Policy Gradients*
- Huang et al. (2022) — *The 37 Implementation Details of PPO*
