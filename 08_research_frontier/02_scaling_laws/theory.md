# Scaling Laws in Practice: Fitting, Allocating, and Emergence

The background (Kaplan vs Chinchilla, and why changing the exponent is what a
breakthrough looks like) is in [`../01_scaling_laws/theory.md`](../01_scaling_laws/theory.md).
This note covers what `implementation.py` actually does: fitting power laws,
reading off a compute-optimal allocation, and how emergent abilities relate
to smooth loss curves.

---

## 1. Fitting a Power Law

### The Model
```
y = a · x^b          (b < 0 for loss curves)
```

### The Trick: Fit a Straight Line in Log Space
```
log y = log a + b · log x
```
A power law is a straight line on a log-log plot. So the fit is ordinary
least squares on `(log x, log y)`:

```
b     = (n Σ log x · log y − Σ log x · Σ log y) / (n Σ (log x)² − (Σ log x)²)
log a = (Σ log y − b Σ log x) / n
```

That closed form is exactly `fit_power_law`. The exponent `b` is the slope of
the line, and it's the number you care about: it says how much loss drops per
order of magnitude of scale.

### Caveats
- **The fit is unweighted in log space.** Small-scale points (cheap runs)
  usually outnumber large-scale ones, so they dominate the slope.
- **Real curves have an irreducible floor.** The full form is
  `L(N) = E + A / N^α`, where `E` is the entropy of the data. A pure power
  law ignores `E`. That works far from the floor but bends the fit as you
  approach it. `implementation.py` uses the pure form because the simulated
  data has no floor.
- **R² is computed in linear space** in the code, so it is dominated by the
  largest losses. It's a sanity check, not a model-selection criterion.

### Extrapolation
`predict_power_law` takes the fitted `(a, b)` and evaluates it at larger `x`.
This is the actual use of scaling laws: run small experiments, then predict
the large run before paying for it. A small error in `b` grows with
distance, so extrapolating one or two orders of magnitude is reasonable;
five is not.

---

## 2. The Three Simulated Laws

The simulators use exponents close to Kaplan et al. (2020):

| Quantity | Law | Exponent in code |
|----------|-----|------------------|
| Parameters N | `L ∝ N^−α_N` | α_N = 0.076 |
| Data D | `L ∝ D^−α_D` | α_D = 0.095 |
| Compute C | `L ∝ C^−α_C` | α_C = 0.050 |

**Intuition for how small these are.** With α = 0.076, halving the loss needs
`2^(1/0.076) ≈ 9,000×` more parameters. Scale is a very expensive lever, which
is why better exponents matter more than bigger budgets.

Gaussian noise is added to each simulated point, so `fit_power_law` has to
recover the exponent from noisy measurements, as it would from real training
runs.

---

## 3. Compute-Optimal Allocation (Chinchilla)

### The Question
Given a fixed compute budget C, how should you split it between model size N
and training tokens D?

### The Constraint
Training a dense transformer costs about
```
C ≈ 6 · N · D       FLOPs
```
(2 FLOPs per parameter per token forward, 4 backward.)

### The Loss Model (Hoffmann et al., 2022)
```
L(N, D) = E + A / N^α + B / D^β
```
with fitted values `A = 406.4, B = 410.7, α = 0.34, β = 0.28, E = 1.69`.

### The Solution
Minimizing `L` subject to `6ND = C` (Lagrange multipliers) gives
```
N_opt = G · (C/6)^(β/(α+β))
D_opt = G⁻¹ · (C/6)^(α/(α+β))
G     = (α A / β B)^(1/(α+β))
```
With α ≈ β, both exponents are about 0.5: **scale parameters and data
equally**. In practice this comes out to roughly 20 tokens per parameter.

### Connection to the Code
`chinchilla_optimal` reproduces the **exponents** `β/(α+β)` and
`α/(α+β)`, which are what determine the allocation rule. It passes `A` and
`B` in as the prefactors directly instead of using `G` and `C/6`, so the
absolute numbers it prints are only proportional to the true optimum. Use it
to see how N and D *scale* with C, not to size a real model.

### Why It Mattered
GPT-3 (175B parameters, 300B tokens) used ~1.7 tokens per parameter. By the
Chinchilla rule, that budget was better spent on a ~70B model trained on
~1.4T tokens. Chinchilla (70B) beat Gopher (280B) at the same compute.

---

## 4. Emergent Abilities

### The Observation
Some downstream tasks (multi-digit arithmetic, some reasoning benchmarks)
sit near chance across many model sizes, then jump sharply past some scale.

### The Simulation
`simulate_emergent_ability` models this as a phase transition:
```
size < threshold:  performance ≈ random (0.1–0.2)
size ≥ threshold:  performance = 0.1 + 0.8 · σ(5 · log10(size / threshold))
```

### The Important Caveat
Loss curves are smooth power laws, so why would abilities be sudden?
Schaeffer et al. (2023) argue that much of the "emergence" comes from the
**metric**. Exact-match accuracy on a k-step task is roughly `p^k`, where
`p` is per-step accuracy. If `p` improves smoothly, `p^k` still looks like a
cliff. With a continuous metric (token edit distance, log-likelihood),
many emergent jumps become smooth.

**Takeaway:** if you think you've found emergence, re-plot with a continuous
metric before you believe it.

---

## Key Papers
- Kaplan et al. (2020), *Scaling Laws for Neural Language Models*
- Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* (Chinchilla)
- Wei et al. (2022), *Emergent Abilities of Large Language Models*
- Schaeffer, Miranda & Koyejo (2023), *Are Emergent Abilities of Large Language Models a Mirage?*
- Hestness et al. (2017), *Deep Learning Scaling is Predictable, Empirically*
