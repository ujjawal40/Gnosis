# Pruning — Finding the Network Inside the Network

## The Problem

Trained networks are heavily over-parameterized: often 80–95% of weights can be removed with little accuracy loss. Pruning removes them to shrink models and, if done right, to speed them up.

## Magnitude Pruning

The simplest criterion: small weights matter least.
```
mask_ij = 1  if |w_ij| ≥ threshold(s)  else 0
w ← w ⊙ mask
```
where threshold(s) is the s-th percentile of |w| for target sparsity s. Pruning can be **local** (per layer) or **global** (one threshold across the whole network, which lets the layers that matter keep more weights).

Why magnitude? A second-order Taylor expansion of the loss (Optimal Brain Damage) says the cost of removing w_i is roughly ½ H_ii w_i². If the Hessian diagonal is roughly constant, that is proportional to w_i².

## Unstructured vs Structured

**Unstructured** pruning zeros individual weights. It reaches high sparsity at little accuracy cost, but the result is an irregular sparse matrix that ordinary dense GPU kernels can't speed up.

**Structured** pruning removes whole neurons, channels or filters, ranked by their L1/L2 norm. The result is a smaller *dense* network that runs faster on any hardware. Accuracy drops more at the same parameter count.

A middle ground: **N:M sparsity** (e.g. 2:4: 2 of every 4 weights are zero), which is accelerated by NVIDIA Ampere tensor cores.

## Iterative Magnitude Pruning (IMP)

Pruning everything at once hurts. Instead, repeat:
```
1. Train
2. Prune p% of the remaining weights (e.g. 20%)
3. Rewind or fine-tune
```
After n rounds the sparsity is 1 − (1 − p)^n.

## The Lottery Ticket Hypothesis

Frankle & Carbin (2019): a dense, randomly initialized network contains a sparse subnetwork (a "winning ticket") that, **reset to its original initialization** and trained in isolation, matches the full network's accuracy.

- Same mask, *new* random initialization → much worse. The initialization matters.
- In larger networks, rewind to early-training weights (iteration k) instead of iteration 0.

This reframes pruning: SGD on a dense network may be a search for a good sparse subnetwork.

## Movement Pruning

For fine-tuning pretrained models, magnitude is a poor signal, because large pretrained weights may be irrelevant to the new task. Movement pruning keeps the weights moving *away from zero*:
```
score_i = −Σ_t w_i · ∂L/∂w_i
```
A positive score means the gradient is pushing the weight to grow in magnitude.

## Connection to the Code

- `magnitude_prune`, `apply_mask`, `compute_sparsity`: unstructured pruning.
- `structured_prune_channels`, `structured_prune_filters`: norm-based structured pruning.
- `IterativeMagnitudePruning`: the train → prune → rewind loop, with lottery-ticket rewinding.
- `movement_score`, `movement_prune`: gradient-based scoring.
- `PrunableMLP`: a masked MLP used by `demo()` to plot accuracy against sparsity.

## References
- LeCun, Denker & Solla (1990) "Optimal Brain Damage"
- Han et al. (2015) "Learning Both Weights and Connections for Efficient Neural Networks"
- Li et al. (2017) "Pruning Filters for Efficient ConvNets"
- Frankle & Carbin (2019) "The Lottery Ticket Hypothesis"
- Sanh, Wolf & Rush (2020) "Movement Pruning"
- Blalock et al. (2020) "What is the State of Neural Network Pruning?"
