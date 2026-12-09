# Mixture of Experts — Conditional Computation

## The Problem

In a dense network, every parameter is used for every input. Doubling the parameters doubles the compute per token. But not every input needs every parameter: a question about chemistry and one about poetry plausibly need different knowledge.

**Mixture of Experts (MoE)** decouples parameter count from compute: many expert sub-networks, but each input activates only a few.

## The Architecture

```
y = Σ_{i ∈ TopK(g(x))} g_i(x) · E_i(x)
```

- **Experts** E_1 … E_n: independent feed-forward networks.
- **Router** (gate): g(x) = softmax(W_g x), a learned distribution over experts.
- **Top-k selection:** keep only the k highest-scoring experts (k = 1 or 2 typically), renormalize their weights, and skip the rest.

With n = 64 experts and k = 2, the layer has 64× the parameters of one FFN but only ~2× the compute.

## The Load Balancing Problem

Left alone, routers collapse: a few experts get slightly better early, receive more tokens, get even better, and the rest starve. You end up with a dense model wasting most of its parameters.

**Auxiliary load-balancing loss** (Switch Transformer form):

```
L_balance = n · Σ_i f_i · P_i
```

- f_i: fraction of tokens routed to expert i
- P_i: mean router probability for expert i

This is minimized when both are uniform (1/n). It is added to the task loss with a small coefficient (~0.01).

Other tools: **noisy top-k gating** (add noise to logits before top-k to encourage exploration) and **capacity factors** (cap the tokens per expert; overflow tokens are dropped or passed through the residual).

## Why Top-k Is Tricky to Train

Top-k selection is not differentiable with respect to *which* experts get picked. Gradients flow only through the gate weights g_i of the selected experts. The router learns because increasing g_i for a helpful expert lowers the loss. This is a biased but workable signal.

## Connection to the Code

- `Expert`: a two-layer FFN.
- `TopKRouter`: softmax gating, top-k selection, and renormalization of the selected weights.
- `MoELayer`: dispatches each input to its k experts, combines the outputs, and tracks per-expert load.
- `load_balancing_loss`: the auxiliary loss above.
- `demo()` shows routing decisions and how load distributes across experts.

## In Practice

- Used in Switch Transformer, GLaM, Mixtral 8x7B, DeepSeek-MoE, and (reportedly) several frontier LLMs.
- In distributed training, experts live on different devices (**expert parallelism**). The all-to-all token routing becomes the communication bottleneck (see Module 09).

## References
- Jacobs et al. (1991) "Adaptive Mixtures of Local Experts"
- Shazeer et al. (2017) "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"
- Fedus, Zoph & Shazeer (2022) "Switch Transformers"
- Jiang et al. (2024) "Mixtral of Experts"
