# Gradient Clipping & Accumulation

## The Central Idea

Gradient descent assumes the gradient is a reliable local guide. Sometimes it isn't: one bad batch, a steep cliff in the loss surface, or a long chain of recurrent multiplications produces a gradient hundreds of times larger than usual. A single such step can throw the parameters somewhere training never recovers from.

**Gradient clipping caps the size of the update** without changing its direction (or only slightly). **Gradient accumulation** solves a different problem — fitting a large effective batch into limited memory — and is covered at the end.

---

## 1. Why Gradients Explode

In an RNN, the gradient with respect to an early hidden state contains a product of Jacobians:

```
∂h_T / ∂h_t = Π_{k=t+1}^{T} ∂h_k / ∂h_{k-1} ≈ Π W_hᵀ · diag(σ'(·))
```

If the largest singular value of W is above 1, this product grows exponentially with T − t. Pascanu et al. (2013) showed this creates **cliffs**: regions where the loss changes extremely sharply, so the gradient is enormous. A standard step from the edge of a cliff jumps far past the region where the local approximation held.

Deep feed-forward networks, Transformers without warmup, and GANs show the same failure mode.

---

## 2. Clip by Global Norm

Treat all gradients as one long vector and rescale it if its norm is too large:

```
‖g‖ = √( Σ_layers Σ_i g_i² )

if ‖g‖ > c:
    g ← g · c / ‖g‖
```

**Properties:**
- Direction is preserved exactly; only the step length is capped.
- Relative magnitudes between layers are preserved.
- In normal training (‖g‖ < c) it does nothing.

This is `clip_grad_norm` here and `torch.nn.utils.clip_grad_norm_` in PyTorch. It is standard in RNN and Transformer training, typically with c = 1.0. Logging the pre-clipping norm is a cheap, valuable training-health signal.

---

## 3. Clip by Value

Clamp each element independently:

```
g_i ← clip(g_i, -c, c)
```

Simpler, but it **changes the gradient direction**: large components get truncated while small ones pass through. It's useful as a crude safety net, but global-norm clipping is generally preferred.

---

## 4. Adaptive Gradient Clipping (AGC)

A fixed threshold c ignores scale: a gradient of norm 1 is tiny for a weight matrix of norm 100 and huge for one of norm 0.01. AGC (Brock et al., 2021) clips relative to the parameter's own norm:

```
if ‖g‖ / max(‖W‖, ε) > λ:
    g ← g · λ · max(‖W‖, ε) / ‖g‖
```

The bound is on `‖ΔW‖ / ‖W‖` — how much a single step can change the weights in **relative** terms. The ε floor stops zero-initialized parameters from being frozen. AGC let NFNets train at large batch sizes **without batch normalization**, which had previously provided this stability implicitly. The paper applies AGC unit-wise (per row); the implementation here applies it per parameter tensor for clarity.

---

## 5. Gradient Accumulation

**Problem:** the batch size you want (for stable statistics, or to match a paper's recipe) doesn't fit in GPU memory.

**Solution:** run k smaller micro-batches, sum their gradients, and step once:

```
for each micro-batch j = 1..k:
    g_acc += ∇ L_j / k
optimizer.step(g_acc)
g_acc = 0
```

Because the loss is an average over examples, the accumulated gradient equals the large-batch gradient exactly:

```
effective_batch = micro_batch × k
```

**Caveats:**
- Divide each micro-batch loss by k (or average at the end) to keep the scale right.
- **BatchNorm** still sees only micro-batch statistics — accumulation doesn't fix that.
- Clip **after** accumulating, on the full gradient, not per micro-batch.

---

## 6. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| `clip_grad_norm` | Global L2 norm and rescaling |
| `clip_grad_value` | Element-wise clamp |
| `adaptive_gradient_clipping` | Ratio-based clipping relative to the weight norm |
| `GradientAccumulator` | `add` / `should_step` / averaging over k micro-batches |
| `demo_gradient_clipping()` | Effect of each method on synthetic exploding gradients |

`model.py` and `train.py` show the same techniques on a deep MLP on Fashion-MNIST, with gradient-norm tracking.

---

## Key Papers

- Bengio, Simard & Frasconi (1994) — *Learning Long-Term Dependencies with Gradient Descent is Difficult*
- Mikolov (2012) — *Statistical Language Models Based on Neural Networks* (introduces clipping)
- Pascanu, Mikolov & Bengio (2013) — *On the difficulty of training recurrent neural networks*
- Zhang, He, Sra & Jadbabaie (2020) — *Why Gradient Clipping Accelerates Training*
- Brock, De, Smith & Simonyan (2021) — *High-Performance Large-Scale Image Recognition Without Normalization* (AGC)
