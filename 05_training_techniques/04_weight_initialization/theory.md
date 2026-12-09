# Weight Initialization — Starting in the Right Place

## The Central Idea

Before the first gradient step, a deep network is just a long chain of random matrix multiplications and nonlinearities. If each layer multiplies the signal's variance by a factor slightly different from 1, after L layers the variance is that factor to the power L — exponentially exploding or vanishing.

**Good initialization chooses the weight variance so that each layer preserves the variance of both activations (forward) and gradients (backward).**

---

## 1. Why Not Zeros?

If every weight in a layer is identical, every neuron computes the same output and receives the same gradient. They stay identical forever — the layer effectively has one neuron. Random initialization **breaks symmetry**.

But "random" alone is not enough: the *scale* matters, as `analyze_forward_pass()` shows for `random_normal_init` with a fixed small std — activations shrink toward zero layer after layer.

---

## 2. Variance Propagation

Consider one linear layer `y = W x` with `n_in` inputs. Assume weights and inputs are independent, zero-mean, and i.i.d. Then for each output:

```
Var(y_j) = Σ_i Var(W_ji x_i) = n_in · Var(W) · Var(x)
```

To keep `Var(y) = Var(x)` we need:

```
Var(W) = 1 / n_in
```

By the same argument on the backward pass (gradients flow through Wᵀ, summing over `n_out` terms):

```
Var(W) = 1 / n_out
```

---

## 3. Xavier / Glorot Initialization

You can't satisfy both conditions when `n_in ≠ n_out`, so Glorot & Bengio (2010) compromise with the harmonic mean:

```
Var(W) = 2 / (n_in + n_out)

Normal:   W ~ N(0, 2/(n_in + n_out))
Uniform:  W ~ U(-a, a),  a = √(6/(n_in + n_out))
```

(A uniform distribution on [-a, a] has variance a²/3, which gives the √6.)

The derivation assumes activations are linear around zero — appropriate for **tanh** and sigmoid-like functions, not for ReLU.

---

## 4. He / Kaiming Initialization

ReLU zeros out half its inputs. For a zero-mean symmetric pre-activation z, `E[ReLU(z)²] = ½ Var(z)`, so each ReLU layer **halves** the variance. He et al. (2015) compensate with a factor of 2:

```
Var(W) = 2 / n_in

Normal:   W ~ N(0, 2/n_in)
Uniform:  W ~ U(-a, a),  a = √(6/n_in)
```

This is what made very deep ReLU networks (30+ layers) trainable from scratch without BatchNorm. It is PyTorch's default for conv and linear layers paired with ReLU.

---

## 5. LeCun Initialization

```
Var(W) = 1 / n_in
```

The original fan-in rule (LeCun et al., 1998). It is the required initialization for **SELU** activations, whose self-normalizing property assumes exactly this variance.

---

## 6. Orthogonal Initialization

Initialize W as a (scaled) orthogonal matrix, obtained from the QR or SVD decomposition of a Gaussian matrix. Orthogonal matrices preserve vector norms exactly: `‖Wx‖ = ‖x‖`. All singular values equal 1, so products of many such matrices neither explode nor vanish — **dynamical isometry** (Saxe et al., 2014). Especially valuable for RNNs, where the same matrix is applied at every timestep.

---

## 7. LSUV — Data-Driven Initialization

Layer-Sequential Unit-Variance (Mishkin & Matas, 2016) skips the analytical derivation and measures:

```
1. Start from an orthogonal initialization
2. For each layer, in order:
     forward a real batch through the previous layers
     repeat:
         measure std of this layer's output
         W ← W · target_std / std
     until |std - target_std| < tol
```

This automatically accounts for whatever activation function, architecture quirk, or input statistics the analytical formulas miss.

---

## 8. Summary

| Method | Var(W) | Best with |
|--------|--------|-----------|
| Xavier / Glorot | 2/(n_in + n_out) | tanh, sigmoid |
| He / Kaiming | 2/n_in | ReLU, Leaky ReLU (with adjusted gain) |
| LeCun | 1/n_in | SELU, linear |
| Orthogonal | singular values = 1 (× gain) | RNNs, very deep nets |
| LSUV | measured | anything |

Normalization layers (BatchNorm, LayerNorm) and residual connections make networks much less sensitive to initialization — but not immune, especially at the start of training.

---

## 9. Connection to the Code

| Component | What it shows |
|-----------|---------------|
| `zeros_init`, `random_*_init` | Failure modes: symmetry, vanishing signal |
| `xavier_*`, `he_*`, `lecun_normal_init` | The variance formulas above |
| `orthogonal_init` | QR-based construction with a gain |
| `analyze_forward_pass()` | Activation std through 20 layers of depth for each scheme |
| `demo_initialization()` | Side-by-side comparison table |
| `lsuv_init()` | Iterative per-layer rescaling on real data |

---

## Key Papers

- LeCun, Bottou, Orr & Müller (1998) — *Efficient BackProp*
- Glorot & Bengio (2010) — *Understanding the difficulty of training deep feedforward neural networks*
- He, Zhang, Ren & Sun (2015) — *Delving Deep into Rectifiers*
- Saxe, McClelland & Ganguli (2014) — *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks*
- Mishkin & Matas (2016) — *All you need is a good init*
- Klambauer et al. (2017) — *Self-Normalizing Neural Networks* (SELU)
