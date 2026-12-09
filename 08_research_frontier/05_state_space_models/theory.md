# State Space Models: Recurrence That Trains Like a Transformer

## Motivation

Attention costs O(L²) in sequence length. RNNs cost O(L) but train
sequentially and forget over long ranges. State space models (SSMs) aim for
the best of both:
- **linear time** in L,
- **parallel training** (no step-by-step backprop through time),
- **long memory**, through careful initialization.

S4 (2022) showed this works on long-range benchmarks. Mamba (2023) made the
parameters input-dependent and became competitive with transformers on
language.

---

## 1. The Linear State Space Model

### Continuous Time
```
h'(t) = A h(t) + B x(t)
y(t)  = C h(t) + D x(t)
```
`h ∈ ℝᴺ` is a hidden state that compresses the input history. A, B, C, D are
matrices (D acts as a skip connection).

### Discrete Time
After discretizing with step size Δ (Section 3):
```
h_t = Ā h_{t−1} + B̄ x_t
y_t = C h_t + D x_t
```
This is an RNN **with no nonlinearity in the recurrence**. That linearity is
what makes the next two tricks possible.

`sequential_scan` in `implementation.py` is this loop, written out directly.

---

## 2. Two Ways to Compute It in Parallel

### (a) Convolution (for time-invariant SSMs)
Unroll the recurrence (with h_{−1} = 0):
```
y_t = Σ_{k=0}^{t} C Āᵏ B̄ · x_{t−k}
```
That's a 1D convolution with kernel `K = (CB̄, CĀB̄, CĀ²B̄, …)`. Compute K once,
then apply it with an FFT in O(L log L). This only works when Ā, B̄, C don't
change over time.

### (b) Parallel Associative Scan
Write the recurrence as `h_t = a_t h_{t−1} + b_t` and pair up the steps:
```
(a_i, b_i) ⊕ (a_j, b_j) = (a_j · a_i,  a_j · b_i + b_j)
```
Composing two steps gives another step of the same form, and ⊕ is
**associative**. So the Blelloch prefix scan (up-sweep, then down-sweep)
computes every h_t in O(L) work and O(log L) parallel depth. This works even
when a_t and b_t change at every step, which is exactly what Mamba needs.

`parallel_scan_1d` implements this, and `demo_parallel_scan` checks it
against the sequential loop. It's the same algorithm as the GPU prefix scan
in `09_gpu_systems/02_custom_kernels`.

---

## 3. S4: Making Long Memory Work

### Problem
A randomly initialized A gives a recurrence whose memory decays
exponentially, so long-range information is lost. That's the same problem
vanilla RNNs have.

### HiPPO Initialization
HiPPO (Gu et al., 2020) asks: what A makes h(t) the **optimal online
compression** of the whole input history? With Legendre polynomials and a
uniform weighting over the past (LegS), the answer is

```
A_nk = −√(2n+1) · √(2k+1)    if n > k
     = −(n+1)                 if n = k
     = 0                      if n < k
```
h(t) then holds the coefficients of the best polynomial fit to x(0..t).
`hippo_matrix(N)` builds this matrix.

### Discretization: Zero-Order Hold
Assume x is constant over each step of length Δ, then solve the ODE exactly:
```
Ā = exp(Δ A)
B̄ = A⁻¹ (exp(ΔA) − I) B
```
`discretize_zoh` computes the matrix exponential with a truncated Taylor
series.

**Δ acts as a timescale.** A small Δ keeps state slowly (long memory); a
large Δ resets it quickly. Δ is learnable.

### Diagonalization
If A = diag(λ₁ … λ_N), everything is per-dimension and cheap:
```
Ā_n = exp(Δ λ_n)
B̄_n = (exp(Δ λ_n) − 1) / λ_n · B_n
```
That's `discretize_diagonal`. HiPPO itself is not stably diagonalizable, so
S4 uses a "normal plus low-rank" decomposition. Later work (S4D, DSS) showed
a diagonal A with HiPPO-like eigenvalues works almost as well. The code's
`S4Layer` follows the diagonal approach.

**Stability:** Re(λ) < 0 means |Ā| < 1, so the state can't blow up.

---

## 4. Mamba: Selective State Spaces

### The Limitation of S4
S4 is **linear time-invariant (LTI)**: the same Ā, B̄, C apply at every step,
whatever the input. It can't decide "this token matters, remember it; this
one is filler, skip it." Tasks like selective copying and associative recall
expose this.

### The Fix: Make Parameters Depend on the Input
```
B_t = Linear_B(x_t)
C_t = Linear_C(x_t)
Δ_t = softplus(Linear_Δ(x_t))
```
- **Large Δ_t:** exp(Δ_t A) → 0, so the state resets and focuses on x_t
  (attend to this token).
- **Small Δ_t:** exp(Δ_t A) → I, so the state is kept and x_t is mostly
  ignored (skip this token).

Δ_t acts as an input-controlled gate, much like the forget gate in an LSTM.
This is the connection between SSMs and gated RNNs.

### The Cost
No longer LTI, so the convolution trick no longer applies. Mamba uses the
**parallel scan** (Section 2b) with a hardware-aware kernel that keeps h in
on-chip SRAM. That's the same IO-awareness idea as FlashAttention
(`09_gpu_systems/03_flash_attention`).

### The Mamba Block
```
x ──► Linear ──► Conv1D ──► SiLU ──► Selective SSM ──┐
  └─► Linear ──────────────► SiLU ───────────────────⊙──► Linear ──► out
```
Short causal convolution for local context, SSM for long context,
multiplicative gating, then project back.

### Connection to the Code
- `SelectiveSSM`: A is fixed (`A = −exp(A_log)`, negative for stability), and
  B_t, C_t, Δ_t are linear in x. It uses a simplified Euler-style
  `B̄ = Δ_t · B_t` instead of full ZOH, as the Mamba paper does in practice.
  In the real model A_log is learned too; here it's fixed for clarity.
- `MambaBlock`: the two-branch structure above.
- The loops are sequential for readability. The parallel version is in
  `parallel_scan_1d`.

---

## 5. Complexity

| | Time | Memory (training) | Inference per token |
|--|------|-------------------|---------------------|
| Attention | O(L² d) | O(L²) without FlashAttention | O(L) (KV cache grows) |
| SSM | O(L N d) | O(L N d) | **O(1)** (fixed-size state) |

N (state size) is usually 16–64, so SSMs win in compute almost immediately.
Constant-cost inference is the practical selling point for long generation.

### What Attention Still Does Better
A fixed-size state is lossy compression. Tasks that require **exact
retrieval** of an arbitrary earlier token (copying long strings, recall from
long contexts) favor attention, which keeps every token. That's why many
current models are **hybrids** that interleave SSM and attention layers
(Jamba, Zamba, Samba).

---

## Key Papers
- Gu et al. (2020), *HiPPO: Recurrent Memory with Optimal Polynomial Projections*
- Gu, Goel & Ré (2022), *Efficiently Modeling Long Sequences with Structured State Spaces* (S4)
- Gupta et al. (2022), *Diagonal State Spaces are as Effective as Structured State Spaces* (DSS)
- Gu et al. (2022), *On the Parameterization and Initialization of Diagonal State Space Models* (S4D)
- Smith, Warrington & Linderman (2023), *Simplified State Space Layers for Sequence Modeling* (S5, parallel scan)
- Gu & Dao (2023), *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- Dao & Gu (2024), *Transformers are SSMs* (Mamba-2, state space duality)
- Blelloch (1990), *Prefix Sums and Their Applications*
