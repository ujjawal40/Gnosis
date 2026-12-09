# Flash Attention — Exact Attention Without the N² Memory

## The Problem

Standard attention:

```
S = QKᵀ / √d          (N × N)
P = softmax(S)        (N × N)
O = PV                (N × d)
```

The N×N matrices S and P are written to and read from HBM. For N = 8192, d = 128, FP32, one head:

```
S alone = 8192² × 4 bytes = 256 MB  (P is another 256 MB)
```

Attention is **memory-bound**: the GPU spends its time moving S and P, not doing math. Memory grows as O(N²), which caps context length.

**FlashAttention's insight:** never materialize S or P in HBM. Compute attention tile by tile in fast on-chip SRAM, using an **online softmax** that can be updated block by block.

---

## 1. Online Softmax

Safe softmax needs the row max `m` and normalizer `ℓ`:

```
softmax(x)_i = exp(x_i − m) / ℓ,   m = max_j x_j,   ℓ = Σ_j exp(x_j − m)
```

That seems to require seeing the whole row first. But (m, ℓ) can be **updated incrementally** (Milakov & Gimelshein, 2018):

```
Given a new block with max m_b and sum ℓ_b:
m_new = max(m, m_b)
ℓ_new = exp(m − m_new)·ℓ + exp(m_b − m_new)·ℓ_b
```

The rescaling factor `exp(m_old − m_new)` corrects earlier partial sums whenever a larger max shows up.

→ `softmax_online`, `online_softmax_block`

---

## 2. Flash Attention v1 (Dao et al., 2022)

Split Q into blocks of size B_r and K, V into blocks of size B_c. For each query block, keep running statistics:

```
O_i ← 0,  ℓ_i ← 0,  m_i ← −∞
for each K/V block j:
    S_ij  = Q_i K_jᵀ / √d                    (B_r × B_c, in SRAM)
    m̃     = rowmax(S_ij)
    P̃     = exp(S_ij − m̃)
    ℓ̃     = rowsum(P̃)
    m_new = max(m_i, m̃)
    ℓ_new = exp(m_i − m_new)·ℓ_i + exp(m̃ − m_new)·ℓ̃
    O_i   = [ℓ_i·exp(m_i − m_new)·O_i + exp(m̃ − m_new)·P̃ V_j] / ℓ_new
    m_i, ℓ_i = m_new, ℓ_new
```

The result is **exactly** equal to standard attention (not an approximation) up to floating-point rounding.

**Backward pass:** store only O and the log-sum-exp `L = m + log ℓ` per row (O(N)), then **recompute** S and P tile by tile in the backward pass. Extra FLOPs are cheaper than the HBM traffic they save.

→ `flash_attention_v1`

---

## 3. Flash Attention v2 (Dao, 2023)

Same math, better parallelism:

1. **Swap loops:** outer loop over Q blocks, inner over K/V. Each thread block owns one Q block, so there's no write contention on O.
2. **Delay normalization:** keep O unnormalized and divide by ℓ once at the end, which saves non-matmul FLOPs (those run ~16x slower than tensor-core matmuls).
3. **Parallelize over sequence length** as well as batch and heads, which helps long sequences with small batches.

Result: roughly 2x faster than v1, reaching 50–73% of A100 peak FLOPS.

→ `flash_attention_v2`

---

## 4. IO Complexity

Let M be the SRAM size.

```
Standard attention HBM accesses:  Θ(N·d + N²)
FlashAttention HBM accesses:      Θ(N²·d² / M)
```

For d = 128 and M ≈ 100–200 KB, d²/M is well below 1, so FlashAttention reads and writes far less. The paper also proves that no exact attention algorithm can do asymptotically better for all M in [d, N·d].

Memory: **O(N)** extra (for m, ℓ) instead of O(N²).

→ `memory_comparison`, `io_complexity_analysis`

---

## 5. Intuition

Standard attention is like writing every intermediate result of a long calculation on paper in another room, then walking back to read it. FlashAttention keeps a small scratchpad at the desk (SRAM), processes one chunk at a time, and keeps a running tally. The online softmax is the trick that lets the tally stay correct even though you never see the whole row at once.

---

## Connection to the Code

- `implementation.py` implements standard attention, online softmax, Flash v1 and v2 in NumPy, checks they agree to ~1e-15, and tabulates memory and IO.
- `model.py` has a tiled PyTorch version and `F.scaled_dot_product_attention`, which dispatches to fused flash kernels on supported GPUs.
- `train.py` benchmarks time and peak memory across sequence lengths.

## Key References

- Dao, Fu, Ermon, Rudra, Ré (2022) — *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*
- Dao (2023) — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*
- Shah et al. (2024) — *FlashAttention-3* (Hopper asynchrony and FP8)
- Milakov & Gimelshein (2018) — *Online normalizer calculation for softmax*
- Rabe & Staats (2021) — *Self-attention Does Not Need O(n²) Memory*
