# Mixed Precision — Doing More With Fewer Bits

## The Problem

FP32 training is safe but slow. Tensor cores run FP16/BF16 matmuls 8–16x faster than FP32, and half-precision halves memory traffic and activation memory. But naively switching to FP16 breaks training: small gradients round to zero and large values overflow to infinity.

**Mixed precision:** compute in low precision where it's safe, keep high precision where it matters.

---

## 1. IEEE 754 Floating Point

```
value = (−1)^sign × 1.mantissa × 2^(exponent − bias)
```

| Format | Sign | Exponent | Mantissa | Max | Min normal | Machine ε |
|--------|------|----------|----------|-----|------------|-----------|
| FP32 | 1 | 8 | 23 | 3.4e38 | 1.2e-38 | 1.2e-7 |
| FP16 | 1 | 5 | 10 | 65504 | 6.1e-5 | 9.8e-4 |
| BF16 | 1 | 8 | 7 | 3.4e38 | 1.2e-38 | 7.8e-3 |

- **Exponent bits → range.** BF16 has the same range as FP32.
- **Mantissa bits → precision.** FP16 has ~3 decimal digits, BF16 ~2.
- **Subnormals** extend FP16 down to ~6e-8, with lost precision.

→ `float_to_bits`, `analyze_format`, `compare_formats`

---

## 2. Where FP16 Breaks

**Underflow:** gradients are often 1e-6 to 1e-10. Anything below ~6e-8 becomes 0 in FP16, so those parameters stop learning.

**Overflow:** activations or losses above 65504 become `inf`, then `nan` spreads everywhere.

**Swamping:** adding a small update to a large weight, `w + Δw` where `Δw < ε·w`, leaves w unchanged. With FP16 ε ≈ 1e-3, an update of 1e-4 to a weight of 1.0 vanishes.

→ `analyze_underflow`, `analyze_overflow`

---

## 3. The Mixed Precision Recipe (Micikevicius et al., 2018)

1. **FP32 master weights.** The optimizer updates an FP32 copy, which fixes swamping.
2. **FP16 compute.** Forward and backward use FP16 copies of weights and activations.
3. **Loss scaling.** Multiply the loss by S before backward, then divide gradients by S before the update.

```
loss_scaled = S × loss
grads_fp16  = ∇(loss_scaled) = S × ∇loss     ← shifted into representable range
grads_fp32  = grads_fp16 / S
```

By the chain rule, every gradient is scaled by S, which moves tiny values out of the underflow zone.

---

## 4. Dynamic Loss Scaling

Picking S by hand is fragile. The dynamic version:

```
if any gradient is inf/nan:
    skip this step, S ← S / 2       (backoff)
else:
    apply update
    if N consecutive good steps: S ← S × 2   (growth)
```

S stays close to the largest value that doesn't overflow. This is exactly what `torch.amp.GradScaler` does (defaults: init 2¹⁶, growth every 2000 steps).

→ `DynamicLossScaler`, `simulate_training_with_scaling`

---

## 5. FP32 Accumulation

A dot product of length K summed in FP16 accumulates rounding error of roughly O(K·ε). Tensor cores multiply in FP16/BF16 but **accumulate in FP32**, which keeps results close to full precision.

```
C_fp32 = Σ_k  fp16(A_ik) × fp16(B_kj)     (products exact, sum in FP32)
```

Operations that need FP32 anyway: softmax, layer norm statistics, loss computation, and large reductions. `autocast` keeps these in FP32 automatically.

→ `mixed_precision_matmul`, `benchmark_matmul_precision`

---

## 6. BF16 vs FP16

| | FP16 | BF16 |
|---|---|---|
| Range | Small, needs loss scaling | Same as FP32, no scaling needed |
| Precision | Better (10 mantissa bits) | Worse (7 mantissa bits) |
| Hardware | Volta+ | Ampere+, TPUs |
| Typical use | Older GPUs, inference | Modern LLM training default |

BF16 trades precision for range. Neural networks tolerate noise well but not overflow, so BF16 usually wins for training. FP8 (Hopper) pushes further, with per-tensor scaling factors.

→ `range_precision_comparison`, `precision_at_different_magnitudes`

---

## Connection to the Code

- `implementation.py` encodes floats bit by bit, simulates underflow and overflow, implements dynamic loss scaling, and compares accumulation strategies.
- `model.py` has manual FP16 with master weights, `autocast` + `GradScaler`, and BF16 trainers, plus a per-layer range analyzer.
- `train.py` trains the same CNN in each mode and compares accuracy, speed and memory.

## Key References

- Micikevicius et al. (2018) — *Mixed Precision Training*
- Kalamkar et al. (2019) — *A Study of BFLOAT16 for Deep Learning Training*
- Micikevicius et al. (2022) — *FP8 Formats for Deep Learning*
- Goldberg (1991) — *What Every Computer Scientist Should Know About Floating-Point Arithmetic*
- PyTorch docs: *Automatic Mixed Precision* (`torch.amp`)
