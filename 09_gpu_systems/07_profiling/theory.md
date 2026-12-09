# Profiling — Measure Before You Optimize

## The Problem

"My training is slow" has dozens of possible causes: memory-bound kernels, launch overhead, data loading, communication, Python overhead, synchronization. Optimizing the wrong one wastes days. Profiling plus simple performance models tells you **what the bottleneck is** and **how much speedup is even possible**.

---

## 1. The Roofline Model

```
Arithmetic Intensity  I = FLOPs / Bytes moved (DRAM)
Attainable performance P = min(π, β · I)
Ridge point           I* = π / β
```

with π the peak compute (FLOP/s) and β the peak bandwidth (B/s).

| GPU | FP16 tensor (dense) | HBM BW | Ridge (FLOP/B) |
|-----|---------------------|--------|----------------|
| V100 | 125 TF | 0.9 TB/s | ~139 |
| A100 | 312 TF | 2.0 TB/s | ~156 |
| H100 SXM | ~990 TF | 3.35 TB/s | ~295 |

If I < I*, the kernel is **memory-bound**: speed it up by moving fewer bytes (fusion, lower precision, better reuse). If I > I*, it's **compute-bound**: use tensor cores and better tiling. Each GPU generation raises the ridge point, so more operations become memory-bound over time.

→ `GPUSpec`, `RooflineModel`

---

## 2. Arithmetic Intensity of Common Ops

With b bytes per element:

```
Matmul (M×K)(K×N):   FLOPs = 2MKN,   Bytes = b(MK + KN + MN)
                     square N: I = 2N³ / (3bN²) = 2N / (3b)
Elementwise (n):     FLOPs ≈ n,      Bytes = 2bn  →  I ≈ 1/(2b)
LayerNorm (n×d):     FLOPs ≈ 5–8nd,  Bytes ≈ 2bnd →  I = O(1)
Softmax (n×d):       FLOPs ≈ 5nd,    Bytes ≈ 2bnd →  I = O(1)
Attention (naive):   dominated by reading and writing N×N scores
```

Matmul intensity grows with size. Everything else stays constant and tiny, which is why fusion helps them so much.

→ `ArithmeticIntensityCalculator`

---

## 3. Amdahl's Law

If a fraction p of runtime is sped up by a factor s:

```
Speedup = 1 / ((1 − p) + p / s)
Max speedup (s → ∞) = 1 / (1 − p)
```

If data loading takes 10% of a step, no amount of GPU optimization gives more than 10x. **Profile the whole step**, not just the model.

→ `AmdahlsLaw`

---

## 4. Communication vs Computation

For data parallelism, the gradient all-reduce (≈ 2·Ψ·b bytes per GPU) must finish within the backward pass to be hidden:

```
T_comm ≈ 2 · (N−1)/N · Ψ·b / β_link
T_step ≈ T_fwd + max(T_bwd, T_comm)   (with perfect overlap)
Scaling efficiency = T_compute / T_step
```

When T_comm > T_bwd, adding GPUs stops helping. The fixes are larger per-GPU batches, gradient compression, or faster interconnects (NVLink ~600–900 GB/s vs InfiniBand ~25–50 GB/s per link).

→ `InterconnectSpec`, `CommunicationBottleneck`

---

## 5. Performance Modeling a Transformer

Training FLOPs for a decoder with Ψ parameters over D tokens:

```
C ≈ 6 · Ψ · D    (2 forward + 4 backward per parameter per token)
+ attention: 12 · L · s · h per token (forward + backward)
```

**Model FLOPs Utilization (MFU):**

```
MFU = (6Ψ · tokens/sec) / peak_FLOPS
```

Well-tuned LLM training reaches 40–60% MFU. If yours is at 10%, profile to find where the time goes.

→ `TransformerConfig`, `PerformanceModeler`

---

## 6. Practical Profiling Workflow

1. **Wall-clock the step**, broken down into data, forward, backward and optimizer. Remember that CUDA is asynchronous: call `torch.cuda.synchronize()` before reading timers.
2. **`torch.profiler`**: per-operator CPU and CUDA time, kernel launches, memory. Export a Chrome trace and look for **gaps** (GPU idle means CPU-bound or a synchronization stall).
3. **Classify the top kernels** on the roofline. Fuse memory-bound chains (`torch.compile`), use FlashAttention, switch to BF16.
4. **Nsight Systems / Nsight Compute** for kernel-level detail: achieved bandwidth, occupancy, stall reasons.
5. Re-measure. Optimize one thing at a time.

---

## Connection to the Code

- `implementation.py` builds roofline, intensity, Amdahl, communication and transformer cost models from first principles.
- `model.py` wraps `torch.profiler` and adds FLOP counting, per-layer memory timelines and bottleneck classification.
- `train.py` profiles a small transformer: per-op breakdown, forward vs backward, eager vs `torch.compile`.

## Key References

- Williams, Waterman, Patterson (2009) — *Roofline: An Insightful Visual Performance Model*
- Amdahl (1967) — *Validity of the single processor approach to achieving large scale computing capabilities*
- Kaplan et al. (2020) — *Scaling Laws for Neural Language Models* (the 6ΨD approximation)
- Chowdhery et al. (2022) — *PaLM* (defines MFU)
- PyTorch docs: *torch.profiler*; NVIDIA Nsight Systems / Nsight Compute guides
