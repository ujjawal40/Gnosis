# Memory Optimization — Fitting Bigger Models on the Same GPU

## The Problem

Out-of-memory is the most common wall in training. Where does the memory go? For a model with Ψ parameters trained with Adam in mixed precision:

```
FP16 weights          2Ψ bytes
FP16 gradients        2Ψ
FP32 master weights   4Ψ
Adam m, v (FP32)      8Ψ
─────────────────────────
Model states         16Ψ     (a 7B model: 112 GB before any activations)
+ Activations         depends on batch × seq_len × layers
```

Two levers: **reduce activations** (checkpointing) and **shard model states** across devices (ZeRO).

---

## 1. Activation Memory

Backprop needs the forward activations. For one transformer layer (Korthikanti et al., 2022), with sequence s, batch b, hidden h, heads a, in 16-bit:

```
activations per layer ≈ s·b·h·(34 + 5·a·s/h)  bytes
```

- The `34·s·b·h` term comes from QKV, FFN intermediates, LayerNorm inputs and dropout masks.
- The `5·a·s²·b` term comes from attention scores and softmax. It's **quadratic in s**, which FlashAttention (09.03) removes.

Activations scale with batch and sequence length and often exceed parameter memory by 10x or more.

→ `TransformerMemoryProfile`

---

## 2. Gradient Checkpointing (Chen et al., 2016)

Trade compute for memory: during the forward pass, keep only some activations (checkpoints). During the backward pass, **recompute** the missing ones from the nearest checkpoint.

For an L-layer network with checkpoints every k layers:

```
Memory  ≈ L/k (checkpoints) + k (one segment being recomputed)
Minimized at k = √L  →  O(√L) memory
Extra compute ≈ one additional forward pass (~33% more total FLOPs)
```

| Strategy | Memory | Compute |
|----------|--------|---------|
| Store everything | O(L) | 1× forward + 1× backward |
| Checkpoint every √L | O(√L) | ~2× forward + 1× backward |
| Recompute everything | O(1) | O(L²) |

→ `CheckpointingAnalyzer`, `MLPStandard` vs `MLPCheckpointed`

---

## 3. Selective Checkpointing

Not every activation costs the same to store or recompute. The attention score matrix is **large but cheap** to recompute (one matmul plus softmax). FFN outputs are smaller but more expensive. **Selective recomputation** checkpoints only the high-memory, low-FLOP parts, and can save most of the memory for a few percent of extra compute (Korthikanti et al. report ~70% memory reduction at ~2.7% FLOP overhead).

→ `selective_checkpointing_analysis`

---

## 4. ZeRO: Sharding Model States (Rajbhandari et al., 2020)

Standard data parallelism replicates all 16Ψ bytes on each of N GPUs. ZeRO partitions them:

| Stage | Partitioned | Memory per GPU |
|-------|-------------|----------------|
| DDP (none) | — | 16Ψ |
| ZeRO-1 | Optimizer states | 4Ψ + 12Ψ/N |
| ZeRO-2 | + Gradients | 2Ψ + 14Ψ/N |
| ZeRO-3 | + Parameters | 16Ψ/N |

Communication: stages 1 and 2 cost the same as DDP (reduce-scatter + all-gather replaces all-reduce). Stage 3 adds about 1.5x, because parameters must be all-gathered before each layer's forward and backward. PyTorch's **FSDP** implements ZeRO-3-style sharding.

→ `ZeROAnalysis`

---

## 5. Offloading

When GPU memory is still short, move optimizer states (or parameters) to CPU RAM (ZeRO-Offload), or even to NVMe (ZeRO-Infinity). The cost is PCIe bandwidth (~25–64 GB/s vs ~2 TB/s for HBM), so it works best when the transfers overlap with compute.

---

## Connection to the Code

- `implementation.py` profiles transformer activation memory, implements checkpointed forward/backward in NumPy (and verifies identical gradients), analyzes selective checkpointing, and computes ZeRO memory.
- `model.py` wraps `torch.utils.checkpoint`, adds per-layer memory profiling and CPU-offloaded optimizer states.
- `train.py` measures peak memory and speed with and without checkpointing as model depth grows.

## Key References

- Chen, Xu, Zhang, Guestrin (2016) — *Training Deep Nets with Sublinear Memory Cost*
- Rajbhandari, Rasley, Ruwase, He (2020) — *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*
- Ren et al. (2021) — *ZeRO-Offload*; Rajbhandari et al. (2021) — *ZeRO-Infinity*
- Korthikanti et al. (2022) — *Reducing Activation Recomputation in Large Transformer Models*
- Zhao et al. (2023) — *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*
