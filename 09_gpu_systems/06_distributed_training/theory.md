# Distributed Training — Scaling Beyond One GPU

## The Problem

Frontier models need far more compute and memory than one GPU has. There are three things to split: the **data** (batch), the **layers** (depth), and the **tensors inside a layer** (width). Each split has a different communication pattern. The craft is choosing splits so that communication doesn't dominate.

---

## 1. Collective Operations

| Collective | Input → Output |
|------------|----------------|
| Broadcast | one rank's data → all ranks |
| Reduce | sum of all → one rank |
| All-Reduce | sum of all → all ranks |
| Reduce-Scatter | sum of all, each rank gets 1/N |
| All-Gather | each rank's shard → everyone gets all |

All-Reduce = Reduce-Scatter + All-Gather.

---

## 2. Ring All-Reduce

Arrange N GPUs in a ring. Split each GPU's data of size D into N chunks.

```
Phase 1 (reduce-scatter): N−1 steps, each GPU sends one chunk to its neighbor
                          and adds the chunk it receives.
Phase 2 (all-gather):     N−1 steps, circulate the fully reduced chunks.
```

Data sent per GPU:

```
2 × (N−1)/N × D   →   ≈ 2D, independent of N
```

Naive (gather to one rank, then broadcast) sends (N−1)·D through a single rank. The ring is **bandwidth-optimal**: per-GPU traffic stays constant as you add GPUs. Latency grows as O(N) steps, which is why tree and hierarchical algorithms are used at large scale (NCCL picks automatically).

Time model: `T ≈ 2(N−1)·α + 2·(N−1)/N · D/β`, with α the latency and β the bandwidth.

→ `naive_allreduce`, `ring_allreduce`

---

## 3. Data Parallelism (DDP)

Each GPU holds a full model replica and processes B/N examples. After backward, gradients are all-reduced and averaged:

```
g = (1/N) Σ_i g_i  =  ∇ (1/B) Σ_{x∈batch} L(x)
```

This is **mathematically identical** to single-GPU training with batch B (for mean-reduced losses and no batch-dependent layers like BatchNorm). DDP overlaps communication with backward by all-reducing gradient **buckets** as soon as they're ready.

Limit: every GPU stores the full model and optimizer states, which ZeRO/FSDP fixes (09.05).

→ `simulate_data_parallel`

---

## 4. Pipeline Parallelism (GPipe)

Split the layers into P stages on P GPUs. A naive version leaves P−1 GPUs idle at any moment. **Microbatching:** split the batch into M microbatches and stream them through the stages.

```
Bubble fraction = (P − 1) / (M + P − 1)
```

P = 4, M = 4 → 43% idle. P = 4, M = 32 → 9% idle. The 1F1B schedule (PipeDream) interleaves forward and backward passes to cap activation memory at P microbatches.

Communication: only activations at stage boundaries (point-to-point), which is cheap.

→ `simulate_pipeline_parallel`

---

## 5. Tensor Parallelism (Megatron-LM)

Split individual weight matrices across GPUs.

**Column-parallel** Y = XA, with A = [A₁ | A₂]:
```
Y_i = X A_i   (each GPU computes a slice of the output columns, no communication)
```

**Row-parallel** Y = XB, with B = [B₁; B₂] and X = [X₁ | X₂]:
```
Y = Σ_i X_i B_i   → requires an All-Reduce
```

**MLP trick:** column-parallel first linear → GeLU (elementwise, applied locally) → row-parallel second linear. That's **one all-reduce per MLP** in the forward pass. Attention splits the same way across heads.

Tensor parallelism communicates every layer, so it needs fast NVLink and is usually kept within one node.

→ `column_parallel_linear`, `row_parallel_linear`, `demonstrate_tensor_parallelism`

---

## 6. Putting It Together: 3D Parallelism

| Strategy | Splits | Communication | Where |
|----------|--------|---------------|-------|
| Tensor | Within layers | All-reduce every layer (heavy) | Inside a node (NVLink) |
| Pipeline | Across layers | Point-to-point activations (light) | Across nodes |
| Data / ZeRO | Batch | All-reduce gradients once per step | Outermost |

Total GPUs = TP × PP × DP. Large LLM runs combine all three, plus sequence and expert parallelism.

→ `zero_memory_analysis`

---

## Connection to the Code

- `implementation.py` implements ring all-reduce, proves DDP = large-batch training, simulates GPipe bubbles, verifies column/row-parallel linear layers, and computes ZeRO memory.
- `model.py` simulates DDP, FSDP, tensor- and pipeline-parallel layers on one device and estimates memory and communication.
- `train.py` runs these simulations on Fashion-MNIST and tabulates the tradeoffs.

## Key References

- Sergeev & Del Balso (2018) — *Horovod* (ring all-reduce in deep learning)
- Li et al. (2020) — *PyTorch Distributed: Experiences on Accelerating Data Parallel Training*
- Huang et al. (2019) — *GPipe*; Narayanan et al. (2019) — *PipeDream*
- Shoeybi et al. (2019) — *Megatron-LM*; Narayanan et al. (2021) — *Efficient Large-Scale Language Model Training on GPU Clusters*
- Rajbhandari et al. (2020) — *ZeRO*
