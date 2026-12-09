# GPU Architecture — How the Hardware Actually Runs Your Model

## The Problem

A modern GPU can do ~1000 TFLOPS of FP16 math, yet most deep learning code reaches a fraction of that. The gap is almost never the math itself. It's **how threads are scheduled** and **how data moves** through the memory hierarchy. To write fast code, you need a mental model of the machine.

---

## 1. SIMT: Single Instruction, Multiple Threads

A GPU is a collection of **Streaming Multiprocessors (SMs)**. Each SM runs threads in groups of 32 called **warps**. All 32 threads in a warp execute the *same instruction* in lockstep.

```
Warp = 32 threads, 1 program counter
if (threadIdx.x < 16) A(); else B();
→ cycle 1..k:   threads 0-15 run A, threads 16-31 idle (masked)
→ cycle k+1..:  threads 16-31 run B, threads 0-15 idle
```

**Warp divergence:** when threads in one warp take different branches, the warp runs *both* paths serially with masking. A 2-way branch can halve throughput.

**Latency hiding:** a global memory load takes ~400-800 cycles. Instead of waiting, the SM switches to another ready warp (zero-cost context switch). More resident warps means more latency can be hidden.

→ `WarpSimulator` in `implementation.py`

---

## 2. The Memory Hierarchy

| Level | Size (A100) | Bandwidth | Latency | Scope |
|-------|-------------|-----------|---------|-------|
| Registers | 256 KB / SM | ~highest | 1 cycle | Thread |
| Shared memory / L1 | up to 164 KB / SM | ~19 TB/s aggregate | ~20-30 cycles | Block |
| L2 cache | 40 MB | ~5 TB/s | ~200 cycles | Device |
| HBM (global) | 40-80 GB | ~1.5-2 TB/s | ~400-800 cycles | Device |

**Intuition:** each level is roughly 10x faster and 100x smaller than the one below. Fast kernels load data from HBM *once* into shared memory/registers and reuse it many times.

→ `GPUMemoryHierarchy` in `implementation.py`

---

## 3. Memory Coalescing

Global memory is served in aligned transactions (32-byte sectors, 128-byte cache lines). When the 32 threads of a warp access memory, the hardware merges their requests.

```
Coalesced:   thread i reads addr[i]        → 32 × 4B = 128B = 1 transaction
Strided:     thread i reads addr[i * 32]   → 32 separate transactions
```

Efficiency = bytes used / bytes fetched. Stride-32 access wastes ~97% of bandwidth.

**Rule:** consecutive threads should touch consecutive addresses. This is why memory layout (row-major vs column-major, NCHW vs NHWC) matters so much.

→ `simulate_coalescing` in `implementation.py`

---

## 4. Shared Memory Bank Conflicts

Shared memory is split into **32 banks**, each 4 bytes wide. Address `a` lives in bank `(a / 4) mod 32`. Each bank serves one address per cycle.

```
stride 1:  thread i → bank i           → no conflict, 1 cycle
stride 2:  threads i, i+16 → same bank → 2-way conflict, 2 cycles
stride 32: all threads → bank 0        → 32-way conflict, 32 cycles
```

Exception: if all threads read the *same* address, it's a broadcast (no conflict).

**Fix:** pad arrays (e.g. `tile[32][33]` instead of `tile[32][32]`) so that column accesses spread across banks.

→ `simulate_bank_conflicts` in `implementation.py`

---

## 5. Occupancy

**Occupancy** = active warps per SM / maximum warps per SM.

Each SM has fixed resources. A kernel's occupancy is limited by whichever runs out first:

```
blocks_by_threads  = max_threads_per_SM / threads_per_block
blocks_by_regs     = regs_per_SM / (regs_per_thread × threads_per_block)
blocks_by_smem     = smem_per_SM / smem_per_block
active_blocks      = min(all of the above, max_blocks_per_SM)
occupancy          = active_blocks × warps_per_block / max_warps_per_SM
```

Higher occupancy helps hide latency, but it's not everything. Well-tuned kernels (like cuBLAS GEMM) often run at low occupancy and use registers heavily for data reuse.

→ `OccupancyCalculator` in `implementation.py`

---

## 6. The Roofline Model

Every kernel is limited either by compute or by memory bandwidth.

```
Arithmetic Intensity (AI) = FLOPs / bytes moved from DRAM
Attainable FLOPS = min(Peak_FLOPS, AI × Peak_Bandwidth)
Ridge point      = Peak_FLOPS / Peak_Bandwidth
```

For an A100 (312 TFLOPS FP16, ~2 TB/s): ridge ≈ 156 FLOPs/byte.

| Operation | AI (approx.) | Bound |
|-----------|--------------|-------|
| Elementwise add (FP32) | 1/12 | Memory |
| ReLU, GELU, LayerNorm | < 10 | Memory |
| Large matmul (N=4096) | ~N/3 in FP16 | Compute |
| Attention (naive) | depends on N | Often memory |

**Insight:** most of a network's *operations* are memory-bound; most of its *FLOPs* are in matmuls. This is why kernel fusion (Module 09.02) and FlashAttention (09.03) matter.

→ `RooflineModel` in `implementation.py`

---

## Connection to the Code

- `implementation.py` simulates warps, memory levels, coalescing, banks, occupancy and the roofline in NumPy.
- `model.py` queries real hardware via `torch.cuda` and measures bandwidth and FLOPS empirically.
- `train.py` benchmarks CPU vs GPU and finds the size where the GPU starts to win.

## Key References

- NVIDIA, *CUDA C++ Programming Guide* — execution model, memory hierarchy
- NVIDIA, *CUDA C++ Best Practices Guide* — coalescing, bank conflicts, occupancy
- Williams, Waterman, Patterson (2009) — *Roofline: An Insightful Visual Performance Model*
- NVIDIA A100 / H100 Architecture Whitepapers
- Horace He, *Making Deep Learning Go Brrrr From First Principles* (blog)
