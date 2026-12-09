"""
GPU Architecture Concepts — From Scratch in NumPy
==================================================

Simulates fundamental GPU hardware concepts in pure Python/NumPy so you can
understand the architecture before writing real CUDA/Triton kernels.

Topics covered:
  1. SIMT execution model and warp divergence
  2. Memory hierarchy (registers → shared → L2 → global/HBM)
  3. Memory coalescing (coalesced vs strided access)
  4. Shared-memory bank conflicts
  5. Occupancy analysis
  6. Roofline model

Reference GPU specs used throughout (approximate A100 SXM):
  - 80 SMs, 2048 threads/SM, 64 warps/SM
  - Peak FP32: 19.5 TFLOPS
  - HBM2e bandwidth: 2039 GB/s
  - Shared memory bandwidth: ~19 TB/s (across all SMs)
  - Shared memory per SM: 164 KB (configurable vs L1)
  - Register file per SM: 256 KB (65536 × 32-bit registers)
"""

import numpy as np

# ---------------------------------------------------------------------------
# Reference GPU specification (NVIDIA A100 SXM 80 GB)
# ---------------------------------------------------------------------------
A100_SPEC = {
    "name": "A100-SXM-80GB",
    "sm_count": 108,
    "max_threads_per_sm": 2048,
    "max_warps_per_sm": 64,
    "max_blocks_per_sm": 32,
    "warp_size": 32,
    "registers_per_sm": 65536,
    "shared_mem_per_sm_bytes": 164 * 1024,       # 164 KB
    "l2_cache_bytes": 40 * 1024 * 1024,           # 40 MB
    "global_mem_bytes": 80 * (1024 ** 3),          # 80 GB HBM2e
    "peak_fp32_tflops": 19.5,
    "peak_fp16_tflops": 312.0,                     # with tensor cores
    "hbm_bandwidth_GBs": 2039,
    "shared_mem_bandwidth_GBs_per_sm": 128,        # ~128 GB/s per SM
    "num_banks": 32,
    "bank_width_bytes": 4,
}


# ========================================================================
# PART 1: SIMT Execution Model
# ========================================================================

class WarpSimulator:
    """Simulate a single warp of 32 threads executing in SIMT (Single
    Instruction, Multiple Thread) lock-step.

    Key idea: all 32 threads execute the *same* instruction each cycle.
    When threads take different branches, the warp must serialise both
    paths — threads not on the active path are *masked* (do no useful
    work).  This is **warp divergence**.
    """

    def __init__(self, warp_size: int = 32):
        self.warp_size = warp_size

    def execute_no_divergence(self, data: np.ndarray) -> dict:
        """All threads follow the same path (no branch)."""
        cycles = 0
        results = np.zeros_like(data)
        active = np.ones(self.warp_size, dtype=bool)

        # Single instruction: multiply by 2
        results[active] = data[active] * 2
        cycles += 1
        return {"results": results, "cycles": cycles, "efficiency": 1.0}

    def execute_with_divergence(self, data: np.ndarray) -> dict:
        """Threads diverge on a condition — even-indexed threads take the
        'if' path, odd-indexed threads take the 'else' path.

        The GPU serialises: first the 'if' path runs (odd threads masked),
        then the 'else' path runs (even threads masked).  Total = 2 cycles
        instead of 1.
        """
        cycles = 0
        results = np.zeros_like(data)
        thread_ids = np.arange(self.warp_size)

        # --- pass 1: even threads active (if-branch) ---
        even_mask = (thread_ids % 2 == 0)
        results[even_mask] = data[even_mask] * 2
        cycles += 1

        # --- pass 2: odd threads active (else-branch) ---
        odd_mask = ~even_mask
        results[odd_mask] = data[odd_mask] + 10
        cycles += 1

        active_frac = 0.5          # on each pass only half the lanes work
        efficiency = active_frac   # simplified measure
        return {"results": results, "cycles": cycles, "efficiency": efficiency}

    def execute_nested_divergence(self, data: np.ndarray) -> dict:
        """Nested branches can produce up to 2^depth serialised paths."""
        cycles = 0
        results = np.zeros_like(data)
        tids = np.arange(self.warp_size)

        # Branch level 1: tid % 4 == 0 vs rest
        mask_a = (tids % 4 == 0)
        mask_b = ~mask_a

        # Level-1 if-path
        results[mask_a] = data[mask_a] * 3
        cycles += 1

        # Level-1 else-path → branch level 2
        sub_even = mask_b & (tids % 2 == 0)
        sub_odd  = mask_b & (tids % 2 != 0)
        results[sub_even] = data[sub_even] + 5
        cycles += 1
        results[sub_odd] = data[sub_odd] - 1
        cycles += 1

        active_per_pass = np.array([mask_a.sum(), sub_even.sum(), sub_odd.sum()])
        efficiency = float(active_per_pass.mean() / self.warp_size)
        return {"results": results, "cycles": cycles, "efficiency": efficiency}


# ========================================================================
# PART 2: Memory Hierarchy Simulator
# ========================================================================

class GPUMemoryHierarchy:
    """Model the latency and bandwidth of each level in the GPU memory
    hierarchy.

    Typical latencies (cycles at ~1.4 GHz):
      - Register:         0–1 cycles
      - Shared memory:    ~20–30 cycles
      - L1 cache:         ~30 cycles
      - L2 cache:         ~200 cycles
      - Global (HBM):     ~400–800 cycles
    """

    LEVELS = {
        "register":      {"latency_cycles": 1,   "bandwidth_GBs": np.inf,  "size_KB": 256},
        "shared_memory": {"latency_cycles": 23,  "bandwidth_GBs": 19000,   "size_KB": 164},
        "l1_cache":      {"latency_cycles": 33,  "bandwidth_GBs": 12000,   "size_KB": 192},
        "l2_cache":      {"latency_cycles": 200, "bandwidth_GBs": 6000,    "size_KB": 40960},
        "global_hbm":    {"latency_cycles": 600, "bandwidth_GBs": 2039,    "size_KB": 80 * 1024 * 1024},
    }

    def __init__(self, clock_ghz: float = 1.41):
        self.clock_ghz = clock_ghz

    def latency_ns(self, level: str) -> float:
        """Convert cycle-latency to nanoseconds."""
        cycles = self.LEVELS[level]["latency_cycles"]
        return cycles / self.clock_ghz

    def time_to_load(self, level: str, bytes_: int) -> float:
        """Wall-clock nanoseconds to transfer *bytes_* from *level*."""
        bw = self.LEVELS[level]["bandwidth_GBs"] * 1e9  # bytes/s
        transfer = bytes_ / bw * 1e9                      # ns
        latency  = self.latency_ns(level)
        return latency + transfer

    def compare_tiled_matmul(self, N: int = 1024, tile: int = 32) -> dict:
        """Show why shared memory matters for matrix multiply.

        Naïve matmul: each output element reads a full row + column from
        global memory → 2N global reads per element, N² elements ⇒ 2N³
        global transactions.

        Tiled matmul: load a TILExTILE block into shared memory, reuse it
        TILE times → global reads drop by factor TILE.
        """
        bytes_per_elem = 4  # FP32
        naive_global_reads  = 2 * N ** 3
        tiled_global_reads  = 2 * (N ** 3) / tile

        naive_time  = self.time_to_load("global_hbm", naive_global_reads * bytes_per_elem)
        tiled_time  = (self.time_to_load("global_hbm", tiled_global_reads * bytes_per_elem)
                       + self.time_to_load("shared_memory", naive_global_reads * bytes_per_elem))

        return {
            "N": N, "tile": tile,
            "naive_global_reads": int(naive_global_reads),
            "tiled_global_reads": int(tiled_global_reads),
            "naive_time_ms": naive_time / 1e6,
            "tiled_time_ms": tiled_time / 1e6,
            "speedup": naive_time / tiled_time,
        }


# ========================================================================
# PART 3: Memory Coalescing
# ========================================================================

def simulate_coalescing(warp_size: int = 32, cacheline_bytes: int = 128,
                        elem_bytes: int = 4) -> dict:
    """Demonstrate coalesced vs strided memory access.

    **Coalesced**: 32 threads each read consecutive 4-byte elements.
    Total footprint = 128 bytes = 1 cache-line transaction.

    **Strided (stride S)**: thread i reads address i*S*4.  When S is
    large the 32 addresses span many cache lines, requiring up to 32
    separate transactions.

    Returns a dict mapping stride → number of cache-line transactions.
    """
    results = {}
    for stride in [1, 2, 4, 8, 16, 32]:
        addresses = np.arange(warp_size) * stride * elem_bytes
        cachelines_touched = set()
        for addr in addresses:
            cachelines_touched.add(int(addr) // cacheline_bytes)
        results[stride] = {
            "transactions": len(cachelines_touched),
            "bytes_requested": warp_size * elem_bytes,
            "bytes_transferred": len(cachelines_touched) * cacheline_bytes,
            "efficiency": (warp_size * elem_bytes) / (len(cachelines_touched) * cacheline_bytes),
        }
    return results


# ========================================================================
# PART 4: Shared Memory Bank Conflicts
# ========================================================================

def simulate_bank_conflicts(warp_size: int = 32, num_banks: int = 32,
                            bank_width: int = 4) -> dict:
    """Simulate shared-memory bank conflicts for different access strides.

    Shared memory is divided into `num_banks` banks.  Each bank can
    service one 4-byte request per cycle.  If two threads hit the same
    bank (and different addresses within it), one must wait — a **bank
    conflict**.

    Address → bank mapping:  bank = (addr // bank_width) % num_banks

    - Stride 1: thread i → bank i — zero conflicts (ideal).
    - Stride 2: threads 0,16 → bank 0 — 2-way conflict.
    - Stride 32: all threads → bank 0 — 32-way conflict (worst case).
    """
    results = {}
    for stride in [1, 2, 3, 4, 8, 16, 32]:
        addresses = np.arange(warp_size) * stride * bank_width
        banks_hit = (addresses // bank_width).astype(int) % num_banks

        bank_counts = np.bincount(banks_hit, minlength=num_banks)
        max_conflict = int(bank_counts.max())
        conflict_pattern = bank_counts.tolist()

        results[stride] = {
            "max_way_conflict": max_conflict,
            "serialisation_factor": max_conflict,  # cycles needed
            "bank_histogram": conflict_pattern,
            "conflict_free": max_conflict == 1,
        }
    return results


# ========================================================================
# PART 5: Occupancy Analysis
# ========================================================================

class OccupancyCalculator:
    """Calculate theoretical SM occupancy given kernel resource usage.

    Occupancy = active_warps / max_warps_per_SM

    Three independent resource limits constrain active warps:
      1. **Registers per thread** → limits warps via register file size.
      2. **Shared memory per block** → limits blocks via shared mem cap.
      3. **Threads per block** → limits blocks via max-blocks-per-SM.

    The binding constraint (smallest) determines occupancy.
    """

    def __init__(self, spec: dict = None):
        self.spec = spec or A100_SPEC

    def compute(self, threads_per_block: int, regs_per_thread: int,
                shared_mem_per_block: int) -> dict:
        s = self.spec
        warps_per_block = int(np.ceil(threads_per_block / s["warp_size"]))

        # Limit 1: register file
        regs_per_warp = regs_per_thread * s["warp_size"]
        max_warps_by_regs = s["registers_per_sm"] // regs_per_warp if regs_per_warp > 0 else s["max_warps_per_sm"]

        # Limit 2: shared memory
        if shared_mem_per_block > 0:
            max_blocks_by_smem = s["shared_mem_per_sm_bytes"] // shared_mem_per_block
        else:
            max_blocks_by_smem = s["max_blocks_per_sm"]

        # Limit 3: block slots
        max_blocks_by_slots = s["max_blocks_per_sm"]

        # Combine: blocks limited by smem and slots
        active_blocks = min(max_blocks_by_smem, max_blocks_by_slots)

        # Warps from those blocks, limited by register constraint
        active_warps_from_blocks = active_blocks * warps_per_block
        active_warps = min(active_warps_from_blocks, max_warps_by_regs)
        active_warps = min(active_warps, s["max_warps_per_sm"])

        occupancy = active_warps / s["max_warps_per_sm"]

        # Identify the binding constraint
        limits = {
            "registers": max_warps_by_regs,
            "shared_memory": max_blocks_by_smem * warps_per_block,
            "block_slots": max_blocks_by_slots * warps_per_block,
        }
        bottleneck = min(limits, key=limits.get)

        return {
            "threads_per_block": threads_per_block,
            "regs_per_thread": regs_per_thread,
            "shared_mem_per_block": shared_mem_per_block,
            "warps_per_block": warps_per_block,
            "active_warps": active_warps,
            "max_warps": s["max_warps_per_sm"],
            "occupancy": occupancy,
            "bottleneck": bottleneck,
            "limits": limits,
        }


# ========================================================================
# PART 6: Roofline Model
# ========================================================================

class RooflineModel:
    """The roofline model characterises whether an operation is
    **compute-bound** or **memory-bound** on a given GPU.

    Two quantities matter:
      - Peak compute: π (FLOP/s)
      - Peak bandwidth: β (bytes/s)

    For a kernel with:
      - W FLOP of work
      - Q bytes of data movement

    Arithmetic intensity:  I = W / Q  (FLOP/byte)
    Ridge point:           I* = π / β

    If I < I* → memory-bound (limited by bandwidth).
    If I ≥ I* → compute-bound (limited by FLOP/s).

    Attainable performance = min(π, β × I)
    """

    def __init__(self, peak_flops: float = None, peak_bandwidth: float = None):
        self.peak_flops = peak_flops or A100_SPEC["peak_fp32_tflops"] * 1e12
        self.peak_bw    = peak_bandwidth or A100_SPEC["hbm_bandwidth_GBs"] * 1e9
        self.ridge_point = self.peak_flops / self.peak_bw

    def attainable_flops(self, arithmetic_intensity: float) -> float:
        return min(self.peak_flops, self.peak_bw * arithmetic_intensity)

    def classify(self, arithmetic_intensity: float) -> str:
        return "compute-bound" if arithmetic_intensity >= self.ridge_point else "memory-bound"

    def analyze_common_ops(self) -> dict:
        """Compute arithmetic intensity of common deep-learning operations.

        Formulae (FP32, batch=1 for simplicity):
          - Elementwise (ReLU on N): FLOP=N, bytes=2N×4 → I = 1/8
          - Reduction (sum of N):    FLOP=N, bytes=N×4   → I = 1/4
          - MatMul (M×K × K×N):      FLOP=2MKN, bytes=(MK+KN+MN)×4
          - Attention (N×d):         FLOP≈4N²d, bytes≈(3Nd+N²)×4
        """
        ops = {}

        # Elementwise
        N = 1_000_000
        ops["elementwise_relu"] = {
            "flops": N,
            "bytes": 2 * N * 4,
            "intensity": N / (2 * N * 4),
            "description": f"ReLU on {N:,} elements",
        }

        # Reduction
        ops["reduction_sum"] = {
            "flops": N,
            "bytes": N * 4,
            "intensity": N / (N * 4),
            "description": f"Sum of {N:,} elements",
        }

        # MatMul (square)
        M = K = Nm = 4096
        flops_mm = 2 * M * K * Nm
        bytes_mm = (M * K + K * Nm + M * Nm) * 4
        ops["matmul_4096"] = {
            "flops": flops_mm,
            "bytes": bytes_mm,
            "intensity": flops_mm / bytes_mm,
            "description": f"MatMul [{M}×{K}] × [{K}×{Nm}]",
        }

        # Small MatMul
        M2 = K2 = N2 = 128
        flops_sm = 2 * M2 * K2 * N2
        bytes_sm = (M2 * K2 + K2 * N2 + M2 * N2) * 4
        ops["matmul_128"] = {
            "flops": flops_sm,
            "bytes": bytes_sm,
            "intensity": flops_sm / bytes_sm,
            "description": f"MatMul [{M2}×{K2}] × [{K2}×{N2}]",
        }

        # Self-attention
        seq, d = 2048, 64
        flops_attn = 4 * seq * seq * d
        bytes_attn = (3 * seq * d + seq * seq) * 4
        ops["self_attention_2048"] = {
            "flops": flops_attn,
            "bytes": bytes_attn,
            "intensity": flops_attn / bytes_attn,
            "description": f"Self-attention seq={seq}, d={d}",
        }

        for name, info in ops.items():
            info["attainable_tflops"] = self.attainable_flops(info["intensity"]) / 1e12
            info["regime"] = self.classify(info["intensity"])

        return ops


# ========================================================================
# DEMO
# ========================================================================

def demo():
    print("=" * 72)
    print("  GPU Architecture Concepts — NumPy Simulation")
    print("=" * 72)

    # --- PART 1: Warp Divergence ---
    print("\n" + "─" * 72)
    print("PART 1: SIMT Execution & Warp Divergence")
    print("─" * 72)
    ws = WarpSimulator()
    data = np.arange(32, dtype=np.float32)
    for label, fn in [("No divergence", ws.execute_no_divergence),
                      ("If/else divergence", ws.execute_with_divergence),
                      ("Nested divergence", ws.execute_nested_divergence)]:
        r = fn(data)
        print(f"  {label:25s} → cycles={r['cycles']}, "
              f"efficiency={r['efficiency']:.1%}")

    # --- PART 2: Memory Hierarchy ---
    print("\n" + "─" * 72)
    print("PART 2: Memory Hierarchy Latencies")
    print("─" * 72)
    mh = GPUMemoryHierarchy()
    load_bytes = 128  # one cache line
    for level in GPUMemoryHierarchy.LEVELS:
        t = mh.latency_ns(level)
        t_load = mh.time_to_load(level, load_bytes)
        print(f"  {level:18s}  latency={t:8.1f} ns   "
              f"load {load_bytes}B → {t_load:8.1f} ns")

    print("\n  Tiled MatMul memory traffic comparison:")
    for tile in [16, 32, 64]:
        r = mh.compare_tiled_matmul(N=1024, tile=tile)
        print(f"    tile={tile:2d}: global reads naive={r['naive_global_reads']:>12,}  "
              f"tiled={r['tiled_global_reads']:>10,}  "
              f"speedup≈{r['speedup']:.1f}×")

    # --- PART 3: Coalescing ---
    print("\n" + "─" * 72)
    print("PART 3: Memory Coalescing")
    print("─" * 72)
    coal = simulate_coalescing()
    print(f"  {'Stride':>6}  {'Transactions':>12}  {'Bytes moved':>11}  {'Efficiency':>10}")
    for stride, info in coal.items():
        print(f"  {stride:>6}  {info['transactions']:>12}  "
              f"{info['bytes_transferred']:>10,}B  {info['efficiency']:>9.0%}")

    # --- PART 4: Bank Conflicts ---
    print("\n" + "─" * 72)
    print("PART 4: Shared Memory Bank Conflicts")
    print("─" * 72)
    bc = simulate_bank_conflicts()
    print(f"  {'Stride':>6}  {'Max conflict':>12}  {'Conflict-free?':>14}")
    for stride, info in bc.items():
        print(f"  {stride:>6}  {info['max_way_conflict']:>8}-way    "
              f"{'YES' if info['conflict_free'] else 'NO':>10}")

    # --- PART 5: Occupancy ---
    print("\n" + "─" * 72)
    print("PART 5: Occupancy Analysis (A100)")
    print("─" * 72)
    oc = OccupancyCalculator()
    configs = [
        (256, 32, 0),              # minimal kernel
        (256, 64, 48 * 1024),      # moderate shared mem usage
        (1024, 32, 0),             # large blocks
        (256, 128, 0),             # register-heavy
        (128, 32, 96 * 1024),      # shared-mem-heavy
    ]
    print(f"  {'Threads':>7} {'Regs':>5} {'SmemKB':>7} {'Occupancy':>10} {'Bottleneck':>14}")
    for thr, reg, smem in configs:
        r = oc.compute(thr, reg, smem)
        print(f"  {thr:>7} {reg:>5} {smem // 1024:>6}K "
              f"{r['occupancy']:>9.0%}  {r['bottleneck']:>14}")

    # --- PART 6: Roofline ---
    print("\n" + "─" * 72)
    print("PART 6: Roofline Model (A100 FP32)")
    print("─" * 72)
    rm = RooflineModel()
    print(f"  Peak compute:   {rm.peak_flops / 1e12:.1f} TFLOPS")
    print(f"  Peak bandwidth: {rm.peak_bw / 1e9:.0f} GB/s")
    print(f"  Ridge point:    {rm.ridge_point:.1f} FLOP/byte\n")

    ops = rm.analyze_common_ops()
    print(f"  {'Operation':30s} {'Intensity':>12} {'Attainable':>12} {'Regime':>16}")
    for name, info in ops.items():
        print(f"  {info['description']:30s} {info['intensity']:>10.2f} F/B "
              f"{info['attainable_tflops']:>9.2f} TF  {info['regime']:>16}")

    print("\n" + "=" * 72)
    print("  Key takeaways:")
    print("   • Warp divergence can halve SIMT efficiency.")
    print("   • Tiling reduces global memory traffic by TILE_SIZE×.")
    print("   • Coalesced access: 1 transaction; stride-32: 32 transactions.")
    print("   • Bank conflicts serialise shared-memory access.")
    print("   • Occupancy is limited by registers, shared mem, or block slots.")
    print("   • Large matmuls are compute-bound; elementwise ops are memory-bound.")
    print("=" * 72)


if __name__ == "__main__":
    demo()
