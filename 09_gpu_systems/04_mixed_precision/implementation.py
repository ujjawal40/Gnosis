"""
Mixed Precision Training from First Principles
===============================================

Implement IEEE 754 floating-point formats (FP32, FP16, BF16), analyze precision
loss, build dynamic loss scaling, and compare mixed-precision matmul strategies
— all from scratch in NumPy.

Key insight: modern GPUs have tensor cores that compute FP16 matmuls 2-8x faster
than FP32, but FP16's limited range (max 65504, min subnormal ~5.96e-8) causes
underflow in gradients and overflow in losses. Mixed precision keeps a master copy
in FP32 and does compute in FP16, with loss scaling to prevent gradient underflow.
"""

import numpy as np
import struct


# =============================================================================
# PART 1: IEEE 754 Deep Dive
# =============================================================================

def float_to_bits(value, fmt="fp32"):
    """Convert a float to its binary representation string.

    IEEE 754 layout:
        FP32:  1 sign + 8 exponent + 23 mantissa  (bias 127)
        FP16:  1 sign + 5 exponent + 10 mantissa  (bias 15)
        BF16:  1 sign + 8 exponent +  7 mantissa  (bias 127)
    """
    if fmt == "fp32":
        packed = struct.pack('>f', value)
        bits = ''.join(f'{b:08b}' for b in packed)
        return bits[0], bits[1:9], bits[9:]
    elif fmt == "fp16":
        arr = np.array([value], dtype=np.float16)
        raw = arr.view(np.uint16)[0]
        bits = f'{raw:016b}'
        return bits[0], bits[1:6], bits[6:]
    elif fmt == "bf16":
        packed = struct.pack('>f', value)
        raw = int.from_bytes(packed[:2], 'big')
        bits = f'{raw:016b}'
        return bits[0], bits[1:9], bits[9:]
    else:
        raise ValueError(f"Unknown format: {fmt}")


def decode_float_parts(sign_bit, exp_bits, mant_bits, bias):
    """Reconstruct a float from sign, exponent, and mantissa bit strings."""
    sign = (-1) ** int(sign_bit)
    exp_val = int(exp_bits, 2)
    n_mant = len(mant_bits)

    if exp_val == 0:
        mantissa = sum(int(b) * 2 ** -(i + 1) for i, b in enumerate(mant_bits))
        return sign * (2 ** (1 - bias)) * mantissa
    elif exp_val == (2 ** len(exp_bits) - 1):
        if any(b == '1' for b in mant_bits):
            return float('nan')
        return sign * float('inf')
    else:
        mantissa = 1.0 + sum(int(b) * 2 ** -(i + 1) for i, b in enumerate(mant_bits))
        return sign * (2 ** (exp_val - bias)) * mantissa


def analyze_format(name, sign_bits, exp_bits, mant_bits, bias):
    """Analyze a floating-point format's range and precision."""
    max_exp = (2 ** len(exp_bits)) - 2
    max_mantissa = 1.0 + sum(2 ** -(i + 1) for i in range(len(mant_bits)))
    max_val = (2 ** (max_exp - bias)) * max_mantissa

    min_normal = 2 ** (1 - bias)
    min_subnormal = 2 ** (1 - bias) * 2 ** (-len(mant_bits))
    epsilon = 2 ** (-len(mant_bits))

    return {
        "name": name,
        "total_bits": 1 + len(exp_bits) + len(mant_bits),
        "exp_bits": len(exp_bits),
        "mant_bits": len(mant_bits),
        "bias": bias,
        "max_value": max_val,
        "min_normal": min_normal,
        "min_subnormal": min_subnormal,
        "epsilon": epsilon,
        "decimal_digits": int(np.floor(len(mant_bits) * np.log10(2))),
    }


def compare_formats():
    """Compare FP32, FP16, and BF16 side by side."""
    formats = [
        analyze_format("FP32", "0", "0" * 8, "0" * 23, 127),
        analyze_format("FP16", "0", "0" * 5, "0" * 10, 15),
        analyze_format("BF16", "0", "0" * 8, "0" * 7, 127),
    ]
    return formats


# =============================================================================
# PART 2: Precision Loss Analysis
# =============================================================================

def simulate_gradient_histogram(n_params=100000, seed=42):
    """Simulate realistic gradient magnitudes from a deep network.

    Real gradients follow a roughly log-normal distribution, with many
    values in the 1e-7 to 1e-3 range. FP16 can't represent values below
    ~5.96e-8 (smallest subnormal), so small gradients vanish.
    """
    rng = np.random.RandomState(seed)
    log_grads = rng.normal(loc=-5.0, scale=2.0, size=n_params)
    signs = rng.choice([-1, 1], size=n_params)
    grads_fp32 = signs * (10.0 ** log_grads)
    return grads_fp32


def analyze_underflow(grads_fp32):
    """Show how many gradients vanish when cast to FP16."""
    grads_fp16 = grads_fp32.astype(np.float16)
    zero_in_fp16 = np.sum(grads_fp16 == 0)
    zero_in_fp32 = np.sum(grads_fp32 == 0)
    underflowed = zero_in_fp16 - zero_in_fp32

    abs_grads = np.abs(grads_fp32)
    nonzero_mask = abs_grads > 0
    abs_nonzero = abs_grads[nonzero_mask]
    below_threshold = np.sum(abs_nonzero < 6e-8)

    return {
        "total_params": len(grads_fp32),
        "zeros_fp32": int(zero_in_fp32),
        "zeros_fp16": int(zero_in_fp16),
        "underflowed": int(underflowed),
        "pct_underflowed": 100.0 * underflowed / len(grads_fp32),
        "below_fp16_min": int(below_threshold),
    }


def analyze_overflow(values_fp32):
    """Show how values overflow when cast to FP16 (max 65504)."""
    values_fp16 = values_fp32.astype(np.float16)
    inf_mask = np.isinf(values_fp16) & ~np.isinf(values_fp32)
    return {
        "total": len(values_fp32),
        "overflowed": int(np.sum(inf_mask)),
        "max_fp32": float(np.max(np.abs(values_fp32))),
        "fp16_max": 65504.0,
    }


# =============================================================================
# PART 3: Loss Scaling
# =============================================================================

class DynamicLossScaler:
    """Dynamic loss scaling for mixed-precision training.

    The algorithm:
    1. Multiply loss by scale factor before backward pass
    2. After backward, check for inf/nan in gradients
    3. If inf/nan found: skip update, halve scale factor
    4. If no inf/nan for N consecutive steps: double scale factor
    5. Divide gradients by scale factor before optimizer step

    This keeps small gradients in FP16's representable range without
    manual tuning. The scale factor adapts: starts high (e.g. 2^15),
    grows when training is stable, shrinks when overflow is detected.
    """

    def __init__(self, init_scale=2**15, growth_factor=2.0, backoff_factor=0.5,
                 growth_interval=2000):
        self.scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._steps_since_last_overflow = 0
        self.history = []

    def scale_loss(self, loss):
        return loss * self.scale

    def unscale_gradients(self, gradients):
        return [g / self.scale for g in gradients]

    def _has_inf_nan(self, gradients):
        for g in gradients:
            if np.any(np.isinf(g)) or np.any(np.isnan(g)):
                return True
        return False

    def update(self, gradients):
        """Returns (unscaled_gradients, should_skip_step)."""
        has_overflow = self._has_inf_nan(gradients)

        if has_overflow:
            self.scale *= self.backoff_factor
            self._steps_since_last_overflow = 0
            self.history.append(("overflow", self.scale))
            return None, True
        else:
            self._steps_since_last_overflow += 1
            if self._steps_since_last_overflow >= self.growth_interval:
                self.scale *= self.growth_factor
                self._steps_since_last_overflow = 0
            unscaled = self.unscale_gradients(gradients)
            self.history.append(("ok", self.scale))
            return unscaled, False


def simulate_training_with_scaling(n_steps=200, seed=42):
    """Simulate mixed-precision training with and without loss scaling.

    Without scaling: small gradients underflow to zero, training stagnates.
    With scaling: gradients are shifted into FP16's representable range.
    """
    rng = np.random.RandomState(seed)
    scaler = DynamicLossScaler(init_scale=2**10, growth_interval=20)

    results = {"no_scaling": [], "with_scaling": [], "scale_values": []}

    weight = np.float32(0.5)
    weight_scaled = np.float32(0.5)
    lr = np.float32(0.01)

    for step in range(n_steps):
        grad_fp32 = np.float32(rng.normal(0, 1e-5))
        if step > 100:
            grad_fp32 *= np.float32(0.01)

        grad_fp16_no_scale = np.float16(grad_fp32)
        weight -= lr * np.float32(grad_fp16_no_scale)
        results["no_scaling"].append(float(weight))

        scaled_grad = np.float16(grad_fp32 * scaler.scale)
        grads, skip = scaler.update([np.array([scaled_grad])])
        if not skip:
            actual_grad = np.float32(grads[0][0])
            weight_scaled -= lr * actual_grad
        results["with_scaling"].append(float(weight_scaled))
        results["scale_values"].append(scaler.scale)

    return results


# =============================================================================
# PART 4: Mixed Precision Matmul
# =============================================================================

def mixed_precision_matmul(A_fp32, B_fp32, mode="fp16_accumulate_fp32"):
    """Matrix multiply with different precision strategies.

    Modes:
    - fp32: standard FP32 matmul (reference)
    - fp16: cast inputs to FP16, accumulate in FP16
    - fp16_accumulate_fp32: cast inputs to FP16, accumulate in FP32
      (this is what tensor cores actually do)
    - bf16_accumulate_fp32: cast inputs to BF16, accumulate in FP32
    """
    if mode == "fp32":
        return A_fp32 @ B_fp32

    elif mode == "fp16":
        A16 = A_fp32.astype(np.float16)
        B16 = B_fp32.astype(np.float16)
        return (A16 @ B16).astype(np.float32)

    elif mode == "fp16_accumulate_fp32":
        A16 = A_fp32.astype(np.float16)
        B16 = B_fp32.astype(np.float16)
        M, K = A16.shape
        _, N = B16.shape
        C = np.zeros((M, N), dtype=np.float32)
        for k in range(K):
            C += np.outer(A16[:, k].astype(np.float32), B16[k, :].astype(np.float32))
        return C

    elif mode == "bf16_accumulate_fp32":
        # NumPy doesn't have bfloat16, so simulate by truncating mantissa
        # BF16 keeps 8 exp bits + 7 mantissa bits = top 16 bits of FP32
        def to_bf16(arr):
            raw = arr.view(np.uint32)
            raw_bf16 = (raw >> 16).astype(np.uint16)
            # Round-to-nearest-even
            remainder = raw & 0xFFFF
            round_up = (remainder > 0x8000) | ((remainder == 0x8000) & ((raw >> 16) & 1))
            raw_bf16 = np.where(round_up, raw_bf16 + 1, raw_bf16)
            result = (raw_bf16.astype(np.uint32) << 16).view(np.float32)
            return result

        A_bf = to_bf16(A_fp32)
        B_bf = to_bf16(B_fp32)
        M, K = A_bf.shape
        _, N = B_bf.shape
        C = np.zeros((M, N), dtype=np.float32)
        for k in range(K):
            C += np.outer(A_bf[:, k], B_bf[k, :])
        return C

    else:
        raise ValueError(f"Unknown mode: {mode}")


def benchmark_matmul_precision(sizes=(32, 64, 128), seed=42):
    """Compare matmul accuracy across precision modes."""
    rng = np.random.RandomState(seed)
    results = []

    for n in sizes:
        A = rng.randn(n, n).astype(np.float32)
        B = rng.randn(n, n).astype(np.float32)

        ref = mixed_precision_matmul(A, B, "fp32")

        for mode in ["fp16", "fp16_accumulate_fp32", "bf16_accumulate_fp32"]:
            result = mixed_precision_matmul(A, B, mode)
            abs_err = np.max(np.abs(result - ref))
            rel_err = np.max(np.abs(result - ref) / (np.abs(ref) + 1e-10))
            results.append({
                "size": n,
                "mode": mode,
                "max_abs_error": float(abs_err),
                "max_rel_error": float(rel_err),
                "mean_rel_error": float(np.mean(np.abs(result - ref) / (np.abs(ref) + 1e-10))),
            })

    return results


# =============================================================================
# PART 5: BFloat16 vs Float16 Comparison
# =============================================================================

def range_precision_comparison():
    """Demonstrate the fundamental tradeoff: BF16 has FP32's range, FP16 has
    more precision. Neither is universally better."""

    test_values = {
        "large_loss": 100000.0,
        "normal_activation": 3.14159,
        "small_gradient": 1e-6,
        "tiny_gradient": 1e-7,
        "very_tiny": 1e-38,
        "large_accumulator": 50000.0,
    }

    results = []
    for name, val in test_values.items():
        fp32_val = np.float32(val)

        # FP16
        fp16_val = np.float16(val)
        fp16_err = abs(float(fp32_val) - float(fp16_val))
        fp16_overflow = np.isinf(fp16_val) and not np.isinf(fp32_val)
        fp16_underflow = (fp16_val == 0) and (fp32_val != 0)

        # BF16 simulation
        raw = np.array([fp32_val]).view(np.uint32)[0]
        raw_bf16 = (raw >> 16).astype(np.uint16)
        remainder = raw & 0xFFFF
        if remainder > 0x8000 or (remainder == 0x8000 and (raw_bf16 & 1)):
            raw_bf16 += 1
        bf16_reconstructed = np.array([int(raw_bf16) << 16], dtype=np.uint32).view(np.float32)[0]
        bf16_err = abs(float(fp32_val) - float(bf16_reconstructed))
        bf16_overflow = np.isinf(bf16_reconstructed) and not np.isinf(fp32_val)
        bf16_underflow = (bf16_reconstructed == 0) and (fp32_val != 0)

        results.append({
            "name": name,
            "fp32": float(fp32_val),
            "fp16": float(fp16_val),
            "fp16_error": fp16_err,
            "fp16_overflow": fp16_overflow,
            "fp16_underflow": fp16_underflow,
            "bf16": float(bf16_reconstructed),
            "bf16_error": bf16_err,
            "bf16_overflow": bf16_overflow,
            "bf16_underflow": bf16_underflow,
        })

    return results


def precision_at_different_magnitudes():
    """Show that FP16 is more precise near 1.0 (10 mantissa bits vs 7)
    but BF16 never overflows where FP16 does (8 exp bits = FP32 range)."""
    results = []
    for exp in range(-6, 6):
        base = 10.0 ** exp
        fp32_val = np.float32(base + base * 0.001)

        fp16_val = np.float16(fp32_val)
        raw = np.array([fp32_val]).view(np.uint32)[0]
        bf16_raw = int((raw >> 16).astype(np.uint16))
        bf16_val = np.array([bf16_raw << 16], dtype=np.uint32).view(np.float32)[0]

        fp16_rel = abs(float(fp32_val) - float(fp16_val)) / (abs(float(fp32_val)) + 1e-45)
        bf16_rel = abs(float(fp32_val) - float(bf16_val)) / (abs(float(fp32_val)) + 1e-45)

        results.append({
            "magnitude": f"1e{exp}",
            "fp16_rel_error": fp16_rel,
            "bf16_rel_error": bf16_rel,
            "fp16_overflow": np.isinf(fp16_val),
            "winner": "FP16" if fp16_rel < bf16_rel and not np.isinf(fp16_val) else "BF16",
        })
    return results


# =============================================================================
# DEMO
# =============================================================================

def demo():
    print("=" * 70)
    print("MIXED PRECISION TRAINING FROM FIRST PRINCIPLES")
    print("=" * 70)

    # --- Part 1: Format comparison ---
    print("\n" + "=" * 70)
    print("PART 1: IEEE 754 Floating-Point Formats")
    print("=" * 70)

    formats = compare_formats()
    print(f"\n{'Format':<8} {'Bits':>5} {'Exp':>4} {'Mant':>5} {'Max Value':>14} "
          f"{'Min Normal':>14} {'Epsilon':>12} {'Digits':>7}")
    print("-" * 75)
    for f in formats:
        print(f"{f['name']:<8} {f['total_bits']:>5} {f['exp_bits']:>4} "
              f"{f['mant_bits']:>5} {f['max_value']:>14.4e} "
              f"{f['min_normal']:>14.4e} {f['epsilon']:>12.4e} {f['decimal_digits']:>7}")

    val = 3.14159
    print(f"\nBit representation of {val}:")
    for fmt, label in [("fp32", "FP32"), ("fp16", "FP16"), ("bf16", "BF16")]:
        s, e, m = float_to_bits(val, fmt)
        print(f"  {label}: sign={s} exp={e} mant={m}")

    # --- Part 2: Precision loss ---
    print("\n" + "=" * 70)
    print("PART 2: Precision Loss Analysis")
    print("=" * 70)

    grads = simulate_gradient_histogram()
    underflow = analyze_underflow(grads)
    print(f"\nGradient underflow analysis ({underflow['total_params']} parameters):")
    print(f"  Zeros in FP32:         {underflow['zeros_fp32']}")
    print(f"  Zeros in FP16:         {underflow['zeros_fp16']}")
    print(f"  Underflowed to zero:   {underflow['underflowed']} "
          f"({underflow['pct_underflowed']:.1f}%)")
    print(f"  Below FP16 min (6e-8): {underflow['below_fp16_min']}")

    losses = np.array([100, 1000, 10000, 50000, 65504, 65505, 100000], dtype=np.float32)
    overflow = analyze_overflow(losses)
    print(f"\nLoss overflow analysis:")
    print(f"  FP16 max: {overflow['fp16_max']}")
    print(f"  Values tested: {list(losses)}")
    print(f"  Overflowed: {overflow['overflowed']} / {overflow['total']}")

    # --- Part 3: Loss scaling ---
    print("\n" + "=" * 70)
    print("PART 3: Dynamic Loss Scaling")
    print("=" * 70)

    sim = simulate_training_with_scaling()
    no_scale_drift = abs(sim["no_scaling"][-1] - sim["no_scaling"][0])
    scaled_drift = abs(sim["with_scaling"][-1] - sim["with_scaling"][0])
    print(f"\n200-step training simulation with tiny gradients:")
    print(f"  Without scaling — total weight change: {no_scale_drift:.8f}")
    print(f"  With scaling    — total weight change: {scaled_drift:.8f}")
    print(f"  Final scale factor: {sim['scale_values'][-1]:.0f}")

    overflows = sum(1 for ev, _ in DynamicLossScaler(init_scale=2**10,
                    growth_interval=20).history if ev == "overflow")
    scaler = DynamicLossScaler(init_scale=2**10, growth_interval=20)
    # Re-run to track overflow events
    rng = np.random.RandomState(42)
    overflow_count = 0
    for step in range(200):
        grad = np.float32(rng.normal(0, 1e-5))
        if step > 100:
            grad *= np.float32(0.01)
        scaled_grad = np.float16(grad * scaler.scale)
        grads_arr, skip = scaler.update([np.array([scaled_grad])])
        if skip:
            overflow_count += 1
    print(f"  Overflow events (skipped steps): {overflow_count}")
    print(f"  Scale adaptation: 2^10 = 1024 -> {scaler.scale:.0f}")

    # --- Part 4: Matmul precision ---
    print("\n" + "=" * 70)
    print("PART 4: Mixed Precision Matrix Multiplication")
    print("=" * 70)

    results = benchmark_matmul_precision(sizes=(32, 64, 128))
    print(f"\n{'Size':>6} {'Mode':<30} {'Max Abs Err':>12} {'Max Rel Err':>12} "
          f"{'Mean Rel Err':>13}")
    print("-" * 76)
    for r in results:
        print(f"{r['size']:>6} {r['mode']:<30} {r['max_abs_error']:>12.6e} "
              f"{r['max_rel_error']:>12.6e} {r['mean_rel_error']:>13.6e}")

    print("\nKey insight: FP16 with FP32 accumulator has ~100x less error than pure FP16.")
    print("This is exactly what GPU tensor cores do — multiply in FP16, accumulate in FP32.")

    # --- Part 5: BF16 vs FP16 ---
    print("\n" + "=" * 70)
    print("PART 5: BFloat16 vs Float16 Comparison")
    print("=" * 70)

    comparison = range_precision_comparison()
    print(f"\n{'Value':<20} {'FP32':>14} {'FP16':>14} {'FP16 err':>10} "
          f"{'BF16':>14} {'BF16 err':>10} {'Issues':>20}")
    print("-" * 106)
    for r in comparison:
        issues = []
        if r["fp16_overflow"]:
            issues.append("FP16 overflow!")
        if r["fp16_underflow"]:
            issues.append("FP16 underflow!")
        if r["bf16_overflow"]:
            issues.append("BF16 overflow!")
        if r["bf16_underflow"]:
            issues.append("BF16 underflow!")
        issue_str = ", ".join(issues) if issues else "OK"
        print(f"{r['name']:<20} {r['fp32']:>14.6e} {r['fp16']:>14.6e} "
              f"{r['fp16_error']:>10.2e} {r['bf16']:>14.6e} "
              f"{r['bf16_error']:>10.2e} {issue_str:>20}")

    mag = precision_at_different_magnitudes()
    print(f"\nPrecision by magnitude (relative error for value + 0.1%):")
    print(f"{'Magnitude':<12} {'FP16 RelErr':>14} {'BF16 RelErr':>14} {'Winner':>8}")
    print("-" * 50)
    for m in mag:
        fp16_str = f"{m['fp16_rel_error']:.6e}" if not m["fp16_overflow"] else "OVERFLOW"
        print(f"{m['magnitude']:<12} {fp16_str:>14} {m['bf16_rel_error']:>14.6e} "
              f"{m['winner']:>8}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
  FP16 (float16):  5 exp + 10 mantissa → precise near 1.0, but overflows > 65504
  BF16 (bfloat16): 8 exp +  7 mantissa → same range as FP32, less precision

  For training:
  • BF16 is preferred when available — no loss scaling needed (same range as FP32)
  • FP16 requires loss scaling to prevent gradient underflow
  • Both use FP32 accumulation in matmuls for accuracy
  • Master weights always stay in FP32

  The mixed-precision recipe:
  1. Keep master weights in FP32
  2. Cast to FP16/BF16 for forward/backward (fast on tensor cores)
  3. If FP16: scale loss up, check for inf, scale gradients down
  4. Update master weights in FP32
""")


if __name__ == "__main__":
    demo()
