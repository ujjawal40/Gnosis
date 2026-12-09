"""
Custom GPU Kernels in Triton + PyTorch

Implements fundamental GPU kernels using OpenAI Triton, the modern
GPU kernel language that compiles to PTX. Each kernel includes:
  1. The Triton kernel (@triton.jit)
  2. A PyTorch autograd wrapper for seamless integration
  3. A reference PyTorch implementation for correctness verification

Kernels implemented:
  - Vector Addition: the "hello world" of GPU programming
  - Fused Softmax: single-pass online softmax (max, exp, sum, normalize)
  - Tiled Matrix Multiplication: blocked GEMM with configurable tile size
  - Fused Layer Normalization: mean, var, normalize, scale, shift in one kernel

If Triton is not installed, all classes remain importable and fall back
to pure PyTorch implementations with an informational warning.
"""

import torch
import torch.nn as nn
import warnings

# --- Triton availability check ---
TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    warnings.warn(
        "Triton not available — falling back to PyTorch implementations. "
        "Install with: pip install triton>=2.1.0 (requires NVIDIA GPU with CUDA)."
    )


# ============================================================
# KERNEL 1: Vector Addition — the GPU "hello world"
# ============================================================

if TRITON_AVAILABLE:
    @triton.jit
    def _vector_add_kernel(
        x_ptr, y_ptr, out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Each program instance processes BLOCK_SIZE elements."""
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)


class TritonVectorAdd(torch.autograd.Function):
    """Autograd wrapper for Triton vector addition."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert x.shape == y.shape and x.is_cuda, "Inputs must be same-shape CUDA tensors"
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone(), grad_output.clone()


def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Add two tensors using a custom Triton kernel (or PyTorch fallback)."""
    if TRITON_AVAILABLE and x.is_cuda:
        return TritonVectorAdd.apply(x, y)
    return x + y


def vector_add_reference(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch implementation for correctness checking."""
    return x + y


# ============================================================
# KERNEL 2: Fused Softmax — single-pass online algorithm
# ============================================================

if TRITON_AVAILABLE:
    @triton.jit
    def _softmax_kernel(
        input_ptr, output_ptr,
        n_cols,
        input_row_stride,
        output_row_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Fused softmax over the last dimension of a 2D tensor.
        Each program handles one row. Uses the online softmax trick:
        single pass to find max, then exp and sum, then normalize.
        """
        row_idx = tl.program_id(0)
        row_start = row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Load row
        row = tl.load(input_ptr + row_start + col_offsets, mask=mask, other=float('-inf'))

        # Numerically stable softmax: subtract max, exp, normalize
        row_max = tl.max(row, axis=0)
        numerator = tl.exp(row - row_max)
        denominator = tl.sum(numerator, axis=0)
        result = numerator / denominator

        out_start = row_idx * output_row_stride
        tl.store(output_ptr + out_start + col_offsets, result, mask=mask)


class TritonSoftmax(torch.autograd.Function):
    """Autograd wrapper for Triton fused softmax."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        assert x.is_cuda and x.ndim == 2, "Input must be a 2D CUDA tensor"
        n_rows, n_cols = x.shape
        # BLOCK_SIZE must be power of 2 >= n_cols for Triton
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        out = torch.empty_like(x)
        _softmax_kernel[(n_rows,)](
            x, out,
            n_cols,
            x.stride(0), out.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (out,) = ctx.saved_tensors
        # d softmax_i / d x_j = softmax_i * (delta_ij - softmax_j)
        # => grad_input = out * (grad_output - sum(grad_output * out, dim=-1, keepdim=True))
        sum_term = (grad_output * out).sum(dim=-1, keepdim=True)
        return out * (grad_output - sum_term)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """Fused softmax using Triton kernel (or PyTorch fallback)."""
    if TRITON_AVAILABLE and x.is_cuda and x.ndim == 2:
        return TritonSoftmax.apply(x)
    return torch.softmax(x, dim=-1)


def softmax_reference(x: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch implementation."""
    return torch.softmax(x, dim=-1)


# ============================================================
# KERNEL 3: Tiled Matrix Multiplication
# ============================================================

if TRITON_AVAILABLE:
    @triton.jit
    def _matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Tiled GEMM: C[M,N] = A[M,K] @ B[K,N].
        Each program computes a BLOCK_M x BLOCK_N tile of C by iterating
        over K in BLOCK_K chunks, accumulating partial sums in registers.
        This reduces global memory reads by factor BLOCK_K.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        # Tile start indices
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        # Pointers to first tiles of A and B
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        # Accumulator in float32 for numerical stability
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            k_offsets = k_start + offs_k
            a_mask = (offs_m[:, None] < M) & (k_offsets[None, :] < K)
            b_mask = (k_offsets[:, None] < K) & (offs_n[None, :] < N)

            a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)

            acc += tl.dot(a_tile, b_tile)

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        # Write result
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc.to(tl.float32), mask=c_mask)


class TritonMatmul(torch.autograd.Function):
    """Autograd wrapper for Triton tiled matrix multiplication."""

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        assert a.is_cuda and b.is_cuda, "Inputs must be CUDA tensors"
        assert a.ndim == 2 and b.ndim == 2, "Inputs must be 2D"
        assert a.shape[1] == b.shape[0], f"Shape mismatch: {a.shape} @ {b.shape}"

        M, K = a.shape
        _, N = b.shape
        c = torch.empty((M, N), device=a.device, dtype=torch.float32)

        BM, BN, BK = TritonMatmul.BLOCK_M, TritonMatmul.BLOCK_N, TritonMatmul.BLOCK_K
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)

        _matmul_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        ctx.save_for_backward(a, b)
        return c

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        grad_a = grad_output @ b.T
        grad_b = a.T @ grad_output
        return grad_a, grad_b


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix multiply using Triton tiled kernel (or PyTorch fallback)."""
    if TRITON_AVAILABLE and a.is_cuda:
        return TritonMatmul.apply(a, b)
    return a @ b


def matmul_reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch implementation."""
    return a.float() @ b.float()


# ============================================================
# KERNEL 4: Fused Layer Normalization
# ============================================================

if TRITON_AVAILABLE:
    @triton.jit
    def _layernorm_kernel(
        x_ptr, weight_ptr, bias_ptr, out_ptr,
        N,
        eps,
        x_row_stride,
        out_row_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Fused LayerNorm over the last dimension.
        Single kernel: compute mean, variance, normalize, scale, shift.
        Avoids 5 separate global memory round-trips.
        """
        row_idx = tl.program_id(0)
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < N

        # Load row
        x_start = row_idx * x_row_stride
        x = tl.load(x_ptr + x_start + offsets, mask=mask, other=0.0)

        # Mean
        mean = tl.sum(x, axis=0) / N

        # Variance
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / N

        # Normalize
        inv_std = 1.0 / tl.sqrt(var + eps)
        normed = (x - mean) * inv_std

        # Scale and shift
        w = tl.load(weight_ptr + offsets, mask=mask, other=1.0)
        b = tl.load(bias_ptr + offsets, mask=mask, other=0.0)
        result = normed * w + b

        out_start = row_idx * out_row_stride
        tl.store(out_ptr + out_start + offsets, result, mask=mask)


class TritonLayerNorm(nn.Module):
    """
    Fused Layer Normalization using a Triton kernel.

    Standard LayerNorm requires 5 global memory passes:
        1. Read x, compute mean
        2. Read x, compute variance
        3. Read x, normalize
        4. Read weight, scale
        5. Read bias, shift
    This fused kernel does it all in a single pass.
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (TRITON_AVAILABLE and x.is_cuda):
            return torch.nn.functional.layer_norm(
                x, (self.normalized_shape,), self.weight, self.bias, self.eps
            )

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.normalized_shape)
        n_rows, N = x_2d.shape
        out = torch.empty_like(x_2d)
        BLOCK_SIZE = triton.next_power_of_2(N)

        _layernorm_kernel[(n_rows,)](
            x_2d, self.weight, self.bias, out,
            N, self.eps,
            x_2d.stride(0), out.stride(0),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(orig_shape)


class ReferenceLayerNorm(nn.Module):
    """Reference PyTorch LayerNorm for correctness checking."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


# ============================================================
# Correctness verification utility
# ============================================================

def verify_all_kernels(device: str = 'cuda', atol: float = 1e-4):
    """Run all kernels and compare against reference implementations."""
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available — running reference implementations only.")
        device = 'cpu'

    use_triton = TRITON_AVAILABLE and device == 'cuda'
    print(f"Device: {device} | Triton: {'enabled' if use_triton else 'disabled (CPU fallback)'}\n")

    # 1. Vector Add
    x = torch.randn(8192, device=device)
    y = torch.randn(8192, device=device)
    out = vector_add(x, y)
    ref = vector_add_reference(x, y)
    err = (out - ref).abs().max().item()
    print(f"Vector Add      — max error: {err:.2e}  {'PASS' if err < atol else 'FAIL'}")

    # 2. Softmax
    x = torch.randn(128, 256, device=device)
    out = fused_softmax(x)
    ref = softmax_reference(x)
    err = (out - ref).abs().max().item()
    print(f"Fused Softmax   — max error: {err:.2e}  {'PASS' if err < atol else 'FAIL'}")

    # 3. Matmul
    a = torch.randn(256, 128, device=device)
    b = torch.randn(128, 256, device=device)
    out = triton_matmul(a, b)
    ref = matmul_reference(a, b)
    err = (out - ref).abs().max().item()
    print(f"Tiled Matmul    — max error: {err:.2e}  {'PASS' if err < 1e-2 else 'FAIL'}")

    # 4. LayerNorm
    x = torch.randn(64, 512, device=device)
    triton_ln = TritonLayerNorm(512).to(device)
    ref_ln = ReferenceLayerNorm(512).to(device)
    ref_ln.ln.weight.data.copy_(triton_ln.weight.data)
    ref_ln.ln.bias.data.copy_(triton_ln.bias.data)
    out = triton_ln(x)
    ref = ref_ln(x)
    err = (out - ref).abs().max().item()
    print(f"Fused LayerNorm — max error: {err:.2e}  {'PASS' if err < atol else 'FAIL'}")

    print("\nAll kernel correctness checks complete.")


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    verify_all_kernels(device=device)
