"""
Memory Optimization — PyTorch Implementation
=============================================

Tools for reducing GPU memory consumption during training:
- Gradient checkpointing (trade compute for memory)
- Activation memory profiling
- Selective checkpointing
- CPU offloading of optimizer states

These techniques are essential for training large models that would
otherwise exceed GPU memory limits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field
import math


# =============================================================================
# Checkpointed Transformer Block
# =============================================================================

class CheckpointedTransformerBlock(nn.Module):
    """Transformer block that recomputes activations during backward pass.

    Standard transformer stores all intermediate activations (QKV projections,
    attention weights, FFN intermediates). With checkpointing, we only store
    the input — everything else is recomputed during backward.

    Memory savings: ~60-70% per block at the cost of ~33% more compute.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 use_checkpoint: bool = True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def _attn_block(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        return x + attn_out

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm2(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            x = checkpoint(self._attn_block, x, use_reentrant=False)
            x = checkpoint(self._ff_block, x, use_reentrant=False)
        else:
            x = self._attn_block(x)
            x = self._ff_block(x)
        return x


# =============================================================================
# Memory Profiler
# =============================================================================

@dataclass
class LayerMemoryStats:
    """Memory statistics for a single layer."""
    name: str
    param_bytes: int = 0
    activation_bytes: int = 0
    grad_bytes: int = 0
    peak_bytes: int = 0


class MemoryProfiler:
    """Hook-based memory profiler that tracks per-layer memory usage.

    Registers forward and backward hooks on every module to measure
    activation memory (output tensor sizes) and peak GPU memory.

    Works on CPU by tracking tensor sizes analytically (no cuda memory stats).
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.stats: Dict[str, LayerMemoryStats] = {}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def _tensor_bytes(self, t: torch.Tensor) -> int:
        return t.nelement() * t.element_size()

    def _forward_hook(self, name: str):
        def hook(module, input, output):
            stat = self.stats.setdefault(name, LayerMemoryStats(name=name))
            stat.param_bytes = sum(self._tensor_bytes(p) for p in module.parameters(recurse=False))
            if isinstance(output, torch.Tensor):
                stat.activation_bytes = self._tensor_bytes(output)
            elif isinstance(output, (tuple, list)):
                stat.activation_bytes = sum(
                    self._tensor_bytes(o) for o in output if isinstance(o, torch.Tensor)
                )
            if torch.cuda.is_available() and output.device.type == 'cuda' if isinstance(output, torch.Tensor) else False:
                stat.peak_bytes = torch.cuda.max_memory_allocated(output.device)
        return hook

    def _backward_hook(self, name: str):
        def hook(module, grad_input, grad_output):
            stat = self.stats.get(name)
            if stat is None:
                return
            if isinstance(grad_output, (tuple, list)):
                stat.grad_bytes = sum(
                    self._tensor_bytes(g) for g in grad_output if isinstance(g, torch.Tensor)
                )
            elif isinstance(grad_output, torch.Tensor):
                stat.grad_bytes = self._tensor_bytes(grad_output)
        return hook

    def attach(self):
        """Register hooks on all leaf modules."""
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:
                self._hooks.append(module.register_forward_hook(self._forward_hook(name)))
                self._hooks.append(module.register_full_backward_hook(self._backward_hook(name)))
        return self

    def detach(self):
        """Remove all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def summary(self, top_k: int = 10) -> str:
        """Return a formatted summary of memory usage by layer."""
        sorted_stats = sorted(self.stats.values(), key=lambda s: s.activation_bytes, reverse=True)
        lines = [f"{'Layer':<40} {'Params':>10} {'Activations':>12} {'Gradients':>10}"]
        lines.append("-" * 75)
        for stat in sorted_stats[:top_k]:
            lines.append(
                f"{stat.name:<40} "
                f"{stat.param_bytes / 1024:.1f} KB"
                f"{stat.activation_bytes / 1024:>10.1f} KB"
                f"{stat.grad_bytes / 1024:>10.1f} KB"
            )
        total_act = sum(s.activation_bytes for s in self.stats.values())
        total_param = sum(s.param_bytes for s in self.stats.values())
        lines.append("-" * 75)
        lines.append(f"Total activations: {total_act / 1024**2:.2f} MB | Total params: {total_param / 1024**2:.2f} MB")
        return "\n".join(lines)


# =============================================================================
# Activation Memory Estimator
# =============================================================================

class ActivationMemoryEstimator:
    """Estimate activation memory for a model without running it.

    Uses a dry-run with meta tensors (torch.Tensor on 'meta' device) to
    trace shapes through the model, then computes memory from shapes + dtypes.
    Falls back to analytical estimation if meta tensors are unavailable.
    """

    @staticmethod
    def estimate(model: nn.Module, input_shape: Tuple[int, ...],
                 dtype: torch.dtype = torch.float32) -> Dict[str, int]:
        """Estimate per-layer activation memory in bytes."""
        estimates = {}
        element_size = torch.tensor([], dtype=dtype).element_size()

        hooks = []
        def make_hook(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    estimates[name] = output.nelement() * element_size
                elif isinstance(output, (tuple, list)):
                    estimates[name] = sum(
                        o.nelement() * element_size for o in output if isinstance(o, torch.Tensor)
                    )
            return hook

        for name, module in model.named_modules():
            if len(list(module.children())) == 0:
                hooks.append(module.register_forward_hook(make_hook(name)))

        try:
            device = 'meta' if hasattr(torch, 'device') else 'cpu'
            try:
                x = torch.randn(input_shape, dtype=dtype, device=device)
                model.to(device)
                model(x)
            except (NotImplementedError, RuntimeError):
                x = torch.randn(input_shape, dtype=dtype)
                model.to('cpu')
                with torch.no_grad():
                    model(x)
        finally:
            for h in hooks:
                h.remove()

        return estimates

    @staticmethod
    def total_mb(estimates: Dict[str, int]) -> float:
        return sum(estimates.values()) / (1024 ** 2)


# =============================================================================
# Gradient Checkpoint Wrapper
# =============================================================================

class GradientCheckpointWrapper(nn.Module):
    """Generic wrapper that adds gradient checkpointing to any module.

    Wraps the forward pass of the given module so that intermediate
    activations are discarded and recomputed during backward.
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        if self.training:
            # checkpoint doesn't support kwargs directly — wrap in a lambda
            def run(*a):
                return self.module(*a, **kwargs)
            return checkpoint(run, *args, use_reentrant=False)
        return self.module(*args, **kwargs)


# =============================================================================
# Selective Checkpointer
# =============================================================================

class SelectiveCheckpointer:
    """Apply gradient checkpointing only to layers exceeding a memory threshold.

    Optimal strategy from Chen et al. (2016): checkpoint every sqrt(N) layers,
    reducing activation memory from O(N) to O(sqrt(N)).

    This implementation wraps the top-K memory-consuming layers.
    """

    def __init__(self, model: nn.Module, threshold_mb: float = 1.0):
        self.model = model
        self.threshold_bytes = int(threshold_mb * 1024 * 1024)

    def apply(self, input_shape: Tuple[int, ...]) -> nn.Module:
        """Wrap layers whose activations exceed the threshold."""
        estimates = ActivationMemoryEstimator.estimate(self.model, input_shape)
        wrapped_count = 0

        for name, module in list(self.model.named_children()):
            child_mem = sum(
                v for k, v in estimates.items() if k.startswith(name)
            )
            if child_mem > self.threshold_bytes:
                setattr(self.model, name, GradientCheckpointWrapper(module))
                wrapped_count += 1

        print(f"[SelectiveCheckpointer] Wrapped {wrapped_count} top-level modules "
              f"(threshold: {self.threshold_bytes / 1024**2:.1f} MB)")
        return self.model

    @staticmethod
    def apply_sqrt_n(model: nn.Module) -> nn.Module:
        """Checkpoint every sqrt(N) layers — theoretically optimal."""
        children = list(model.named_children())
        n = len(children)
        if n == 0:
            return model
        step = max(1, int(math.sqrt(n)))
        wrapped = 0
        for i, (name, module) in enumerate(children):
            if i % step == 0:
                setattr(model, name, GradientCheckpointWrapper(module))
                wrapped += 1
        print(f"[SelectiveCheckpointer] sqrt(N) strategy: wrapped {wrapped}/{n} layers (step={step})")
        return model


# =============================================================================
# CPU Offload Optimizer
# =============================================================================

class CPUOffloadOptimizer:
    """Keep optimizer states on CPU, move to GPU only during step().

    For Adam, optimizer states (m and v) are 2x the model size.
    Offloading them to CPU RAM frees GPU memory at the cost of
    PCIe transfer time during optimizer.step().

    Useful when GPU memory is the bottleneck and optimizer step time
    is a small fraction of total step time.
    """

    def __init__(self, params, optimizer_cls=torch.optim.Adam, **kwargs):
        self.gpu_params = list(params)
        self.cpu_copies = [p.data.detach().clone().cpu().float() for p in self.gpu_params]
        self.optimizer = optimizer_cls(self.cpu_copies, **kwargs)
        self.device = self.gpu_params[0].device if self.gpu_params else torch.device('cpu')

    def zero_grad(self):
        """Zero gradients on GPU parameters."""
        for p in self.gpu_params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        """Copy gradients to CPU, run optimizer step, copy params back."""
        for gpu_p, cpu_p in zip(self.gpu_params, self.cpu_copies):
            if gpu_p.grad is not None:
                cpu_p.grad = gpu_p.grad.detach().cpu().float()

        self.optimizer.step()

        for gpu_p, cpu_p in zip(self.gpu_params, self.cpu_copies):
            gpu_p.data.copy_(cpu_p.data.to(gpu_p.dtype))

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
