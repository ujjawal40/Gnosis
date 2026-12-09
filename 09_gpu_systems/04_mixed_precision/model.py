"""
Mixed Precision Training — PyTorch Implementation

Implements three mixed-precision training strategies:
1. Manual FP16 with master weights and loss scaling
2. Automatic Mixed Precision (AMP) via torch.cuda.amp
3. BFloat16 training (no loss scaling needed)

Plus tools for analyzing per-layer precision sensitivity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Simple CNN for experiments
# ---------------------------------------------------------------------------

class SimpleCNN(nn.Module):
    """Small CNN for CIFAR-10 mixed-precision experiments."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# 1. Manual Mixed Precision Trainer
# ---------------------------------------------------------------------------

class ManualMixedPrecisionTrainer:
    """Train with FP16 forward/backward and FP32 master weights.

    The classic recipe before AMP existed:
    - Keep a master copy of weights in FP32
    - Cast to FP16 for forward and backward
    - Scale the loss to prevent gradient underflow in FP16
    - Unscale gradients, check for inf/nan, update FP32 master weights
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        init_scale: float = 2.0 ** 16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = next(model.parameters()).device

        self.master_params: list[torch.Tensor] = []
        self.fp16_params: list[torch.Tensor] = []
        for p in model.parameters():
            master = p.data.float().clone()
            self.master_params.append(master)
            self.fp16_params.append(p)

        self.scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._steps_since_last_growth = 0

    def _copy_master_to_fp16(self):
        for master, fp16 in zip(self.master_params, self.fp16_params):
            fp16.data.copy_(master.half())

    def train_step(self, inputs: torch.Tensor, targets: torch.Tensor,
                   criterion: nn.Module) -> dict:
        self._copy_master_to_fp16()

        with torch.no_grad():
            pass
        outputs = self.model(inputs.half() if inputs.is_floating_point() else inputs)
        loss = criterion(outputs.float(), targets)

        scaled_loss = loss * self.scale
        self.optimizer.zero_grad()
        scaled_loss.backward()

        found_inf = False
        for p in self.fp16_params:
            if p.grad is not None:
                p.grad.data.div_(self.scale)
                if torch.isinf(p.grad).any() or torch.isnan(p.grad).any():
                    found_inf = True
                    break

        if found_inf:
            self.scale *= self.backoff_factor
            self._steps_since_last_growth = 0
            return {"loss": loss.item(), "scale": self.scale, "skipped": True}

        for master, fp16 in zip(self.master_params, self.fp16_params):
            if fp16.grad is not None:
                master.grad = fp16.grad.data.float()

        old_params = [p.data.clone() for p in self.optimizer.param_groups[0]["params"]]
        for i, master in enumerate(self.master_params):
            self.optimizer.param_groups[0]["params"][i].data = master
        self.optimizer.step()
        for i, master in enumerate(self.master_params):
            self.master_params[i] = self.optimizer.param_groups[0]["params"][i].data.clone()
            self.optimizer.param_groups[0]["params"][i].data = old_params[i]

        self._steps_since_last_growth += 1
        if self._steps_since_last_growth >= self.growth_interval:
            self.scale *= self.growth_factor
            self._steps_since_last_growth = 0

        return {"loss": loss.item(), "scale": self.scale, "skipped": False}


# ---------------------------------------------------------------------------
# 2. AMP Trainer (the modern way)
# ---------------------------------------------------------------------------

class AMPTrainer:
    """Automatic Mixed Precision using torch.cuda.amp.

    autocast selects FP16 for ops that benefit (matmul, conv) and keeps
    FP32 for ops that need it (softmax, layernorm, loss). GradScaler
    handles dynamic loss scaling automatically.
    """

    def __init__(self, model: nn.Module, optimizer: Optimizer,
                 device: Optional[torch.device] = None):
        self.model = model
        self.optimizer = optimizer
        self.device = device or next(model.parameters()).device

        use_cuda = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(enabled=use_cuda)
        self.amp_dtype = torch.float16 if use_cuda else torch.bfloat16
        self.device_type = self.device.type

    def train_step(self, inputs: torch.Tensor, targets: torch.Tensor,
                   criterion: nn.Module) -> dict:
        self.optimizer.zero_grad()

        with torch.amp.autocast(device_type=self.device_type, dtype=self.amp_dtype):
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)

        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {
            "loss": loss.item(),
            "scale": self.scaler.get_scale(),
        }


# ---------------------------------------------------------------------------
# 3. BFloat16 Trainer
# ---------------------------------------------------------------------------

class BF16Trainer:
    """BFloat16 training — same exponent range as FP32, no loss scaling needed.

    BF16 has 8 exponent bits (like FP32) so it can represent the same range
    of values, avoiding underflow/overflow. The tradeoff is only 7 mantissa
    bits (vs 23 for FP32), giving less precision.
    """

    def __init__(self, model: nn.Module, optimizer: Optimizer,
                 device: Optional[torch.device] = None):
        self.model = model
        self.optimizer = optimizer
        self.device = device or next(model.parameters()).device
        self.device_type = self.device.type

    def train_step(self, inputs: torch.Tensor, targets: torch.Tensor,
                   criterion: nn.Module) -> dict:
        self.optimizer.zero_grad()

        with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16):
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)

        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item()}


# ---------------------------------------------------------------------------
# 4. Mixed Precision Analyzer
# ---------------------------------------------------------------------------

class MixedPrecisionAnalyzer:
    """Analyze which layers are sensitive to reduced precision.

    Hooks into every layer to measure:
    - Activation range (min, max, % of values that would underflow in FP16)
    - Gradient magnitude (mean, max, % that would underflow in FP16)

    Layers with large dynamic range or tiny gradients are precision-sensitive.
    """

    FP16_MIN_NORMAL = 6.1e-5
    FP16_MAX = 65504.0

    def __init__(self, model: nn.Module):
        self.model = model
        self.activation_stats: dict[str, dict] = {}
        self.gradient_stats: dict[str, dict] = {}
        self._hooks: list = []

    def _activation_hook(self, name: str):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor) and output.is_floating_point():
                data = output.detach().float()
                abs_data = data.abs()
                self.activation_stats[name] = {
                    "min": abs_data[abs_data > 0].min().item() if (abs_data > 0).any() else 0.0,
                    "max": abs_data.max().item(),
                    "mean": abs_data.mean().item(),
                    "underflow_pct": (abs_data[abs_data > 0] < self.FP16_MIN_NORMAL).float().mean().item() * 100 if (abs_data > 0).any() else 0.0,
                    "overflow_pct": (abs_data > self.FP16_MAX).float().mean().item() * 100,
                }
        return hook

    def attach(self):
        """Register forward hooks on all leaf modules."""
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0 and name:
                h = module.register_forward_hook(self._activation_hook(name))
                self._hooks.append(h)

    def collect_gradient_stats(self):
        """Call after backward() to gather gradient statistics."""
        for name, p in self.model.named_parameters():
            if p.grad is not None:
                g = p.grad.detach().float().abs()
                self.gradient_stats[name] = {
                    "mean": g.mean().item(),
                    "max": g.max().item(),
                    "underflow_pct": (g[g > 0] < self.FP16_MIN_NORMAL).float().mean().item() * 100 if (g > 0).any() else 0.0,
                }

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def report(self) -> str:
        lines = ["\n=== Mixed Precision Sensitivity Report ===\n"]

        if self.activation_stats:
            lines.append("Activation Analysis (layers with FP16 risk):")
            lines.append(f"  {'Layer':<40} {'Range':>12} {'Underflow%':>10} {'Overflow%':>10}")
            lines.append("  " + "-" * 72)
            for name, s in sorted(self.activation_stats.items()):
                if s["underflow_pct"] > 1.0 or s["overflow_pct"] > 0.0:
                    rng = f"[{s['min']:.2e}, {s['max']:.2e}]"
                    lines.append(f"  {name:<40} {rng:>12} {s['underflow_pct']:>9.1f}% {s['overflow_pct']:>9.1f}%")

        if self.gradient_stats:
            lines.append("\nGradient Analysis (params with FP16 underflow risk):")
            lines.append(f"  {'Parameter':<40} {'Mean':>12} {'Max':>12} {'Underflow%':>10}")
            lines.append("  " + "-" * 74)
            for name, s in sorted(self.gradient_stats.items()):
                if s["underflow_pct"] > 5.0:
                    lines.append(f"  {name:<40} {s['mean']:>12.2e} {s['max']:>12.2e} {s['underflow_pct']:>9.1f}%")

        if len(lines) == 1:
            lines.append("  No precision-sensitive layers detected.")

        return "\n".join(lines)
