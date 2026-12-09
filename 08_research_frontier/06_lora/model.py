"""
LoRA (Low-Rank Adaptation) — PyTorch Implementation

Implements LoRA (Hu et al., 2021) and DoRA (Liu et al., 2024) for
parameter-efficient fine-tuning. Wraps existing Linear layers with
low-rank adapters, freezing the base weights and training only the
small A and B matrices.

Key idea: instead of updating W (d_out x d_in), learn delta_W = B @ A
where B is (d_out x r) and A is (r x d_in), with r << min(d_out, d_in).
This reduces trainable parameters from d_out * d_in to r * (d_out + d_in).
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Core LoRA Linear layer
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Linear layer with low-rank adaptation.

    Forward: h = W @ x + bias + (alpha / rank) * dropout(B @ A @ x)

    A is initialized with Kaiming uniform (so the adapter starts with
    signal), B is initialized to zeros (so the adapter starts as identity
    — delta_W = 0 at init).
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        d_out, d_in = base_linear.weight.shape

        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Freeze base weights
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        if self.merged:
            return base_out
        lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base_out + self.scaling * lora_out

    def merge(self):
        """Fold LoRA weights into base for zero-overhead inference."""
        if not self.merged:
            self.base_linear.weight.data += self.scaling * (self.lora_B @ self.lora_A)
            self.merged = True

    def unmerge(self):
        """Unfold LoRA weights from base for continued training."""
        if self.merged:
            self.base_linear.weight.data -= self.scaling * (self.lora_B @ self.lora_A)
            self.merged = False


# ---------------------------------------------------------------------------
# DoRA (Weight-Decomposed Low-Rank Adaptation)
# ---------------------------------------------------------------------------

class DoRALinear(nn.Module):
    """DoRA: decomposes weight into magnitude and direction, applying
    LoRA only to the direction component.

    W' = m * (W + delta_W) / ||W + delta_W||_col

    where m is a learnable per-output magnitude vector and delta_W = B @ A.
    This separates "how much" from "which direction", improving stability.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.rank = rank
        self.scaling = alpha / rank

        d_out, d_in = base_linear.weight.shape

        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Learnable magnitude vector (initialized from base weight norms)
        with torch.no_grad():
            col_norms = base_linear.weight.norm(dim=1)
        self.magnitude = nn.Parameter(col_norms.clone())

        base_linear.weight.requires_grad_(False)
        if base_linear.bias is not None:
            base_linear.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta_W = self.scaling * (self.lora_B @ self.lora_A)
        W_prime = self.base_linear.weight + delta_W

        # Normalize columns (output dimension), scale by learned magnitude
        col_norms = W_prime.norm(dim=1, keepdim=True).clamp(min=1e-8)
        W_normalized = W_prime / col_norms
        W_final = self.magnitude.unsqueeze(1) * W_normalized

        out = self.lora_dropout(x) @ W_final.T
        if self.base_linear.bias is not None:
            out = out + self.base_linear.bias
        return out


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: Optional[list[str]] = None,
    use_dora: bool = False,
) -> nn.Module:
    """Replace target Linear layers with LoRA (or DoRA) wrappers.

    Args:
        model: base model (modified in-place)
        rank: LoRA rank
        alpha: scaling factor
        dropout: dropout on adapter input
        target_modules: list of substrings to match layer names against.
            If None, targets all Linear layers.
        use_dora: if True, use DoRALinear instead of LoRALinear
    """
    LayerClass = DoRALinear if use_dora else LoRALinear
    replaced = []

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if target_modules is not None:
            if not any(t in name for t in target_modules):
                continue

        parent_name, _, attr_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        lora_layer = LayerClass(module, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, attr_name, lora_layer)
        replaced.append(name)

    print(f"Applied {'DoRA' if use_dora else 'LoRA'} (rank={rank}) to {len(replaced)} layers: {replaced}")
    return model


def merge_lora(model: nn.Module):
    """Merge all LoRA adapters into base weights for inference."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora(model: nn.Module):
    """Unmerge all LoRA adapters for continued training."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()


def count_parameters(model: nn.Module) -> dict:
    """Count total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    result = {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100.0 * trainable / max(total, 1),
    }

    print(f"Parameters: {total:,} total | {trainable:,} trainable "
          f"({result['trainable_pct']:.2f}%) | {frozen:,} frozen")
    return result


# ---------------------------------------------------------------------------
# LoRAModel wrapper
# ---------------------------------------------------------------------------

@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: Optional[list[str]] = None
    use_dora: bool = False


class LoRAModel(nn.Module):
    """Wrapper that manages LoRA adapters on a base model.

    Usage:
        base = SomeModel()
        lora_model = LoRAModel(base, LoRAConfig(rank=8))
        # Train lora_model — only adapter params are updated
        lora_model.merge()   # fold for inference
        lora_model.unmerge() # unfold for more training
    """

    def __init__(self, base_model: nn.Module, config: LoRAConfig):
        super().__init__()
        self.config = config
        self.model = base_model

        apply_lora(
            self.model,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
            target_modules=config.target_modules,
            use_dora=config.use_dora,
        )

        self._param_info = count_parameters(self.model)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def merge(self):
        merge_lora(self.model)

    def unmerge(self):
        unmerge_lora(self.model)

    def get_lora_state_dict(self) -> dict:
        """Return only the LoRA adapter weights (for lightweight saving)."""
        state = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                state[name] = param.data.clone()
        return state

    def load_lora_state_dict(self, state_dict: dict):
        """Load LoRA adapter weights."""
        model_dict = dict(self.model.named_parameters())
        for name, tensor in state_dict.items():
            if name in model_dict:
                model_dict[name].data.copy_(tensor)

    @property
    def trainable_params(self) -> int:
        return self._param_info["trainable"]

    @property
    def total_params(self) -> int:
        return self._param_info["total"]

    @property
    def compression_ratio(self) -> float:
        return self._param_info["total"] / max(self._param_info["trainable"], 1)
