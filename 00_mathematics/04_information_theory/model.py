"""
Information Theory in PyTorch
=============================

PyTorch counterparts of implementation.py. torch works in nats (natural log);
the scratch functions default to bits (base 2). Divide nats by ln(2) to compare.

    entropy             -> Categorical(probs).entropy()
    joint/conditional   -> tensor ops on a joint table
    cross_entropy(p, q) -> -(p * log q).sum()
    kl_divergence       -> torch.distributions.kl_divergence / F.kl_div
    mutual_information  -> KL( p(x,y) || p(x) p(y) )
    cross_entropy_loss  -> F.cross_entropy (fused, stable log-softmax + NLL)

Watch out for F.kl_div: it expects *log-probabilities* for the first argument
and computes KL(target || input) — the reverse of the order its name suggests.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, kl_divergence

LN2 = math.log(2.0)


def entropy(p: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    return Categorical(probs=p).entropy() / math.log(base)


def joint_entropy(p_xy: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    return entropy(p_xy.flatten(), base)


def conditional_entropy(p_xy: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    """H(X|Y) = H(X, Y) - H(Y), with X indexing rows and Y columns (same as implementation.py)."""
    return joint_entropy(p_xy, base) - entropy(p_xy.sum(dim=0), base)


def cross_entropy(p: torch.Tensor, q: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    mask = p > 0
    return -(p[mask] * torch.log(q[mask])).sum() / math.log(base)


def kl(p: torch.Tensor, q: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    return kl_divergence(Categorical(probs=p), Categorical(probs=q)) / math.log(base)


def kl_via_functional(p: torch.Tensor, q: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    """KL(p || q) with F.kl_div: note input=log q, target=p."""
    return F.kl_div(q.log(), p, reduction="sum") / math.log(base)


def mutual_information(p_xy: torch.Tensor, base: float = 2.0) -> torch.Tensor:
    """I(X;Y) = KL( p(x,y) || p(x)p(y) )."""
    px = p_xy.sum(dim=1, keepdim=True)
    py = p_xy.sum(dim=0, keepdim=True)
    mask = p_xy > 0
    return (p_xy[mask] * torch.log(p_xy[mask] / (px * py)[mask])).sum() / math.log(base)


class SoftmaxRegression(nn.Module):
    """Linear classifier; its training loss is the cross-entropy H(labels, softmax(logits))."""

    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def decompose_cross_entropy(target_probs: torch.Tensor, logits: torch.Tensor):
    """
    H(p, q) = H(p) + KL(p || q), averaged over a batch.
    With one-hot targets H(p) = 0, so cross-entropy loss *is* KL to the labels.
    With soft targets (label smoothing, distillation) H(p) > 0 is a constant
    floor the loss can never go below.
    """
    log_q = F.log_softmax(logits, dim=-1)
    ce = -(target_probs * log_q).sum(-1).mean()
    h = -(target_probs * torch.log(target_probs.clamp_min(1e-300))).sum(-1).mean()
    kl_pq = F.kl_div(log_q, target_probs, reduction="batchmean")
    return ce, h, kl_pq


if __name__ == "__main__":
    p = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float64)
    q = torch.full((4,), 0.25, dtype=torch.float64)
    print(f"H(p)={entropy(p):.4f} bits  H(p,q)={cross_entropy(p, q):.4f}  KL={kl(p, q):.4f}")
