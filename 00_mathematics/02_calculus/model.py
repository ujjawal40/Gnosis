"""
Calculus in PyTorch: autograd, Jacobians, Hessians
==================================================

implementation.py builds a scalar autograd engine (`Value`) plus numerical
differentiation. This file gives the PyTorch counterparts:

    Value.backward()          -> tensor.backward() / torch.autograd.grad
    numerical_gradient        -> grad_of (reverse mode, exact to float precision)
    numerical_jacobian        -> torch.func.jacrev
    numerical_hessian         -> torch.func.hessian
    gradient_descent_autograd -> TorchGradientDescent (nn.Module params + optim.SGD)

The main conceptual difference: `Value` builds a graph of *scalars* (one Python
object per number), torch builds a graph of *tensors*, so one node can stand
for millions of operations. The chain-rule bookkeeping is identical.
"""

from typing import Callable

import torch
import torch.nn as nn
from torch.func import hessian, jacrev


def grad_of(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Gradient of scalar f at x via reverse-mode autodiff."""
    x = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f(x), x)
    return g


def jacobian_of(F: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Jacobian J[i, j] = dF_i/dx_j (one reverse pass per output row, vmapped)."""
    return jacrev(F)(x)


def hessian_of(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Hessian H[i, j] = d2f/dx_i dx_j (forward-over-reverse)."""
    return hessian(f)(x)


def second_derivative(f: Callable[[torch.Tensor], torch.Tensor], x: float) -> float:
    """
    Higher-order derivatives come for free with create_graph=True: the backward
    pass is itself recorded, so it can be differentiated again. The scratch
    `Value` engine cannot do this (its backward closures are not traced).
    """
    t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (dy,) = torch.autograd.grad(f(t), t, create_graph=True)
    (d2y,) = torch.autograd.grad(dy, t)
    return d2y.item()


class ScalarExpression(nn.Module):
    """
    The neuron used in implementation.py's autograd demo:
        out = tanh(x1*w1 + x2*w2 + b)
    written as an nn.Module so its gradients land in .grad like any network.
    """

    def __init__(self, w1: float, w2: float, b: float):
        super().__init__()
        self.w1 = nn.Parameter(torch.tensor(w1, dtype=torch.float64))
        self.w2 = nn.Parameter(torch.tensor(w2, dtype=torch.float64))
        self.b = nn.Parameter(torch.tensor(b, dtype=torch.float64))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x1 * self.w1 + x2 * self.w2 + self.b)


class TorchGradientDescent:
    """Minimize f(params) with plain SGD, recording the trajectory."""

    def __init__(self, f: Callable[[torch.Tensor], torch.Tensor], x0, lr: float = 0.1):
        self.f = f
        self.x = nn.Parameter(torch.tensor(x0, dtype=torch.float64))
        self.opt = torch.optim.SGD([self.x], lr=lr)

    def run(self, num_steps: int):
        trajectory = [self.x.detach().clone()]
        losses = []
        for _ in range(num_steps):
            self.opt.zero_grad()
            loss = self.f(self.x)
            loss.backward()
            self.opt.step()
            trajectory.append(self.x.detach().clone())
            losses.append(loss.item())
        return torch.stack(trajectory), losses


if __name__ == "__main__":
    f = lambda v: v[0] ** 2 * v[1] + torch.sin(v[1])
    x = torch.tensor([1.5, -0.5], dtype=torch.float64)
    print("grad:", grad_of(f, x).numpy())
    print("hessian:\n", hessian_of(f, x).numpy())
    print("d2/dx2 x^3 at 2:", second_derivative(lambda t: t ** 3, 2.0))
