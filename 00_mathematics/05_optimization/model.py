"""
Optimization in PyTorch
=======================

implementation.py writes every optimizer as an explicit NumPy update rule fed
by a hand-derived gradient. Here the same test functions are written once in
torch, autograd supplies the gradient, and torch.optim supplies the update.

Equivalences (constant learning rate):
    gradient_descent        == optim.SGD(lr)
    momentum_gd (classical) == optim.SGD(lr, momentum=beta)
        scratch:  v <- beta*v - lr*g;  x <- x + v
        torch:    b <- beta*b + g;     x <- x - lr*b     (v = -lr*b, same path)
    momentum_gd (nesterov)  ~  optim.SGD(nesterov=True)  — a reparameterized
        variant that avoids a second gradient evaluation; paths differ slightly.
    adagrad                 == optim.Adagrad(lr, eps=epsilon)
    rmsprop                 == optim.RMSprop(lr, alpha=rho, eps=epsilon)
    adam                    == optim.Adam(lr, betas, eps)

ScratchAdam shows how the NumPy Adam becomes a real torch.optim.Optimizer.
"""

from typing import Callable, Dict

import torch
import torch.nn as nn


def rosenbrock(p: torch.Tensor) -> torch.Tensor:
    x, y = p[0], p[1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


def beale(p: torch.Tensor) -> torch.Tensor:
    x, y = p[0], p[1]
    return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y ** 2) ** 2 + (2.625 - x + x * y ** 3) ** 2


MINIMA = {"rosenbrock": (1.0, 1.0), "beale": (3.0, 0.5)}


class ScratchAdam(torch.optim.Optimizer):
    """The update rule from implementation.adam, packaged as a torch optimizer."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t, m, v, g = state["t"], state["m"], state["v"], p.grad
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p.sub_(group["lr"] * m_hat / (v_hat.sqrt() + group["eps"]))
        return loss


def make_optimizer(name: str, params, lr: float, **kw) -> torch.optim.Optimizer:
    builders: Dict[str, Callable] = {
        "gd": lambda: torch.optim.SGD(params, lr=lr),
        "momentum": lambda: torch.optim.SGD(params, lr=lr, momentum=kw.get("beta", 0.9)),
        "nesterov": lambda: torch.optim.SGD(params, lr=lr, momentum=kw.get("beta", 0.9), nesterov=True),
        "adagrad": lambda: torch.optim.Adagrad(params, lr=lr, eps=kw.get("epsilon", 1e-8)),
        "rmsprop": lambda: torch.optim.RMSprop(params, lr=lr, alpha=kw.get("rho", 0.9), eps=kw.get("epsilon", 1e-8)),
        "adam": lambda: torch.optim.Adam(params, lr=lr, eps=kw.get("epsilon", 1e-8)),
        "scratch_adam": lambda: ScratchAdam(params, lr=lr, eps=kw.get("epsilon", 1e-8)),
        "lbfgs": lambda: torch.optim.LBFGS(params, lr=lr, line_search_fn="strong_wolfe"),
    }
    return builders[name]()


def run_optimizer(fn: Callable[[torch.Tensor], torch.Tensor], x0, name: str, lr: float,
                  n_steps: int, **kw):
    """Minimize fn from x0; return (trajectory [n_steps+1, 2], losses [n_steps+1])."""
    x = nn.Parameter(torch.tensor(x0, dtype=torch.float64))
    opt = make_optimizer(name, [x], lr, **kw)

    def closure():
        opt.zero_grad()
        loss = fn(x)
        loss.backward()
        return loss

    trajectory = [x.detach().clone()]
    losses = [fn(x).item()]
    for _ in range(n_steps):
        opt.step(closure)
        trajectory.append(x.detach().clone())
        losses.append(fn(x).item())
    return torch.stack(trajectory), torch.tensor(losses)


if __name__ == "__main__":
    for name, lr in [("adam", 0.02), ("lbfgs", 1.0)]:
        traj, losses = run_optimizer(rosenbrock, [-1.5, 2.0], name, lr, 3000 if name == "adam" else 20)
        print(f"{name:>6}: final x={traj[-1].numpy().round(4)} loss={losses[-1].item():.2e}")
