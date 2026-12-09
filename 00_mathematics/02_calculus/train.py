"""
Calculus: from-scratch autograd & numerical derivatives vs torch.autograd
========================================================================

Experiments:
  1. Gradients of the same expressions through `Value` and torch.autograd
  2. Finite-difference error vs step size h (truncation vs round-off)
  3. Jacobian / Hessian: numerical vs torch.func
  4. Gradient descent on Rosenbrock: identical trajectories
  5. Speed: scalar graph (`Value`) vs tensor graph (torch)

Run:  python train.py
"""

import time

import numpy as np
import torch

import implementation as scratch
from implementation import Value
from model import ScalarExpression, TorchGradientDescent, grad_of, hessian_of, jacobian_of, second_derivative


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def experiment_autograd_agreement():
    print("\n[1] Value (scratch) vs torch.autograd on identical expressions")
    results = {}

    # Neuron: tanh(x1*w1 + x2*w2 + b)
    x1, x2, w1, w2, b = 2.0, 0.0, -3.0, 1.0, 6.8813735870195432
    vw1, vw2, vb = Value(w1), Value(w2), Value(b)
    out = (Value(x1) * vw1 + Value(x2) * vw2 + vb).tanh()
    out.backward()
    neuron = ScalarExpression(w1, w2, b)
    tout = neuron(torch.tensor(x1, dtype=torch.float64), torch.tensor(x2, dtype=torch.float64))
    tout.backward()
    scratch_g = np.array([vw1.grad, vw2.grad, vb.grad])
    torch_g = np.array([neuron.w1.grad.item(), neuron.w2.grad.item(), neuron.b.grad.item()])
    results["tanh neuron"] = np.max(np.abs(scratch_g - torch_g))

    # Composite: exp, log, sigmoid, relu, division, powers
    vals = [0.7, -1.3, 2.1]

    def scratch_f(a, b, c):
        return (a * b).exp() + (c ** 2 + 1).log() - (a / c).sigmoid() + (b + 3).relu() * a

    def torch_f(v):
        a, b, c = v
        return torch.exp(a * b) + torch.log(c ** 2 + 1) - torch.sigmoid(a / c) + torch.relu(b + 3) * a

    vs = [Value(v) for v in vals]
    scratch_f(*vs).backward()
    g_t = grad_of(torch_f, torch.tensor(vals, dtype=torch.float64)).numpy()
    results["composite"] = np.max(np.abs(np.array([v.grad for v in vs]) - g_t))

    for name, err in results.items():
        print(f"  {name:<14} max|grad diff| = {err:.2e}")
    print(f"  bonus: d2/dx2 sin(x)*x at 1.0 via double backward = {second_derivative(lambda t: torch.sin(t) * t, 1.0):.6f}"
          f"  (exact {2*np.cos(1.0) - np.sin(1.0):.6f})")
    return results


def experiment_step_size():
    print("\n[2] Finite differences: error vs step size h  (f = sin, x = 1)")
    exact = np.cos(1.0)
    print(f"  {'h':>8} {'forward err':>14} {'central err':>14}")
    best = None
    for h in [1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11]:
        ef = abs(scratch.numerical_derivative_forward(np.sin, 1.0, h) - exact)
        ec = abs(scratch.numerical_derivative_central(np.sin, 1.0, h) - exact)
        best = min(best or ec, ec)
        print(f"  {h:8.0e} {ef:14.2e} {ec:14.2e}")
    g = grad_of(torch.sin, torch.tensor(1.0, dtype=torch.float64)).item()
    print(f"  autograd error: {abs(g - exact):.2e}  <- exact to machine precision, no h to tune")
    print("  Small h -> round-off dominates; large h -> truncation dominates. Central is O(h^2).")
    return {"autograd vs cos": abs(g - exact)}


def experiment_jacobian_hessian():
    print("\n[3] Jacobian and Hessian: numerical vs torch.func")

    def F_np(v):
        x, y = v
        return np.array([x ** 2 * y, 5 * x + np.sin(y), np.exp(x * y)])

    def F_t(v):
        x, y = v
        return torch.stack([x ** 2 * y, 5 * x + torch.sin(y), torch.exp(x * y)])

    def f_np(v):
        x, y, z = v
        return x ** 2 * y + y * z ** 3 + np.cos(x * z)

    def f_t(v):
        x, y, z = v
        return x ** 2 * y + y * z ** 3 + torch.cos(x * z)

    p2 = np.array([1.2, -0.4])
    p3 = np.array([0.5, 1.5, -1.0])
    J_err = np.max(np.abs(scratch.numerical_jacobian(F_np, p2) - jacobian_of(F_t, torch.tensor(p2)).numpy()))
    H_num = scratch.numerical_hessian(f_np, p3)
    H_t = hessian_of(f_t, torch.tensor(p3)).numpy()
    H_err = np.max(np.abs(H_num - H_t))
    print(f"  Jacobian (3x2) max|diff| = {J_err:.2e}")
    print(f"  Hessian  (3x3) max|diff| = {H_err:.2e}   symmetric: {np.allclose(H_t, H_t.T)}")
    print(f"  numerical Hessian needs O(n^2) f-evals; torch.func.hessian uses forward-over-reverse AD.")
    return {"jacobian": J_err, "hessian": H_err}


def experiment_gradient_descent(steps=200, lr=1e-3):
    print(f"\n[4] Gradient descent on Rosenbrock ({steps} steps, lr={lr})")
    x0 = [-1.5, 2.0]

    def rosen_value(p):
        x, y = p
        return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

    def rosen_torch(p):
        return (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2

    hist = scratch.gradient_descent_autograd(rosen_value, x0, learning_rate=lr, num_steps=steps)
    traj_s = np.array([h[0] for h in hist])
    traj_t, losses = TorchGradientDescent(rosen_torch, x0, lr=lr).run(steps)
    err = np.max(np.abs(traj_s - traj_t.numpy()))
    print(f"  final point scratch={traj_s[-1].round(5)}  torch={traj_t[-1].numpy().round(5)}")
    print(f"  loss {losses[0]:.3f} -> {losses[-1]:.4f};  max trajectory diff = {err:.2e}")
    return {"GD trajectory": err}


def experiment_speed(device):
    print("\n[5] Speed: gradient of sum_i tanh(w_i * x_i)")
    torch.tanh(torch.ones(8, device=device, requires_grad=True)).sum().backward()  # warm-up
    print(f"  {'N':>7} {'Value (ms)':>12} {'torch (ms)':>12} {'speedup':>9}")
    for n in [100, 1_000, 10_000]:
        rng = np.random.default_rng(n)
        xs, ws = rng.standard_normal(n), rng.standard_normal(n)

        t0 = time.perf_counter()
        wv = [Value(w) for w in ws]
        terms = [(w * x).tanh() for w, x in zip(wv, xs)]
        # Pairwise (tree) reduction: Value.backward's topological sort is
        # recursive, so a left-to-right chain of N adds would exceed Python's
        # recursion limit. A balanced tree keeps graph depth at O(log N).
        while len(terms) > 1:
            terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
        terms[0].backward()
        t_scratch = (time.perf_counter() - t0) * 1000

        xt = torch.tensor(xs, device=device)
        wt = torch.tensor(ws, device=device, requires_grad=True)
        t0 = time.perf_counter()
        torch.tanh(wt * xt).sum().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_torch = (time.perf_counter() - t0) * 1000
        assert np.allclose([w.grad for w in wv], wt.grad.cpu().numpy())
        print(f"  {n:>7} {t_scratch:12.2f} {t_torch:12.3f} {t_scratch / t_torch:8.0f}x")
    print("  Same chain rule; torch fuses N scalar nodes into one vectorized tensor node.")


def main():
    device = get_device()
    print("=" * 72)
    print(f"CALCULUS: scratch autograd vs torch.autograd   (device: {device})")
    print("=" * 72)
    errors = {}
    errors.update(experiment_autograd_agreement())
    errors.update(experiment_step_size())
    errors.update(experiment_jacobian_hessian())
    errors.update(experiment_gradient_descent())
    experiment_speed(device)

    print("\n" + "=" * 72)
    print("SUMMARY (tolerance 1e-4: finite differences carry O(h^2) + round-off error)")
    for name, err in errors.items():
        print(f"  [{'OK ' if err < 1e-4 else 'CHECK'}] {name:<18} {err:.2e}")


if __name__ == "__main__":
    main()
