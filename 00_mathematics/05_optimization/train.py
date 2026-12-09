"""
Optimization: from-scratch NumPy optimizers vs torch.optim
==========================================================

Experiments:
  1. Step-for-step trajectory agreement on Rosenbrock and Beale
     (hand-derived gradient + NumPy update  vs  autograd + torch.optim)
  2. Nesterov: two formulations of the same idea
  3. Leaderboard: how close each optimizer gets to the minimum
  4. A custom torch.optim.Optimizer (ScratchAdam) reproduces optim.Adam

Run:  python train.py
"""

import numpy as np
import torch

import implementation as scratch
from model import MINIMA, beale, rosenbrock, run_optimizer

PROBLEMS = {
    "rosenbrock": dict(f_np=scratch.rosenbrock, g_np=scratch.rosenbrock_grad, f_t=rosenbrock, x0=[-1.5, 2.0]),
    "beale": dict(f_np=scratch.beale, g_np=scratch.beale_grad, f_t=beale, x0=[1.0, 1.0]),
}

# (scratch function, torch name, kwargs shared by both, lr per problem)
OPTIMIZERS = {
    "gd": (scratch.gradient_descent, {}, {"rosenbrock": 1e-3, "beale": 1e-2}),
    "momentum": (scratch.momentum_gd, {"beta": 0.9}, {"rosenbrock": 1e-4, "beale": 1e-3}),
    "adagrad": (scratch.adagrad, {"epsilon": 1e-8}, {"rosenbrock": 0.3, "beale": 0.3}),
    "rmsprop": (scratch.rmsprop, {"rho": 0.9, "epsilon": 1e-8}, {"rosenbrock": 1e-2, "beale": 1e-2}),
    "adam": (scratch.adam, {"epsilon": 1e-8}, {"rosenbrock": 2e-2, "beale": 2e-2}),
}


def get_device() -> torch.device:
    # 2-D problems are latency-bound; CPU float64 is the right tool here.
    return torch.device("cpu")


def run_scratch(fn_scratch, prob, lr, n_steps, kw):
    traj, _ = fn_scratch(prob["g_np"], np.array(prob["x0"], dtype=float), lr=lr, n_steps=n_steps, **kw)
    return traj


def experiment_agreement(n_steps=500):
    print(f"\n[1] Trajectory agreement over {n_steps} steps: max path diff / final-point diff")
    print(f"  {'optimizer':<10} " + " ".join(f"{p:>23}" for p in PROBLEMS))
    errors = {}
    for opt, (fn, kw, lrs) in OPTIMIZERS.items():
        row = []
        for pname, prob in PROBLEMS.items():
            traj_s = run_scratch(fn, prob, lrs[pname], n_steps, kw)
            traj_t, _ = run_optimizer(prob["f_t"], prob["x0"], opt, lrs[pname], n_steps, **kw)
            diff = np.abs(traj_s - traj_t.numpy()).max(axis=1)
            errors[f"{opt}/{pname}"] = float(diff[-1])
            row.append((diff.max(), diff[-1]))
        print(f"  {opt:<10} " + " ".join(f"{m:11.2e} /{f:10.2e}" for m, f in row))
    print("  Hand-derived gradients == autograd gradients, and the update rules coincide,")
    print("  so paths match to floating-point round-off.")
    print("  RMSprop/Beale: paths are bit-identical for ~190 steps, then RMSprop settles into")
    print("  a constant-size oscillation (it divides the gradient by its own RMS, so steps")
    print("  stay ~lr even as g -> 0). There a one-ulp difference is briefly amplified, then")
    print("  contracts again — chaos from round-off, not a different algorithm.")
    return errors


def experiment_nesterov(n_steps=2000):
    print(f"\n[2] Nesterov momentum on Rosenbrock ({n_steps} steps, lr=1e-4, beta=0.9)")
    prob = PROBLEMS["rosenbrock"]
    traj_s = run_scratch(scratch.momentum_gd, prob, 1e-4, n_steps, {"beta": 0.9, "nesterov": True})
    traj_t, _ = run_optimizer(rosenbrock, prob["x0"], "nesterov", 1e-4, n_steps, beta=0.9)
    f_s, f_t = scratch.rosenbrock(traj_s[-1]), rosenbrock(traj_t[-1]).item()
    print(f"  scratch (gradient at look-ahead point): x={traj_s[-1].round(4)}  f={f_s:.3e}")
    print(f"  torch   (reparameterized, 1 grad/step): x={traj_t[-1].numpy().round(4)}  f={f_t:.3e}")
    print(f"  max path difference: {np.max(np.abs(traj_s - traj_t.numpy())):.2e}  (same algorithm family, not the same iterates)")


def experiment_leaderboard(n_steps=3000):
    print(f"\n[3] Leaderboard after {n_steps} steps: distance to the true minimum")
    rows = []
    for pname, prob in PROBLEMS.items():
        target = np.array(MINIMA[pname])
        for opt, (fn, kw, lrs) in OPTIMIZERS.items():
            traj_t, losses = run_optimizer(prob["f_t"], prob["x0"], opt, lrs[pname], n_steps, **kw)
            dist = float(np.linalg.norm(traj_t[-1].numpy() - target))
            rows.append((pname, opt, lrs[pname], losses[-1].item(), dist))
        traj_t, losses = run_optimizer(prob["f_t"], prob["x0"], "lbfgs", 1.0, 30)
        rows.append((pname, "lbfgs*", 1.0, losses[-1].item(), float(np.linalg.norm(traj_t[-1].numpy() - target))))
    print(f"  {'problem':<11} {'optimizer':<10} {'lr':>8} {'final f':>11} {'||x - x*||':>11}")
    for pname, opt, lr, f, d in rows:
        print(f"  {pname:<11} {opt:<10} {lr:8.0e} {f:11.3e} {d:11.3e}")
    print("  * L-BFGS: 30 outer steps with strong-Wolfe line search (quasi-Newton, uses")
    print("    curvature like implementation.newtons_method but without an explicit Hessian).")


def experiment_custom_optimizer(n_steps=1000):
    print("\n[4] ScratchAdam (custom torch.optim.Optimizer) vs torch.optim.Adam")
    prob = PROBLEMS["beale"]
    a, _ = run_optimizer(beale, prob["x0"], "scratch_adam", 2e-2, n_steps)
    b, _ = run_optimizer(beale, prob["x0"], "adam", 2e-2, n_steps)
    err = float(torch.max(torch.abs(a - b)))
    print(f"  max trajectory difference over {n_steps} steps: {err:.2e}")
    return {"ScratchAdam/Adam": err}


def main():
    print("=" * 72)
    print(f"OPTIMIZATION: scratch NumPy optimizers vs torch.optim   (device: {get_device()})")
    print("=" * 72)
    torch.manual_seed(0)
    errors = experiment_agreement()
    experiment_nesterov()
    experiment_leaderboard()
    errors.update(experiment_custom_optimizer())

    print("\n" + "=" * 72)
    print("SUMMARY: final-point agreement (tolerance 1e-8)")
    for name, err in errors.items():
        print(f"  [{'OK ' if err < 1e-8 else 'CHECK'}] {name:<22} {err:.2e}")


if __name__ == "__main__":
    main()
