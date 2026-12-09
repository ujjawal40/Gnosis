"""
Information Theory: from-scratch NumPy vs PyTorch
=================================================

Experiments:
  1. Entropy, joint/conditional entropy, cross-entropy, KL, mutual information
  2. The F.kl_div argument-order trap
  3. Cross-entropy loss: scratch vs F.cross_entropy, including extreme logits
  4. Training a classifier: watching H(p,q) = H(p) + KL(p||q) with soft labels

Run:  python train.py
"""

import numpy as np
import torch
import torch.nn.functional as F

import implementation as scratch
from model import (SoftmaxRegression, conditional_entropy, cross_entropy, decompose_cross_entropy, entropy,
                   joint_entropy, kl, kl_via_functional, mutual_information)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def random_dist(rng, n):
    x = rng.random(n) + 0.05
    return x / x.sum()


def experiment_quantities():
    print("\n[1] Information quantities (bits): scratch vs torch")
    rng = np.random.default_rng(0)
    p, q = random_dist(rng, 6), random_dist(rng, 6)
    p_xy = rng.random((4, 5))
    p_xy /= p_xy.sum()
    T = lambda a: torch.tensor(a, dtype=torch.float64)

    rows = [
        ("H(p)", scratch.entropy(p), entropy(T(p)).item()),
        ("H(X,Y)", scratch.joint_entropy(p_xy), joint_entropy(T(p_xy)).item()),
        ("H(X|Y)", scratch.conditional_entropy(p_xy), conditional_entropy(T(p_xy)).item()),
        ("H(p,q)", scratch.cross_entropy(p, q), cross_entropy(T(p), T(q)).item()),
        ("KL(p||q)", scratch.kl_divergence(p, q), kl(T(p), T(q)).item()),
        ("I(X;Y)", scratch.mutual_information(p_xy), mutual_information(T(p_xy)).item()),
    ]
    errs = {}
    print(f"  {'quantity':<10} {'scratch':>12} {'torch':>12} {'|diff|':>10}")
    for name, s, t in rows:
        errs[name] = abs(s - t)
        print(f"  {name:<10} {s:12.6f} {t:12.6f} {errs[name]:10.2e}")
    hp, hpq, klpq = rows[0][1], rows[3][1], rows[4][1]
    print(f"  identity check H(p,q) - H(p) - KL = {hpq - hp - klpq:.2e}")
    return errs


def experiment_kl_trap():
    print("\n[2] F.kl_div argument order")
    p = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)
    q = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    right = kl_via_functional(p, q).item()
    wrong = (F.kl_div(p.log(), q, reduction="sum") / np.log(2)).item()
    ref = scratch.kl_divergence(p.numpy(), q.numpy())
    print(f"  scratch KL(p||q)                  = {ref:.6f}")
    print(f"  F.kl_div(q.log(), p)  [correct]   = {right:.6f}")
    print(f"  F.kl_div(p.log(), q)  [swapped]   = {wrong:.6f}   <- this is KL(q||p); KL is asymmetric")
    return {"F.kl_div": abs(ref - right)}


def experiment_ce_loss():
    print("\n[3] Cross-entropy loss: scratch vs F.cross_entropy")
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((256, 10)) * 3
    targets = rng.integers(0, 10, 256)
    s = scratch.cross_entropy_loss(logits, targets)
    t = F.cross_entropy(torch.tensor(logits), torch.tensor(targets)).item()
    print(f"  normal logits:  scratch={s:.8f}  torch={t:.8f}  |diff|={abs(s - t):.2e}")

    extreme = np.array([[0.0, 60.0, -60.0], [100.0, 0.0, 0.0]])
    tgt = np.array([2, 1])
    s_ext = scratch.cross_entropy_loss(extreme, tgt)
    t_ext = F.cross_entropy(torch.tensor(extreme), torch.tensor(tgt)).item()
    print(f"  extreme logits: scratch={s_ext:.4f}  torch={t_ext:.4f}")
    print("    scratch computes log(softmax + 1e-15): the epsilon caps each term at")
    print(f"    -log(1e-15) = {-np.log(1e-15):.2f} nats. torch uses log_softmax = x - logsumexp(x),")
    print("    which is exact and never needs an epsilon. Same math, different numerics.")
    return {"CE loss": abs(s - t)}


def experiment_training(device, steps=300):
    print(f"\n[4] Training softmax regression with soft labels ({steps} steps)")
    torch.manual_seed(0)
    n, d, k = 600, 5, 3
    X = torch.randn(n, d, dtype=torch.float64, device=device)
    W_true = torch.randn(d, k, dtype=torch.float64, device=device) * 2
    y = (X @ W_true).argmax(1)
    eps = 0.1  # label smoothing
    soft = torch.full((n, k), eps / (k - 1), dtype=torch.float64, device=device)
    soft[torch.arange(n), y] = 1 - eps

    model = SoftmaxRegression(d, k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    print(f"  {'step':>5} {'H(p,q)':>9} {'H(p)':>8} {'KL(p||q)':>9} {'acc':>6}")
    for step in range(steps + 1):
        logits = model(X)
        ce, h, klpq = decompose_cross_entropy(soft, logits)
        if step % 60 == 0:
            acc = (logits.argmax(1) == y).double().mean().item()
            print(f"  {step:5d} {ce.item():9.4f} {h.item():8.4f} {klpq.item():9.4f} {acc:6.3f}")
        opt.zero_grad()
        ce.backward()
        opt.step()
    print("  H(p) is fixed by the labels: training can only shrink the KL term.")
    print(f"  Loss floor with smoothing eps={eps}: H(p) = {h.item():.4f} nats > 0.")
    return {"CE = H + KL": abs(ce.item() - h.item() - klpq.item())}


def main():
    device = get_device()
    print("=" * 70)
    print(f"INFORMATION THEORY: scratch vs PyTorch   (device: {device})")
    print("=" * 70)
    errors = {}
    errors.update(experiment_quantities())
    errors.update(experiment_kl_trap())
    errors.update(experiment_ce_loss())
    errors.update(experiment_training(device))

    print("\n" + "=" * 70)
    print("SUMMARY (tolerance 1e-8)")
    for name, err in errors.items():
        print(f"  [{'OK ' if err < 1e-8 else 'CHECK'}] {name:<14} {err:.2e}")


if __name__ == "__main__":
    main()
