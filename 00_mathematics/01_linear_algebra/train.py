"""
Linear Algebra: From-Scratch NumPy vs PyTorch
=============================================

Runs each operation through both implementations on the same random inputs and
reports (a) numerical agreement and (b) wall-clock time.

Run:  python train.py
"""

import time

import numpy as np
import torch

import implementation as scratch
from model import TorchPCA, align_signs, det, eigh_sorted, inv, matmul, power_iteration, svd


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def timed(fn, *args, repeats=3):
    best = float("inf")
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args)
        if isinstance(out, torch.Tensor) and out.is_cuda:
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return out, best * 1000


def to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def report(name, ref, other, t_ref, t_other, relative=False):
    ref, other = to_np(ref), to_np(other)
    err = np.max(np.abs(ref - other))
    if relative:
        err = err / max(np.max(np.abs(ref)), 1e-300)
    speedup = t_ref / t_other if t_other > 0 else float("inf")
    print(f"{name:<22} max|diff|={err:9.2e}   scratch={t_ref:8.2f}ms   torch={t_other:7.3f}ms   x{speedup:,.0f}")
    return err


def compare_basic_ops(device, n=64):
    print("\n[1] Basic matrix operations (n=%d)" % n)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n)) + n * np.eye(n)  # well-conditioned
    B = rng.standard_normal((n, n))
    At = torch.tensor(A, device=device)
    Bt = torch.tensor(B, device=device)

    errs = {}
    r, ts = timed(scratch.mat_multiply, A, B)
    o, tt = timed(matmul, At, Bt)
    errs["matmul"] = report("matmul", r, o, ts, tt)

    small = A[:8, :8]
    r, ts = timed(scratch.mat_determinant, small)
    o, tt = timed(det, torch.tensor(small, device=device))
    errs["det (8x8, rel)"] = report("det (8x8, rel)", r, o, ts, tt, relative=True)

    r, ts = timed(scratch.mat_inverse, A)
    o, tt = timed(inv, At)
    errs["inverse"] = report("inverse", r, o, ts, tt)
    return errs


def compare_eigen(device, n=16):
    print("\n[2] Eigendecomposition of a symmetric %dx%d matrix" % (n, n))
    rng = np.random.default_rng(1)
    M = rng.standard_normal((n, n))
    S = M @ M.T

    (vals_s, vecs_s), ts = timed(scratch.eigendecomposition, S)
    (vals_t, vecs_t), tt = timed(eigh_sorted, torch.tensor(S, device=device))
    vecs_t = align_signs(torch.tensor(vecs_s, device=device), vecs_t)
    e1 = report("eigenvalues", np.sort(vals_s)[::-1], np.sort(to_np(vals_t))[::-1], ts, tt)
    e2 = np.max(np.abs(vecs_s - to_np(vecs_t)))
    print(f"{'eigenvectors':<22} max|diff|={e2:9.2e}   (after sign alignment)")

    lam_s, _ = scratch.power_iteration(S)
    lam_t, _ = power_iteration(torch.tensor(S, device=device))
    print(f"{'power iteration':<22} scratch={lam_s:.6f}  torch={lam_t.item():.6f}  eigh_max={to_np(vals_t)[0]:.6f}")
    return {"eigenvalues": e1, "eigenvectors": e2}


def compare_svd(device, m=40, n=12):
    print("\n[3] SVD of a %dx%d matrix" % (m, n))
    rng = np.random.default_rng(2)
    A = rng.standard_normal((m, n))
    (U_s, S_s, Vt_s), ts = timed(scratch.svd, A)
    (U_t, S_t, Vt_t), tt = timed(svd, torch.tensor(A, device=device))
    e1 = report("singular values", S_s, S_t[: len(S_s)], ts, tt)
    recon = (U_s * S_s) @ Vt_s
    e2 = np.max(np.abs(recon - A))
    print(f"{'scratch reconstruction':<22} max|U S V^T - A|={e2:9.2e}")
    return {"singular values": e1, "reconstruction": e2}


def compare_pca(device, n_samples=500, dim=10, k=3):
    print("\n[4] PCA (%d samples, %d dims -> %d)" % (n_samples, dim, k))
    rng = np.random.default_rng(3)
    latent = rng.standard_normal((n_samples, k))
    X = latent @ rng.standard_normal((k, dim)) + 0.05 * rng.standard_normal((n_samples, dim))

    (Z_s, comps_s, evr_s, _), ts = timed(scratch.pca, X, k)
    Xt = torch.tensor(X, device=device)
    pca = TorchPCA(k).to(device)
    _, tt = timed(pca.fit, Xt)
    # Convention difference: the scratch version divides by the variance of the
    # *kept* components (ratios sum to 1); TorchPCA divides by *total* variance
    # (sklearn convention). Renormalize to compare like with like.
    evr_t = pca.explained_variance_ratio
    print(f"{'torch evr (total var)':<22} {to_np(evr_t).round(4)}  sum={evr_t.sum().item():.4f}")
    e1 = report("explained var ratio", evr_s, evr_t / evr_t.sum(), ts, tt)
    Z_t = align_signs(torch.tensor(Z_s, device=device), pca(Xt))
    e2 = np.max(np.abs(Z_s - to_np(Z_t)))
    print(f"{'projections':<22} max|diff|={e2:9.2e}   (after sign alignment)")
    recon_err = (pca.inverse(pca(Xt)) - Xt).pow(2).mean().item()
    print(f"{'torch reconstruction':<22} MSE={recon_err:.2e}  (noise floor ~ {0.05**2:.1e})")
    return {"pca evr": e1, "pca proj": e2}


def main():
    device = get_device()
    print("=" * 78)
    print("LINEAR ALGEBRA: from-scratch NumPy vs PyTorch   (device: %s, float64)" % device)
    print("=" * 78)
    torch.manual_seed(0)

    errors = {}
    errors.update(compare_basic_ops(device))
    errors.update(compare_eigen(device))
    errors.update(compare_svd(device))
    errors.update(compare_pca(device))

    print("\n" + "=" * 78)
    print("SUMMARY: numerical agreement (tolerance 1e-5)")
    print("-" * 78)
    for name, err in errors.items():
        status = "OK " if err < 1e-5 else "CHECK"
        print(f"  [{status}] {name:<22} {err:.2e}")
    print("\nTakeaway: the from-scratch versions are correct but slow. torch.linalg calls")
    print("LAPACK/cuSOLVER, which use blocked, cache-aware algorithms (e.g. Householder QR")
    print("instead of power iteration with deflation) — same math, very different engineering.")


if __name__ == "__main__":
    main()
