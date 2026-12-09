"""
Linear Algebra in PyTorch
=========================

PyTorch equivalents of the from-scratch routines in implementation.py.
Everything here is a thin, readable wrapper around torch / torch.linalg so the
two implementations can be compared operation-by-operation in train.py.

Mapping (from-scratch -> PyTorch):
    dot_product        -> torch.dot
    vector_norm        -> torch.linalg.vector_norm
    mat_multiply       -> A @ B  (torch.matmul)
    mat_determinant    -> torch.linalg.det
    mat_inverse        -> torch.linalg.inv
    power_iteration    -> TorchPowerIteration (same algorithm, tensor ops)
    eigendecomposition -> torch.linalg.eigh   (symmetric matrices)
    svd                -> torch.linalg.svd
    pca                -> TorchPCA (nn.Module built on SVD)
"""

import torch
import torch.nn as nn


def dot(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.dot(u, v)


def norm(v: torch.Tensor, p: float = 2) -> torch.Tensor:
    return torch.linalg.vector_norm(v, ord=p)


def matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A @ B


def det(A: torch.Tensor) -> torch.Tensor:
    return torch.linalg.det(A)


def inv(A: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(A)


def eigh_sorted(A: torch.Tensor):
    """
    Eigendecomposition of a symmetric matrix, sorted by |eigenvalue| descending
    to match the order produced by power iteration with deflation.
    """
    vals, vecs = torch.linalg.eigh(A)
    order = torch.argsort(vals.abs(), descending=True)
    return vals[order], vecs[:, order]


def svd(A: torch.Tensor, num_components: int = None):
    U, S, Vt = torch.linalg.svd(A, full_matrices=False)
    if num_components is not None:
        U, S, Vt = U[:, :num_components], S[:num_components], Vt[:num_components]
    return U, S, Vt


def power_iteration(A: torch.Tensor, num_iterations: int = 1000, tol: float = 1e-10):
    """
    Same algorithm as the NumPy version: repeatedly apply A and renormalize.
    The vector converges to the dominant eigenvector; the Rayleigh quotient
    b^T A b gives its eigenvalue.
    """
    b = torch.randn(A.shape[0], dtype=A.dtype, device=A.device)
    b = b / b.norm()
    eigenvalue = torch.tensor(0.0, dtype=A.dtype, device=A.device)
    for _ in range(num_iterations):
        b_new = A @ b
        b_new = b_new / b_new.norm()
        new_eigenvalue = b_new @ A @ b_new
        if torch.abs(new_eigenvalue - eigenvalue) < tol:
            eigenvalue, b = new_eigenvalue, b_new
            break
        eigenvalue, b = new_eigenvalue, b_new
    return eigenvalue, b


class TorchPCA(nn.Module):
    """
    PCA as an nn.Module: fit() learns mean + principal axes via SVD of the
    centered data, forward() projects, inverse() reconstructs.

    Being a module means the fitted state lives in buffers and moves with
    .to(device), and the projection is differentiable w.r.t. the input.
    """

    def __init__(self, num_components: int):
        super().__init__()
        self.num_components = num_components
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("components", torch.empty(0))
        self.register_buffer("explained_variance_ratio", torch.empty(0))

    @torch.no_grad()
    def fit(self, X: torch.Tensor) -> "TorchPCA":
        self.mean = X.mean(dim=0)
        Xc = X - self.mean
        _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
        var = S ** 2 / (X.shape[0] - 1)
        self.components = Vt[: self.num_components]
        self.explained_variance_ratio = var[: self.num_components] / var.sum()
        return self

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mean) @ self.components.T

    def inverse(self, Z: torch.Tensor) -> torch.Tensor:
        return Z @ self.components + self.mean


def align_signs(reference: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """
    Eigen/singular vectors are only defined up to sign. Flip columns of
    `other` so each has a non-negative dot product with `reference`.
    """
    signs = torch.sign((reference * other).sum(dim=0))
    signs[signs == 0] = 1
    return other * signs


if __name__ == "__main__":
    torch.manual_seed(0)
    A = torch.randn(4, 4, dtype=torch.float64)
    S = A @ A.T
    vals, _ = eigh_sorted(S)
    lam, _ = power_iteration(S)
    print("eigh eigenvalues:      ", vals.numpy().round(4))
    print("power iteration (top): ", round(lam.item(), 4))
    pca = TorchPCA(2).fit(torch.randn(100, 5, dtype=torch.float64))
    print("PCA explained variance:", pca.explained_variance_ratio.numpy().round(4))
