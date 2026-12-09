"""
Probability & Statistics in PyTorch
===================================

implementation.py hand-builds Gaussian, Bernoulli, Categorical and Beta
distributions and fits a Gaussian Mixture Model with EM. PyTorch ships the
same objects in torch.distributions — with one extra superpower: log_prob is
differentiable w.r.t. the distribution's parameters. That turns maximum
likelihood into ordinary gradient descent.

    Gaussian / Bernoulli / Categorical / BetaDistribution
        -> torch.distributions.Normal / Bernoulli / Categorical / Beta
    GaussianMixtureModel (EM)
        -> TorchGMM (same model, fit by Adam on the negative log-likelihood)
    MLE by closed form
        -> GaussianMLE (fit by gradient descent; converges to the same answer)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Beta, Categorical, MixtureSameFamily, Normal


def make_distributions(mu=0.0, sigma=1.0, theta=0.5, probs=(0.2, 0.5, 0.3), alpha=2.0, beta=5.0):
    """torch.distributions counterparts of the scratch classes (float64)."""
    t = lambda v: torch.as_tensor(v, dtype=torch.float64)
    return {
        "gaussian": Normal(t(mu), t(sigma)),
        "bernoulli": Bernoulli(probs=t(theta)),
        "categorical": Categorical(probs=t(probs)),
        "beta": Beta(t(alpha), t(beta)),
    }


class GaussianMLE(nn.Module):
    """
    Fit N(mu, sigma^2) by minimizing NLL with gradient descent.
    sigma is parameterized as exp(log_sigma) so the optimizer can't make it negative.
    The closed-form answer (sample mean, biased sample std) is the fixed point.
    """

    def __init__(self):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.log_sigma = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def dist(self) -> Normal:
        return Normal(self.mu, self.log_sigma.exp())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -self.dist().log_prob(x).mean()

    def fit(self, x: torch.Tensor, steps: int = 500, lr: float = 0.05):
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = self(x)
            loss.backward()
            opt.step()
        return self


class TorchGMM(nn.Module):
    """
    1-D Gaussian mixture with K components, fit by gradient descent on the
    negative log-likelihood. Unconstrained parameterization:
        mixing weights  pi = softmax(logits)
        std devs        sigma = softplus(raw_sigma) + eps
    Compare with EM in implementation.py: EM takes closed-form coordinate
    steps and monotonically increases likelihood; gradient descent is more
    general (works for any differentiable density) but needs a learning rate.
    """

    def __init__(self, K: int):
        super().__init__()
        self.K = K
        self.logits = nn.Parameter(torch.zeros(K, dtype=torch.float64))
        self.mu = nn.Parameter(torch.zeros(K, dtype=torch.float64))
        self.raw_sigma = nn.Parameter(torch.zeros(K, dtype=torch.float64))

    @property
    def pi(self) -> torch.Tensor:
        return F.softmax(self.logits, dim=0)

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma) + 1e-4

    def dist(self) -> MixtureSameFamily:
        return MixtureSameFamily(Categorical(logits=self.logits), Normal(self.mu, self.sigma))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -self.dist().log_prob(x).mean()

    def fit(self, x: torch.Tensor, steps: int = 2000, lr: float = 0.05):
        with torch.no_grad():
            # Quantile init, the same spirit as k-means++-style seeding.
            qs = torch.linspace(0.1, 0.9, self.K, dtype=torch.float64)
            self.mu.copy_(torch.quantile(x, qs))
            self.raw_sigma.fill_(x.std().item())
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.history = []
        for _ in range(steps):
            opt.zero_grad()
            loss = self(x)
            loss.backward()
            opt.step()
            self.history.append(-loss.item())
        return self

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        comp = Normal(self.mu, self.sigma).log_prob(x[:, None]) + torch.log(self.pi)
        return comp.argmax(dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.cat([torch.randn(300) * 0.5 - 2, torch.randn(700) * 1.0 + 3]).double()
    g = TorchGMM(2).fit(x, steps=1000)
    print("pi:", g.pi.detach().numpy().round(3), "mu:", g.mu.detach().numpy().round(3),
          "sigma:", g.sigma.detach().numpy().round(3))
