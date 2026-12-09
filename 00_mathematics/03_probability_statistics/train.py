"""
Probability & Statistics: from-scratch NumPy vs torch.distributions
===================================================================

Experiments:
  1. Densities / log-probabilities agree (Gaussian, Bernoulli, Categorical, Beta)
  2. The hand-rolled erf approximation inside Gaussian.cdf
  3. Samplers: moments of 200k samples from each implementation
  4. Conjugate Beta-Bernoulli update vs torch Beta posterior
  5. MLE: closed form vs gradient descent on NLL
  6. GMM: EM (scratch) vs gradient descent (TorchGMM) on the same data

Run:  python train.py
"""

import time

import numpy as np
import torch

import implementation as scratch
from model import GaussianMLE, TorchGMM, make_distributions


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def experiment_log_probs():
    print("\n[1] log-probabilities: scratch vs torch.distributions")
    d = make_distributions(mu=1.5, sigma=0.7, theta=0.3, probs=(0.2, 0.5, 0.3), alpha=2.0, beta=5.0)
    xs = np.linspace(-2, 5, 50)
    thetas = np.linspace(0.01, 0.99, 50)
    errs = {
        "Gaussian log_prob": np.max(np.abs(scratch.Gaussian(1.5, 0.7).log_prob(xs) - d["gaussian"].log_prob(torch.tensor(xs)).numpy())),
        "Bernoulli log_prob": np.max(np.abs(scratch.Bernoulli(0.3).log_prob(np.array([0.0, 1.0])) - d["bernoulli"].log_prob(torch.tensor([0.0, 1.0], dtype=torch.float64)).numpy())),
        "Categorical log_prob": np.max(np.abs(scratch.Categorical([0.2, 0.5, 0.3]).log_prob(np.arange(3)) - d["categorical"].log_prob(torch.arange(3)).numpy())),
        "Beta pdf": np.max(np.abs(scratch.BetaDistribution(2.0, 5.0).pdf(thetas) - d["beta"].log_prob(torch.tensor(thetas)).exp().numpy())),
    }
    for k, v in errs.items():
        print(f"  {k:<22} max|diff| = {v:.2e}")
    return errs


def experiment_cdf():
    print("\n[2] Gaussian CDF: scratch erf approximation vs torch (exact erf)")
    xs = np.linspace(-6, 6, 1001)
    err = np.max(np.abs(scratch.Gaussian(0, 1).cdf(xs) - torch.distributions.Normal(0.0, 1.0).cdf(torch.tensor(xs)).numpy()))
    print(f"  max|diff| over [-6, 6] = {err:.2e}  (a polynomial erf approximation is accurate to ~1e-7)")
    return {"Gaussian cdf": err}


def experiment_sampling(n=200_000):
    print(f"\n[3] Sampling {n:,} draws: empirical moments")
    np.random.seed(0)
    torch.manual_seed(0)
    d = make_distributions(mu=1.5, sigma=0.7, theta=0.3, probs=(0.2, 0.5, 0.3))
    rows = [
        ("Gaussian mean", scratch.Gaussian(1.5, 0.7).sample(n).mean(), d["gaussian"].sample((n,)).mean().item(), 1.5),
        ("Gaussian std", scratch.Gaussian(1.5, 0.7).sample(n).std(), d["gaussian"].sample((n,)).std().item(), 0.7),
        ("Bernoulli mean", scratch.Bernoulli(0.3).sample(n).mean(), d["bernoulli"].sample((n,)).mean().item(), 0.3),
        ("Categorical P(k=1)", (scratch.Categorical([0.2, 0.5, 0.3]).sample(n) == 1).mean(),
         (d["categorical"].sample((n,)) == 1).double().mean().item(), 0.5),
    ]
    print(f"  {'statistic':<20} {'scratch':>9} {'torch':>9} {'true':>7}")
    for name, s, t, true in rows:
        print(f"  {name:<20} {s:9.4f} {t:9.4f} {true:7.3f}")
    print(f"  Both within Monte-Carlo error ~ 1/sqrt(n) = {1/np.sqrt(n):.4f}")


def experiment_bayes():
    print("\n[4] Beta-Bernoulli conjugate update (prior Beta(2,2), observe 7 heads / 3 tails)")
    post = scratch.BetaDistribution(2.0, 2.0).update(7, 3)
    tpost = torch.distributions.Beta(torch.tensor(2.0 + 7, dtype=torch.float64), torch.tensor(2.0 + 3, dtype=torch.float64))
    err = max(abs(post.mean() - tpost.mean.item()), abs(post.variance() - tpost.variance.item()))
    print(f"  posterior mean     scratch={post.mean():.6f}  torch={tpost.mean.item():.6f}")
    print(f"  posterior variance scratch={post.variance():.6f}  torch={tpost.variance.item():.6f}")
    return {"Beta posterior": err}


def experiment_mle(device):
    print("\n[5] Gaussian MLE: closed form vs gradient descent on NLL")
    rng = np.random.default_rng(1)
    data = rng.normal(-0.8, 2.3, size=5000)
    mu_cf, sigma_cf = data.mean(), data.std()  # MLE std uses 1/N
    model = GaussianMLE().to(device).fit(torch.tensor(data, device=device), steps=800)
    mu_gd, sigma_gd = model.mu.item(), model.log_sigma.exp().item()
    print(f"  closed form:      mu={mu_cf:.5f}  sigma={sigma_cf:.5f}")
    print(f"  gradient descent: mu={mu_gd:.5f}  sigma={sigma_gd:.5f}")
    return {"MLE (GD vs closed form)": max(abs(mu_cf - mu_gd), abs(sigma_cf - sigma_gd))}


def experiment_gmm(device):
    print("\n[6] Gaussian Mixture: EM (scratch) vs Adam on NLL (TorchGMM)")
    rng = np.random.default_rng(2)
    true_pi, true_mu, true_sigma = [0.3, 0.5, 0.2], [-4.0, 0.0, 5.0], [0.8, 1.2, 0.6]
    comp = rng.choice(3, size=3000, p=true_pi)
    X = rng.normal(np.take(true_mu, comp), np.take(true_sigma, comp))

    np.random.seed(0)
    t0 = time.perf_counter()
    em = scratch.GaussianMixtureModel(K=3).fit(X)
    t_em = time.perf_counter() - t0
    em_ll = np.mean(np.log(em.pdf(X)))

    torch.manual_seed(0)
    t0 = time.perf_counter()
    gd = TorchGMM(3).to(device).fit(torch.tensor(X, device=device), steps=1500)
    t_gd = time.perf_counter() - t0
    gd_ll = gd.history[-1]

    def fmt(pi, mu, sigma):
        o = np.argsort(mu)
        return f"pi={np.round(np.asarray(pi)[o], 3)} mu={np.round(np.asarray(mu)[o], 3)} sigma={np.round(np.asarray(sigma)[o], 3)}"

    print(f"  truth: {fmt(true_pi, true_mu, true_sigma)}")
    print(f"  EM   : {fmt(em.pi, em.mu, em.sigma)}  avg loglik={em_ll:.4f}  {len(em.log_likelihoods)} iters  {t_em:.2f}s")
    print(f"  Adam : {fmt(gd.pi.detach().cpu(), gd.mu.detach().cpu(), gd.sigma.detach().cpu())}  avg loglik={gd_ll:.4f}  1500 steps  {t_gd:.2f}s")
    print("  EM converges in few iterations with closed-form updates; gradient descent")
    print("  needs many steps but generalizes to models without closed-form M-steps.")
    return {"GMM avg loglik gap": abs(em_ll - gd_ll)}


def main():
    device = get_device()
    print("=" * 74)
    print(f"PROBABILITY & STATISTICS: scratch vs torch.distributions   (device: {device})")
    print("=" * 74)
    errors = {}
    errors.update(experiment_log_probs())
    errors.update(experiment_cdf())
    experiment_sampling()
    errors.update(experiment_bayes())
    errors.update(experiment_mle(device))
    errors.update(experiment_gmm(device))

    print("\n" + "=" * 74)
    print("SUMMARY (exact formulas: 1e-6 tolerance; optimization-based: 1e-3)")
    for name, err in errors.items():
        tol = 1e-3 if ("MLE" in name or "GMM" in name) else 1e-6
        print(f"  [{'OK ' if err < tol else 'CHECK'}] {name:<26} {err:.2e}")


if __name__ == "__main__":
    main()
