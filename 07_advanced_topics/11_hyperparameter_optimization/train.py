"""
Hyperparameter Optimization Experiments on Fashion-MNIST
========================================================
Compare grid search, random search, Bayesian optimization, and Hyperband
for tuning an MLP's learning rate, hidden dim, dropout, and batch size.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class SimpleMLP(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 10),
        )

    def forward(self, x):
        return self.net(x)


def load_data():
    tf = transforms.ToTensor()
    train_full = datasets.FashionMNIST("./data", train=True, download=True, transform=tf)
    test_set = datasets.FashionMNIST("./data", train=False, download=True, transform=tf)
    subset_idx = list(range(10000))
    train_sub = Subset(train_full, subset_idx)
    return train_sub, test_set


def train_and_evaluate(params, train_set, test_set, device, epochs=4):
    """Train MLP with given hyperparameters and return validation accuracy."""
    lr = params["lr"]
    hidden_dim = params["hidden_dim"]
    dropout = params["dropout"]
    batch_size = params["batch_size"]

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256)

    model = SimpleMLP(hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total += yb.size(0)
    return correct / total


def partial_train(params, train_set, test_set, device, epochs):
    """Train for a specific number of epochs (used by Hyperband)."""
    return train_and_evaluate(params, train_set, test_set, device, epochs=epochs)


# ── Search Strategies ────────────────────────────────────────────────

def grid_search(train_set, test_set, device):
    """Small factorial grid over a reduced parameter space."""
    print("\n" + "=" * 60)
    print("GRID SEARCH")
    print("=" * 60)

    lrs = [1e-3, 1e-2]
    hidden_dims = [128, 256]
    dropouts = [0.1, 0.3]
    batch_sizes = [64, 128]

    results = []
    t0 = time.time()
    total = len(lrs) * len(hidden_dims) * len(dropouts) * len(batch_sizes)
    for i, lr in enumerate(lrs):
        for hd in hidden_dims:
            for do in dropouts:
                for bs in batch_sizes:
                    params = {"lr": lr, "hidden_dim": hd, "dropout": do, "batch_size": bs}
                    acc = train_and_evaluate(params, train_set, test_set, device)
                    results.append((acc, params))
                    print(f"  Trial {len(results)}/{total}: acc={acc:.4f}  "
                          f"lr={lr:.0e} hd={hd} do={do} bs={bs}")
    elapsed = time.time() - t0
    results.sort(key=lambda x: x[0], reverse=True)
    best_acc, best_p = results[0]
    convergence = [max(r[0] for r in results[:k+1]) for k in range(len(results))]
    print(f"  Best: {best_acc:.4f}  Params: {best_p}")
    return best_acc, best_p, len(results), elapsed, convergence


def random_search(train_set, test_set, device, n_trials=20):
    """Sample hyperparameters uniformly at random."""
    print("\n" + "=" * 60)
    print("RANDOM SEARCH")
    print("=" * 60)

    rng = np.random.RandomState(42)
    results = []
    t0 = time.time()
    for i in range(n_trials):
        params = {
            "lr": float(10 ** rng.uniform(-4, -1)),
            "hidden_dim": int(2 ** rng.randint(5, 10)),  # 32..512
            "dropout": float(rng.uniform(0, 0.5)),
            "batch_size": int(rng.choice([32, 64, 128, 256])),
        }
        acc = train_and_evaluate(params, train_set, test_set, device)
        results.append((acc, params))
        print(f"  Trial {i+1}/{n_trials}: acc={acc:.4f}  "
              f"lr={params['lr']:.2e} hd={params['hidden_dim']} "
              f"do={params['dropout']:.2f} bs={params['batch_size']}")
    elapsed = time.time() - t0
    results_sorted = sorted(results, key=lambda x: x[0], reverse=True)
    best_acc, best_p = results_sorted[0]
    convergence = [max(r[0] for r in results[:k+1]) for k in range(len(results))]
    print(f"  Best: {best_acc:.4f}  Params: {best_p}")
    return best_acc, best_p, n_trials, elapsed, convergence


def bayesian_optimization(train_set, test_set, device, n_trials=20):
    """
    Bayesian optimization with a Gaussian Process surrogate.
    Uses Expected Improvement as the acquisition function.
    """
    print("\n" + "=" * 60)
    print("BAYESIAN OPTIMIZATION (Gaussian Process + EI)")
    print("=" * 60)

    from model import GaussianProcessRegressor

    rng = np.random.RandomState(123)
    batch_choices = [32, 64, 128, 256]

    def encode(params):
        return np.array([
            np.log10(params["lr"]),
            np.log2(params["hidden_dim"]),
            params["dropout"],
            batch_choices.index(params["batch_size"]) / 3.0,
        ])

    def decode(x):
        return {
            "lr": float(10 ** np.clip(x[0], -4, -1)),
            "hidden_dim": int(2 ** np.clip(round(x[1]), 5, 9)),
            "dropout": float(np.clip(x[2], 0, 0.5)),
            "batch_size": batch_choices[int(np.clip(round(x[3] * 3), 0, 3))],
        }

    def expected_improvement(mu, sigma, best_y, xi=0.01):
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (mu - best_y - xi) / (sigma + 1e-9)
            from scipy.stats import norm
            ei = (mu - best_y - xi) * norm.cdf(z) + sigma * norm.pdf(z)
            ei = np.where(sigma > 1e-9, ei, 0.0)
        return ei

    X_obs, y_obs = [], []
    results = []
    t0 = time.time()

    n_init = min(5, n_trials)
    for i in range(n_init):
        params = {
            "lr": float(10 ** rng.uniform(-4, -1)),
            "hidden_dim": int(2 ** rng.randint(5, 10)),
            "dropout": float(rng.uniform(0, 0.5)),
            "batch_size": int(rng.choice(batch_choices)),
        }
        acc = train_and_evaluate(params, train_set, test_set, device)
        X_obs.append(encode(params))
        y_obs.append(acc)
        results.append((acc, params))
        print(f"  Init {i+1}/{n_init}: acc={acc:.4f}")

    gp = GaussianProcessRegressor(length_scale=1.0, noise=0.01)

    for i in range(n_init, n_trials):
        X_arr = np.array(X_obs)
        y_arr = np.array(y_obs)
        gp.fit(X_arr, y_arr)
        best_y = max(y_obs)

        best_ei = -1
        best_candidate = None
        for _ in range(200):
            cand = np.array([
                rng.uniform(-4, -1),
                rng.uniform(5, 9),
                rng.uniform(0, 0.5),
                rng.uniform(0, 1),
            ])
            mu, sigma = gp.predict(cand.reshape(1, -1))
            try:
                ei = expected_improvement(mu[0], sigma[0], best_y)
            except ImportError:
                z = (mu[0] - best_y - 0.01) / (sigma[0] + 1e-9)
                ei = max(0, mu[0] - best_y - 0.01) if sigma[0] < 1e-9 else \
                    (mu[0] - best_y - 0.01) * (0.5 * (1 + np.tanh(z * 0.7978))) + \
                    sigma[0] * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
            if ei > best_ei:
                best_ei = ei
                best_candidate = cand

        params = decode(best_candidate)
        acc = train_and_evaluate(params, train_set, test_set, device)
        X_obs.append(best_candidate)
        y_obs.append(acc)
        results.append((acc, params))
        print(f"  BO trial {i+1}/{n_trials}: acc={acc:.4f}  EI={best_ei:.4f}  "
              f"lr={params['lr']:.2e} hd={params['hidden_dim']}")

    elapsed = time.time() - t0
    best_idx = int(np.argmax(y_obs))
    best_acc = y_obs[best_idx]
    best_p = results[best_idx][1]
    convergence = [max(y_obs[:k+1]) for k in range(len(y_obs))]
    print(f"  Best: {best_acc:.4f}  Params: {best_p}")
    return best_acc, best_p, n_trials, elapsed, convergence


def hyperband_search(train_set, test_set, device, max_budget=20):
    """
    Hyperband: successive halving with multiple brackets.
    Budget unit = training epochs. Evaluates many configs cheaply,
    then promotes the best to longer training.
    """
    print("\n" + "=" * 60)
    print("HYPERBAND (Successive Halving)")
    print("=" * 60)

    rng = np.random.RandomState(99)
    eta = 3
    max_epochs = 9
    s_max = int(np.floor(np.log(max_epochs) / np.log(eta)))

    results = []
    total_configs = 0
    t0 = time.time()

    for s in range(s_max, -1, -1):
        n = int(np.ceil((s_max + 1) / (s + 1) * eta ** s))
        r = max_epochs * eta ** (-s)

        configs = []
        for _ in range(n):
            configs.append({
                "lr": float(10 ** rng.uniform(-4, -1)),
                "hidden_dim": int(2 ** rng.randint(5, 10)),
                "dropout": float(rng.uniform(0, 0.5)),
                "batch_size": int(rng.choice([32, 64, 128, 256])),
            })

        print(f"\n  Bracket s={s}: {n} configs, starting at {int(r)} epochs")

        for i in range(s + 1):
            n_i = int(np.floor(n * eta ** (-i)))
            r_i = int(max(1, r * eta ** i))

            scores = []
            for cfg in configs[:n_i]:
                acc = partial_train(cfg, train_set, test_set, device, epochs=r_i)
                scores.append((acc, cfg))
                total_configs += 1

            scores.sort(key=lambda x: x[0], reverse=True)
            results.extend(scores)

            keep = max(1, int(np.floor(n_i / eta)))
            configs = [s[1] for s in scores[:keep]]
            best_so_far = scores[0][0]
            print(f"    Round {i}: {n_i} configs × {r_i} epochs → "
                  f"keep top {keep}, best={best_so_far:.4f}")

            if total_configs >= max_budget:
                break
        if total_configs >= max_budget:
            break

    elapsed = time.time() - t0
    all_accs = [r[0] for r in results]
    best_idx = int(np.argmax(all_accs))
    best_acc = results[best_idx][0]
    best_p = results[best_idx][1]
    convergence = [max(all_accs[:k+1]) for k in range(len(all_accs))]
    print(f"  Best: {best_acc:.4f}  Params: {best_p}")
    return best_acc, best_p, total_configs, elapsed, convergence


def main():
    device = get_device()
    print(f"Device: {device}")
    print("Loading Fashion-MNIST (10K train subset for speed)...")
    train_set, test_set = load_data()

    summary = {}

    acc, params, trials, t, conv = grid_search(train_set, test_set, device)
    summary["Grid Search"] = (acc, params, trials, t, conv)

    acc, params, trials, t, conv = random_search(train_set, test_set, device, n_trials=20)
    summary["Random Search"] = (acc, params, trials, t, conv)

    try:
        acc, params, trials, t, conv = bayesian_optimization(
            train_set, test_set, device, n_trials=20
        )
        summary["Bayesian Opt"] = (acc, params, trials, t, conv)
    except Exception as e:
        print(f"  Bayesian optimization skipped: {e}")

    acc, params, trials, t, conv = hyperband_search(train_set, test_set, device, max_budget=20)
    summary["Hyperband"] = (acc, params, trials, t, conv)

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("HYPERPARAMETER OPTIMIZATION COMPARISON")
    print("=" * 70)
    print(f"{'Strategy':<16} {'Best Acc':>8} {'Trials':>7} {'Time (s)':>9}  Best Params")
    print("-" * 70)
    for name, (acc, params, trials, elapsed, _) in summary.items():
        p_str = (f"lr={params['lr']:.1e} hd={params['hidden_dim']} "
                 f"do={params['dropout']:.2f} bs={params['batch_size']}")
        print(f"{name:<16} {acc:>8.4f} {trials:>7} {elapsed:>9.1f}  {p_str}")

    print("\n" + "-" * 70)
    print("KEY INSIGHTS:")
    print("  - Random search explores the space more efficiently than grid search")
    print("    (Bergstra & Bengio, 2012): important dims get more unique values")
    print("  - Bayesian optimization focuses on promising regions using a GP surrogate")
    print("  - Hyperband allocates budget adaptively: many cheap evals → few expensive ones")
    print("  - For low-dimensional problems, random search is a surprisingly strong baseline")


if __name__ == "__main__":
    main()
