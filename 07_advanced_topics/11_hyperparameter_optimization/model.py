"""
Hyperparameter Optimization — PyTorch Tools

Self-contained HPO framework: grid search, random search, Bayesian optimization
(Gaussian Process + Expected Improvement), and Hyperband successive halving.

No optuna dependency. All optimizers share a common interface.
"""

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Protocol, Tuple
from scipy.stats import norm
from scipy.spatial.distance import cdist
import time


# ============================================================
# Search Space
# ============================================================

@dataclass
class ContinuousParam:
    low: float
    high: float
    log_scale: bool = False

    def sample(self, rng: np.random.Generator) -> float:
        if self.log_scale:
            return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def grid(self, n: int) -> List[float]:
        if self.log_scale:
            return list(np.exp(np.linspace(np.log(self.low), np.log(self.high), n)))
        return list(np.linspace(self.low, self.high, n))


@dataclass
class IntegerParam:
    low: int
    high: int

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.low, self.high + 1))

    def grid(self, n: int) -> List[int]:
        values = np.linspace(self.low, self.high, min(n, self.high - self.low + 1))
        return sorted(set(int(round(v)) for v in values))


@dataclass
class CategoricalParam:
    choices: List[Any]

    def sample(self, rng: np.random.Generator) -> Any:
        return self.choices[rng.integers(0, len(self.choices))]

    def grid(self, n: int) -> List[Any]:
        return self.choices


ParamType = ContinuousParam | IntegerParam | CategoricalParam


class HyperparameterSpace:
    """Define a search space with mixed parameter types."""

    def __init__(self):
        self.params: Dict[str, ParamType] = {}

    def add_continuous(self, name: str, low: float, high: float, log_scale: bool = False):
        self.params[name] = ContinuousParam(low, high, log_scale)
        return self

    def add_integer(self, name: str, low: int, high: int):
        self.params[name] = IntegerParam(low, high)
        return self

    def add_categorical(self, name: str, choices: List[Any]):
        self.params[name] = CategoricalParam(choices)
        return self

    def sample(self, rng: Optional[np.random.Generator] = None) -> Dict[str, Any]:
        rng = rng or np.random.default_rng()
        return {name: p.sample(rng) for name, p in self.params.items()}

    def encode(self, config: Dict[str, Any]) -> np.ndarray:
        """Encode config to continuous vector for GP."""
        encoded = []
        for name, p in self.params.items():
            val = config[name]
            if isinstance(p, ContinuousParam):
                if p.log_scale:
                    encoded.append((np.log(val) - np.log(p.low)) / (np.log(p.high) - np.log(p.low)))
                else:
                    encoded.append((val - p.low) / (p.high - p.low))
            elif isinstance(p, IntegerParam):
                encoded.append((val - p.low) / max(p.high - p.low, 1))
            elif isinstance(p, CategoricalParam):
                encoded.append(p.choices.index(val) / max(len(p.choices) - 1, 1))
        return np.array(encoded, dtype=np.float64)


# ============================================================
# Optimization History
# ============================================================

@dataclass
class Trial:
    config: Dict[str, Any]
    score: float
    duration: float
    epoch: int = 0

@dataclass
class OptimizationHistory:
    trials: List[Trial] = field(default_factory=list)

    def add(self, config: Dict[str, Any], score: float, duration: float, epoch: int = 0):
        self.trials.append(Trial(config, score, duration, epoch))

    @property
    def best(self) -> Optional[Trial]:
        return max(self.trials, key=lambda t: t.score) if self.trials else None

    def convergence_curve(self) -> List[float]:
        """Running best score after each trial."""
        best_so_far, curve = -float('inf'), []
        for t in self.trials:
            best_so_far = max(best_so_far, t.score)
            curve.append(best_so_far)
        return curve

    def summary(self) -> str:
        if not self.trials:
            return "No trials recorded."
        b = self.best
        total_time = sum(t.duration for t in self.trials)
        return (f"Trials: {len(self.trials)} | Best score: {b.score:.4f} | "
                f"Total time: {total_time:.1f}s | Best config: {b.config}")


# ============================================================
# Objective Function Protocol
# ============================================================

class ObjectiveFunction(Protocol):
    def __call__(self, config: Dict[str, Any], max_epochs: int) -> float: ...


# ============================================================
# Grid Search
# ============================================================

class GridSearchOptimizer:
    def __init__(self, space: HyperparameterSpace, points_per_dim: int = 3):
        self.space = space
        self.points_per_dim = points_per_dim
        self.history = OptimizationHistory()

    def optimize(self, objective: ObjectiveFunction, max_epochs: int = 10) -> OptimizationHistory:
        grids = {name: p.grid(self.points_per_dim) for name, p in self.space.params.items()}
        names = list(grids.keys())
        from itertools import product
        for combo in product(*(grids[n] for n in names)):
            config = dict(zip(names, combo))
            t0 = time.time()
            score = objective(config, max_epochs)
            self.history.add(config, score, time.time() - t0)
        return self.history


# ============================================================
# Random Search
# ============================================================

class RandomSearchOptimizer:
    def __init__(self, space: HyperparameterSpace, n_trials: int = 20, seed: int = 42):
        self.space = space
        self.n_trials = n_trials
        self.rng = np.random.default_rng(seed)
        self.history = OptimizationHistory()

    def optimize(self, objective: ObjectiveFunction, max_epochs: int = 10) -> OptimizationHistory:
        for _ in range(self.n_trials):
            config = self.space.sample(self.rng)
            t0 = time.time()
            score = objective(config, max_epochs)
            self.history.add(config, score, time.time() - t0)
        return self.history


# ============================================================
# Bayesian Optimization (Gaussian Process + EI)
# ============================================================

class GaussianProcess:
    """Minimal GP regressor with RBF kernel for Bayesian optimization."""

    def __init__(self, length_scale: float = 1.0, noise: float = 1e-6):
        self.length_scale = length_scale
        self.noise = noise
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.K_inv: Optional[np.ndarray] = None

    def _kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        dists = cdist(X1, X2, metric='sqeuclidean')
        return np.exp(-0.5 * dists / (self.length_scale ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_train = X
        self.y_train = y
        K = self._kernel(X, X) + self.noise * np.eye(len(X))
        self.K_inv = np.linalg.inv(K)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K_star = self._kernel(X, self.X_train)
        K_ss = self._kernel(X, X)
        mu = K_star @ self.K_inv @ self.y_train
        cov = K_ss - K_star @ self.K_inv @ K_star.T
        sigma = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        return mu, sigma


class BayesianOptimizer:
    """BO with GP surrogate and Expected Improvement acquisition."""

    def __init__(self, space: HyperparameterSpace, n_initial: int = 5,
                 n_trials: int = 20, seed: int = 42):
        self.space = space
        self.n_initial = n_initial
        self.n_trials = n_trials
        self.rng = np.random.default_rng(seed)
        self.gp = GaussianProcess()
        self.history = OptimizationHistory()

    def _expected_improvement(self, mu: np.ndarray, sigma: np.ndarray, best_y: float) -> np.ndarray:
        with np.errstate(divide='ignore', invalid='ignore'):
            z = (mu - best_y) / sigma
            ei = (mu - best_y) * norm.cdf(z) + sigma * norm.pdf(z)
            ei[sigma < 1e-10] = 0.0
        return ei

    def _suggest(self, n_candidates: int = 200) -> Dict[str, Any]:
        candidates = [self.space.sample(self.rng) for _ in range(n_candidates)]
        X_cand = np.array([self.space.encode(c) for c in candidates])
        mu, sigma = self.gp.predict(X_cand)
        best_y = max(t.score for t in self.history.trials)
        ei = self._expected_improvement(mu, sigma, best_y)
        return candidates[np.argmax(ei)]

    def optimize(self, objective: ObjectiveFunction, max_epochs: int = 10) -> OptimizationHistory:
        for i in range(self.n_trials):
            if i < self.n_initial:
                config = self.space.sample(self.rng)
            else:
                X = np.array([self.space.encode(t.config) for t in self.history.trials])
                y = np.array([t.score for t in self.history.trials])
                self.gp.fit(X, y)
                config = self._suggest()
            t0 = time.time()
            score = objective(config, max_epochs)
            self.history.add(config, score, time.time() - t0)
        return self.history


# ============================================================
# Hyperband (Successive Halving)
# ============================================================

class HyperbandScheduler:
    """Successive halving: start many configs cheap, keep best half, double budget."""

    def __init__(self, space: HyperparameterSpace, max_epochs: int = 27,
                 eta: int = 3, seed: int = 42):
        self.space = space
        self.max_epochs = max_epochs
        self.eta = eta
        self.rng = np.random.default_rng(seed)
        self.history = OptimizationHistory()

    def optimize(self, objective: ObjectiveFunction, **kwargs) -> OptimizationHistory:
        s_max = int(np.floor(np.log(self.max_epochs) / np.log(self.eta)))
        for s in range(s_max, -1, -1):
            n = int(np.ceil((s_max + 1) / (s + 1)) * (self.eta ** s))
            r = self.max_epochs / (self.eta ** s)
            configs = [self.space.sample(self.rng) for _ in range(n)]
            for i in range(s + 1):
                n_i = int(np.floor(n / (self.eta ** i)))
                r_i = int(np.ceil(r * (self.eta ** i)))
                scores = []
                for config in configs[:n_i]:
                    t0 = time.time()
                    score = objective(config, r_i)
                    duration = time.time() - t0
                    scores.append(score)
                    self.history.add(config, score, duration, epoch=r_i)
                if i < s:
                    ranked = sorted(zip(scores, configs), key=lambda x: -x[0])
                    keep = max(1, int(np.floor(n_i / self.eta)))
                    configs = [c for _, c in ranked[:keep]]
        return self.history


# ============================================================
# MLP Objective for Fashion-MNIST
# ============================================================

class MLPObjective:
    """Train an MLP on Fashion-MNIST and return validation accuracy."""

    def __init__(self, device: torch.device = None, subset_size: int = 5000):
        self.device = device or torch.device('cpu')
        self.subset_size = subset_size
        self._data = None

    def _load_data(self):
        if self._data is not None:
            return self._data
        from torchvision import datasets, transforms
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        try:
            full = datasets.FashionMNIST('/tmp/data', train=True, download=True, transform=transform)
        except Exception:
            full = datasets.FashionMNIST('/tmp/data', train=True, download=False, transform=transform)
        indices = torch.randperm(len(full))[:self.subset_size]
        n_train = int(0.8 * len(indices))
        train_idx, val_idx = indices[:n_train], indices[n_train:]
        train_set = torch.utils.data.Subset(full, train_idx)
        val_set = torch.utils.data.Subset(full, val_idx)
        self._data = (train_set, val_set)
        return self._data

    def __call__(self, config: Dict[str, Any], max_epochs: int) -> float:
        train_set, val_set = self._load_data()
        hidden = int(config.get('hidden_size', 128))
        lr = float(config.get('lr', 1e-3))
        dropout = float(config.get('dropout', 0.0))
        batch_size = int(config.get('batch_size', 64))

        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 10),
        ).to(self.device)

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)

        model.train()
        for _ in range(max_epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()

        model.eval()
        val_loader = torch.utils.data.DataLoader(val_set, batch_size=256)
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += len(y)
        return correct / total
