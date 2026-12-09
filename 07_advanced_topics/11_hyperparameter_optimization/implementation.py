"""
Hyperparameter Optimization from Scratch
========================================

Implements grid search, random search, Bayesian optimization with Gaussian
Processes, Tree-structured Parzen Estimators (TPE), and Successive Halving
(Hyperband) — all in pure NumPy.

Key insight: hyperparameter optimization is itself an optimization problem,
but over an expensive black-box function (training a model). The methods here
trade off exploration vs exploitation to find good hyperparameters with as
few evaluations as possible.
"""

import numpy as np
from itertools import product
import time


# ============================================================================
# SYNTHETIC OBJECTIVE FUNCTIONS
# ============================================================================

def branin(x1, x2):
    """Branin function — classic 2D optimization benchmark.

    Three global minima at ~0.398. Domain: x1 in [-5, 10], x2 in [0, 15].
    We negate it because our optimizers maximize.
    """
    a, b, c = 1.0, 5.1 / (4 * np.pi**2), 5.0 / np.pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * np.pi)
    val = a * (x2 - b * x1**2 + c * x1 - r)**2 + s * (1 - t) * np.cos(x1) + s
    return -val  # negate for maximization


def asymmetric_objective(x1, x2):
    """Objective that depends mainly on x1, barely on x2.

    This demonstrates why random search beats grid search:
    grid search wastes evaluations on x2, while random search
    explores x1 more thoroughly (Bergstra & Bengio, 2012).
    """
    return -(x1 - 0.3)**2 - 0.01 * (x2 - 0.5)**2


def noisy_training_simulator(config, budget):
    """Simulate a training run: score improves with budget, varies with config.

    Args:
        config: dict with 'lr' and 'hidden_dim'
        budget: number of epochs (resource allocation)
    Returns:
        validation score (higher is better)
    """
    lr, hd = config['lr'], config['hidden_dim']
    optimal_lr, optimal_hd = 0.003, 256
    lr_penalty = -50 * (np.log10(lr) - np.log10(optimal_lr))**2
    hd_penalty = -((hd - optimal_hd) / 200)**2
    base_score = 90 + lr_penalty + hd_penalty
    learning_curve = base_score * (1 - np.exp(-budget / 10))
    noise = np.random.randn() * 0.5
    return float(np.clip(learning_curve + noise, 0, 100))


# ============================================================================
# PART 1: GRID SEARCH
# ============================================================================

def grid_search(objective, param_grid, verbose=True):
    """Exhaustive search over all combinations in a parameter grid.

    Complexity: O(k^d) where k = values per dimension, d = dimensions.
    For k=10 and d=5, that is 100,000 evaluations — quickly intractable.
    """
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    total = 1
    for v in values:
        total *= len(v)

    if verbose:
        print(f"Grid search: {total} combinations "
              f"({' x '.join(str(len(v)) for v in values)})")

    best_score, best_params = -np.inf, None
    all_results = []

    for combo in product(*values):
        params = dict(zip(keys, combo))
        score = objective(**params)
        all_results.append((params, score))
        if score > best_score:
            best_score = score
            best_params = params.copy()

    return best_params, best_score, all_results


# ============================================================================
# PART 2: RANDOM SEARCH
# ============================================================================

def random_search(objective, param_ranges, n_trials=50, verbose=True):
    """Sample random combinations from continuous ranges.

    Bergstra & Bengio (2012) showed that random search is more efficient
    than grid search when only a few hyperparameters matter. With a grid,
    if the objective depends on 1 of d dimensions, you get only k^(1/d)
    unique values along that dimension. Random search gives n unique values.
    """
    if verbose:
        print(f"Random search: {n_trials} trials")

    best_score, best_params = -np.inf, None
    all_results = []

    for _ in range(n_trials):
        params = {}
        for key, (lo, hi, scale) in param_ranges.items():
            if scale == 'log':
                params[key] = np.exp(np.random.uniform(np.log(lo), np.log(hi)))
            else:
                params[key] = np.random.uniform(lo, hi)

        score = objective(**params)
        all_results.append((params, score))
        if score > best_score:
            best_score = score
            best_params = params.copy()

    return best_params, best_score, all_results


# ============================================================================
# PART 3: BAYESIAN OPTIMIZATION WITH GAUSSIAN PROCESSES
# ============================================================================

class GaussianProcess:
    """Minimal GP regressor with RBF kernel for Bayesian optimization.

    The GP models the objective function as a distribution over functions.
    Given observed points, it provides a posterior mean (prediction) and
    variance (uncertainty) at any new point. This lets us balance
    exploration (high uncertainty) and exploitation (high predicted value).
    """

    def __init__(self, length_scale=1.0, noise=1e-6):
        self.length_scale = length_scale
        self.noise = noise
        self.X_train = None
        self.y_train = None
        self.K_inv = None

    def _rbf_kernel(self, X1, X2):
        sq_dist = np.sum(X1**2, axis=1, keepdims=True) \
                  - 2 * X1 @ X2.T \
                  + np.sum(X2**2, axis=1, keepdims=True).T
        return np.exp(-0.5 * sq_dist / self.length_scale**2)

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        K = self._rbf_kernel(self.X_train, self.X_train)
        K += self.noise * np.eye(len(K))
        self.K_inv = np.linalg.inv(K)

    def predict(self, X):
        X = np.array(X)
        K_s = self._rbf_kernel(X, self.X_train)
        K_ss = self._rbf_kernel(X, X)
        mu = K_s @ self.K_inv @ self.y_train
        cov = K_ss - K_s @ self.K_inv @ K_s.T
        sigma = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        return mu, sigma


def expected_improvement(mu, sigma, best_y, xi=0.01):
    """Expected Improvement acquisition function.

    EI(x) = E[max(f(x) - f(x*) - xi, 0)]

    Balances exploitation (high mu) and exploration (high sigma).
    xi > 0 encourages exploration.
    """
    improvement = mu - best_y - xi
    Z = improvement / (sigma + 1e-10)
    # Approximate Phi and phi with numpy
    phi = np.exp(-0.5 * Z**2) / np.sqrt(2 * np.pi)
    Phi = 0.5 * (1 + np.vectorize(lambda z: np.tanh(z * 0.7978845608))(Z))
    ei = improvement * Phi + sigma * phi
    ei[sigma < 1e-10] = 0.0
    return ei


def bayesian_optimization(objective, param_ranges, n_trials=30,
                          n_initial=5, verbose=True):
    """Bayesian optimization with GP surrogate and EI acquisition.

    1. Evaluate n_initial random points
    2. Fit GP to observations
    3. Maximize EI to pick next point
    4. Evaluate and repeat
    """
    if verbose:
        print(f"Bayesian optimization: {n_trials} trials "
              f"({n_initial} initial random)")

    keys = list(param_ranges.keys())
    bounds = [(lo, hi) for lo, hi, _ in param_ranges.values()]
    scales = [s for _, _, s in param_ranges.values()]

    def sample_random():
        x = []
        for (lo, hi), scale in zip(bounds, scales):
            if scale == 'log':
                x.append(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
            else:
                x.append(np.random.uniform(lo, hi))
        return np.array(x)

    def to_unit(x):
        result = []
        for i, ((lo, hi), scale) in enumerate(zip(bounds, scales)):
            if scale == 'log':
                result.append((np.log(x[i]) - np.log(lo)) /
                              (np.log(hi) - np.log(lo)))
            else:
                result.append((x[i] - lo) / (hi - lo))
        return np.array(result)

    X_observed, y_observed = [], []
    all_results = []

    # Initial random evaluations
    for _ in range(n_initial):
        x = sample_random()
        params = dict(zip(keys, x))
        score = objective(**params)
        X_observed.append(to_unit(x))
        y_observed.append(score)
        all_results.append((params, score))

    gp = GaussianProcess(length_scale=0.5, noise=1e-4)

    # BO loop
    for t in range(n_initial, n_trials):
        gp.fit(np.array(X_observed), np.array(y_observed))

        # Maximize EI over a grid of candidates
        candidates = np.random.rand(1000, len(keys))
        mu, sigma = gp.predict(candidates)
        ei = expected_improvement(mu, sigma, max(y_observed))
        best_idx = np.argmax(ei)
        x_unit = candidates[best_idx]

        # Convert back to original scale
        x_orig = []
        for i, ((lo, hi), scale) in enumerate(zip(bounds, scales)):
            if scale == 'log':
                x_orig.append(np.exp(x_unit[i] * (np.log(hi) - np.log(lo))
                                     + np.log(lo)))
            else:
                x_orig.append(x_unit[i] * (hi - lo) + lo)

        params = dict(zip(keys, x_orig))
        score = objective(**params)
        X_observed.append(x_unit)
        y_observed.append(score)
        all_results.append((params, score))

    best_idx = np.argmax(y_observed)
    best_params = all_results[best_idx][0]
    best_score = y_observed[best_idx]
    return best_params, best_score, all_results


# ============================================================================
# PART 4: TPE (TREE-STRUCTURED PARZEN ESTIMATOR)
# ============================================================================

def kde_estimate(samples, x, bandwidth=0.1):
    """Kernel Density Estimation with Gaussian kernel."""
    if len(samples) == 0:
        return np.ones_like(x) * 1e-10
    diffs = x[:, None] - samples[None, :]
    return np.mean(np.exp(-0.5 * (diffs / bandwidth)**2)
                   / (bandwidth * np.sqrt(2 * np.pi)), axis=1)


def tpe_optimization(objective, param_ranges, n_trials=30,
                     n_initial=10, gamma=0.25, verbose=True):
    """Tree-structured Parzen Estimator (the engine behind Optuna).

    Instead of modeling P(y|x) like a GP, TPE models P(x|y):
      - Split observations into "good" (top gamma quantile) and "bad"
      - Fit KDE to each: l(x) = P(x | y < y*), g(x) = P(x | y >= y*)
      - Acquisition proportional to l(x) / g(x)

    This is cheaper than GP (no matrix inversion) and handles
    conditional/tree-structured spaces naturally.
    """
    if verbose:
        print(f"TPE: {n_trials} trials ({n_initial} initial, gamma={gamma})")

    keys = list(param_ranges.keys())
    bounds = [(lo, hi) for lo, hi, _ in param_ranges.values()]
    scales = [s for _, _, s in param_ranges.values()]

    def sample_random():
        x = []
        for (lo, hi), scale in zip(bounds, scales):
            if scale == 'log':
                x.append(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
            else:
                x.append(np.random.uniform(lo, hi))
        return x

    all_params, all_scores = [], []
    all_results = []

    # Initial random phase
    for _ in range(n_initial):
        x = sample_random()
        params = dict(zip(keys, x))
        score = objective(**params)
        all_params.append(x)
        all_scores.append(score)
        all_results.append((params, score))

    # TPE loop
    for t in range(n_initial, n_trials):
        scores = np.array(all_scores)
        threshold = np.quantile(scores, 1 - gamma)

        good_mask = scores >= threshold
        bad_mask = ~good_mask
        good_params = np.array(all_params)[good_mask]
        bad_params = np.array(all_params)[bad_mask]

        best_x, best_ratio = None, -np.inf
        # Sample candidates and pick one with best l(x)/g(x)
        for _ in range(200):
            x_cand = sample_random()
            ratio = 1.0
            for d in range(len(keys)):
                (lo, hi), scale = bounds[d], scales[d]
                if scale == 'log':
                    val = np.log(x_cand[d])
                    g_vals = np.log(good_params[:, d]) if len(good_params) > 0 else np.array([])
                    b_vals = np.log(bad_params[:, d]) if len(bad_params) > 0 else np.array([])
                    bw = (np.log(hi) - np.log(lo)) * 0.2
                else:
                    val = x_cand[d]
                    g_vals = good_params[:, d] if len(good_params) > 0 else np.array([])
                    b_vals = bad_params[:, d] if len(bad_params) > 0 else np.array([])
                    bw = (hi - lo) * 0.2

                l_x = kde_estimate(g_vals, np.array([val]), bw)[0] if len(g_vals) > 0 else 1e-10
                g_x = kde_estimate(b_vals, np.array([val]), bw)[0] if len(b_vals) > 0 else 1e-10
                ratio *= (l_x + 1e-10) / (g_x + 1e-10)

            if ratio > best_ratio:
                best_ratio = ratio
                best_x = x_cand

        params = dict(zip(keys, best_x))
        score = objective(**params)
        all_params.append(best_x)
        all_scores.append(score)
        all_results.append((params, score))

    best_idx = np.argmax(all_scores)
    return all_results[best_idx][0], all_scores[best_idx], all_results


# ============================================================================
# PART 5: SUCCESSIVE HALVING (HYPERBAND)
# ============================================================================

def successive_halving(objective_with_budget, param_sampler,
                       max_budget=81, eta=3, verbose=True):
    """Successive Halving: aggressively prune bad configurations.

    Start with many configurations at a small budget. Evaluate all,
    keep the top 1/eta fraction, increase budget by eta. Repeat.

    Total cost ≈ n * max_budget (same as training n configs to completion),
    but explores many more configurations in the early rounds.

    Args:
        objective_with_budget: f(config, budget) -> score
        param_sampler: callable returning a random config dict
        max_budget: maximum resource per configuration
        eta: reduction factor (keep top 1/eta each round)
    """
    s_max = int(np.floor(np.log(max_budget) / np.log(eta)))
    n = int(np.ceil((s_max + 1) * eta**s_max / (s_max + 1)))
    budget = max_budget / eta**s_max

    if verbose:
        print(f"Successive Halving: {n} initial configs, "
              f"{s_max + 1} rounds, eta={eta}")
        print(f"  Round budgets: {[int(budget * eta**i) for i in range(s_max + 1)]}")
        print(f"  Configs per round: {[max(1, int(n / eta**i)) for i in range(s_max + 1)]}")

    configs = [param_sampler() for _ in range(n)]
    all_results = []

    for i in range(s_max + 1):
        n_i = max(1, int(n / eta**i))
        r_i = int(budget * eta**i)

        scores = []
        for config in configs[:n_i]:
            score = objective_with_budget(config, r_i)
            scores.append(score)
            all_results.append(({'config': config, 'budget': r_i}, score))

        if verbose:
            print(f"  Round {i}: {n_i} configs @ budget={r_i}, "
                  f"best={max(scores):.3f}, worst={min(scores):.3f}")

        # Keep top 1/eta configs
        if i < s_max:
            ranked = np.argsort(scores)[::-1]
            n_keep = max(1, int(n_i / eta))
            configs = [configs[j] for j in ranked[:n_keep]]

    best_idx = np.argmax([s for _, s in all_results])
    return all_results[best_idx][0], all_results[best_idx][1], all_results


# ============================================================================
# DEMO
# ============================================================================

def demo():
    """Run all hyperparameter optimization methods and compare."""
    np.random.seed(42)
    print("=" * 70)
    print("HYPERPARAMETER OPTIMIZATION FROM SCRATCH")
    print("=" * 70)

    # --- PART 1: Grid Search ---
    print("\n" + "=" * 70)
    print("PART 1: Grid Search")
    print("=" * 70)
    grid = {'x1': np.linspace(-5, 10, 10), 'x2': np.linspace(0, 15, 10)}
    best_p, best_s, results = grid_search(branin, grid)
    print(f"Best: score={best_s:.4f} at x1={best_p['x1']:.3f}, x2={best_p['x2']:.3f}")
    print(f"Evaluations: {len(results)}")
    print("Note: scales as O(k^d) — 10^2=100 for 2D, 10^5=100K for 5D!")

    # --- PART 2: Random Search ---
    print("\n" + "=" * 70)
    print("PART 2: Random Search vs Grid Search")
    print("=" * 70)
    print("Objective depends mainly on x1, barely on x2 (asymmetric).")

    grid_asym = {'x1': np.linspace(0, 1, 5), 'x2': np.linspace(0, 1, 5)}
    _, gs_score, gs_results = grid_search(asymmetric_objective, grid_asym,
                                          verbose=False)
    ranges = {'x1': (0, 1, 'linear'), 'x2': (0, 1, 'linear')}
    _, rs_score, rs_results = random_search(asymmetric_objective, ranges,
                                            n_trials=25, verbose=False)

    gs_x1_unique = len(set(r[0]['x1'] for r in gs_results))
    rs_x1_unique = len(set(round(r[0]['x1'], 4) for r in rs_results))
    print(f"Grid (25 evals): unique x1 values={gs_x1_unique}, best={gs_score:.6f}")
    print(f"Random (25 evals): unique x1 values={rs_x1_unique}, best={rs_score:.6f}")
    print("Random explores the important dimension (x1) much more thoroughly!")

    # --- PART 3: Bayesian Optimization ---
    print("\n" + "=" * 70)
    print("PART 3: Bayesian Optimization")
    print("=" * 70)
    ranges_branin = {'x1': (-5, 10, 'linear'), 'x2': (0, 15, 'linear')}
    best_p, best_s, bo_results = bayesian_optimization(
        branin, ranges_branin, n_trials=30, n_initial=5)
    print(f"Best: score={best_s:.4f} at x1={best_p['x1']:.3f}, x2={best_p['x2']:.3f}")

    # Compare convergence
    bo_cummax = np.maximum.accumulate([s for _, s in bo_results])
    _, _, rand_results = random_search(branin, ranges_branin, n_trials=30,
                                       verbose=False)
    rs_cummax = np.maximum.accumulate([s for _, s in rand_results])
    print(f"\nConvergence (best found after N evaluations):")
    for n in [5, 10, 15, 20, 25, 30]:
        bo_val = bo_cummax[min(n-1, len(bo_cummax)-1)]
        rs_val = rs_cummax[min(n-1, len(rs_cummax)-1)]
        print(f"  N={n:2d}: BO={bo_val:.4f}, Random={rs_val:.4f}")

    # --- PART 4: TPE ---
    print("\n" + "=" * 70)
    print("PART 4: TPE (Tree-structured Parzen Estimator)")
    print("=" * 70)
    best_p, best_s, tpe_results = tpe_optimization(
        branin, ranges_branin, n_trials=30, n_initial=10)
    print(f"Best: score={best_s:.4f} at x1={best_p['x1']:.3f}, x2={best_p['x2']:.3f}")

    # --- PART 5: Successive Halving ---
    print("\n" + "=" * 70)
    print("PART 5: Successive Halving (Hyperband)")
    print("=" * 70)

    def sampler():
        return {
            'lr': 10**np.random.uniform(-4, -1),
            'hidden_dim': np.random.choice([64, 128, 256, 512])
        }

    best_result, best_s, sh_results = successive_halving(
        noisy_training_simulator, sampler, max_budget=81, eta=3)
    print(f"\nBest: score={best_s:.2f} with config={best_result['config']}, "
          f"budget={best_result['budget']}")
    total_budget = sum(r[0]['budget'] for r in sh_results)
    n_configs = len(set(id(r[0]['config']) for r in sh_results))
    full_train_budget = len(sh_results) * 81
    print(f"Total budget used: {total_budget} (vs {full_train_budget} for full training)")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY: Method Comparison on Branin Function")
    print("=" * 70)
    print(f"{'Method':<25} {'Best Score':>12} {'Evaluations':>12}")
    print("-" * 50)
    print(f"{'Grid Search (10x10)':<25} {best_s:.4f}{100:>12}")
    print(f"{'Random Search':<25} {rs_cummax[-1]:.4f}{30:>12}")
    print(f"{'Bayesian Optimization':<25} {bo_cummax[-1]:.4f}{30:>12}")
    tpe_cummax = np.maximum.accumulate([s for _, s in tpe_results])
    print(f"{'TPE':<25} {tpe_cummax[-1]:.4f}{30:>12}")

    print("\nKey takeaways:")
    print("  1. Grid search is exhaustive but scales exponentially with dimensions")
    print("  2. Random search is a surprisingly strong baseline")
    print("  3. Bayesian optimization converges faster by modeling the objective")
    print("  4. TPE is cheaper than GP-based BO and handles structured spaces")
    print("  5. Successive halving saves budget by early-stopping bad configs")


if __name__ == "__main__":
    demo()
