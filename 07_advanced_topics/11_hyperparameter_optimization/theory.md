# Hyperparameter Optimization — Searching the Space Around the Model

## The Problem

Learning rate, width, dropout, batch size: these are not learned by gradient descent, yet they often matter more than the architecture. HPO is **black-box optimization**:
```
λ* = argmin_{λ ∈ Λ} f(λ),     f(λ) = validation loss after training with λ
```
f is expensive (each evaluation is a training run), noisy, has no gradients, and mixes continuous, integer and categorical dimensions.

## Grid Search

Evaluate every combination on a fixed grid. The cost is k^d for k values per dimension in d dimensions: exponential. Worse, if only one hyperparameter really matters, a 9-point grid in 2D tests just **3 distinct values** of it.

## Random Search

Sample configurations independently from the search space. Bergstra & Bengio (2012): most functions have **low effective dimensionality**, since only a few hyperparameters matter. With n random trials, every trial tests a new value of each important dimension. Simple, parallel, and a strong baseline.

Sample scale parameters (learning rate, weight decay) **log-uniformly**.

## Bayesian Optimization

Use past evaluations to decide where to look next.

1. **Surrogate model:** a Gaussian Process gives a posterior over f:
   ```
   μ(x) = k*ᵀ (K + σ²I)⁻¹ y
   σ²(x) = k(x,x) − k*ᵀ (K + σ²I)⁻¹ k*
   ```
   with an RBF kernel k(x,x') = exp(−‖x − x'‖² / 2ℓ²).

2. **Acquisition function:** Expected Improvement over the best value so far f*:
   ```
   EI(x) = (f* − μ − ξ) Φ(Z) + σ φ(Z),     Z = (f* − μ − ξ) / σ
   ```
   High where μ is promising (exploitation) *or* σ is large (exploration).

3. Evaluate f at argmax EI, add the point, refit, repeat.

GPs scale as O(n³) in the number of observations and struggle above about 20 dimensions.

## TPE (Tree-structured Parzen Estimator)

Instead of modeling p(y | x), model p(x | y). Split the observations at a quantile γ into "good" and "bad":
```
l(x) = p(x | y < y_γ)       g(x) = p(x | y ≥ y_γ)
```
Fit each with kernel density estimates. EI turns out to be monotonic in l(x)/g(x), so sample candidates from l and pick the one maximizing the ratio. It handles conditional and categorical spaces naturally, and it is the default in Optuna and Hyperopt.

## Successive Halving and Hyperband

Most bad configurations are visibly bad early in training, so stop them early:
```
Start n configs with budget b
Repeat: keep the top 1/η, multiply the budget by η
```
Hyperband runs several brackets with different (n, b) trade-offs, hedging against configurations that only look good late. BOHB combines this with TPE-style sampling.

## Connection to the Code

- `branin`, `asymmetric_objective`, `noisy_training_simulator`: test functions, including one where only one dimension matters and one with a training budget.
- `grid_search`, `random_search`: the baselines.
- `GaussianProcess`, `expected_improvement`, `bayesian_optimization`: the full BO loop.
- `kde_estimate`, `tpe_optimization`: TPE.
- `successive_halving`: budget-adaptive early stopping.

## References
- Bergstra & Bengio (2012) "Random Search for Hyper-Parameter Optimization"
- Snoek, Larochelle & Adams (2012) "Practical Bayesian Optimization of Machine Learning Algorithms"
- Bergstra et al. (2011) "Algorithms for Hyper-Parameter Optimization" (TPE)
- Jamieson & Talwalkar (2016) "Non-stochastic Best Arm Identification and Hyperparameter Optimization"
- Li et al. (2018) "Hyperband"
- Falkner, Klein & Hutter (2018) "BOHB"
