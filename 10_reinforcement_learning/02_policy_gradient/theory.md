# Policy Gradient Methods

## Why Optimize the Policy Directly?

Value-based methods (Q-learning, DQN) learn Q and act greedily. That breaks down when:
- Actions are **continuous** (argmax over infinitely many actions)
- The best policy is **stochastic** (e.g. rock-paper-scissors)
- A tiny change in Q flips the argmax, so the policy jumps around

Policy gradient methods parameterize π_θ(a|s) directly and do gradient ascent on expected return.

---

## The Objective

```
J(θ) = E_{τ ~ π_θ}[ R(τ) ],     τ = (s_0, a_0, r_0, s_1, ...)
```

The problem: the expectation is over trajectories that π_θ itself generates, and the environment dynamics are unknown and not differentiable.

---

## The Policy Gradient Theorem

**Log-derivative trick:** ∇_θ p(τ) = p(τ) ∇_θ log p(τ).

The probability of a trajectory is:
```
p(τ) = p(s_0) Π_t π_θ(a_t|s_t) P(s_{t+1}|s_t, a_t)
```
Taking the log turns the product into a sum, and the dynamics terms don't depend on θ, so they **vanish** from the gradient:
```
∇_θ J = E_τ [ Σ_t ∇_θ log π_θ(a_t|s_t) · G_t ]
```

You never need a model of the environment, only the gradient of the log-probability of the actions you took.

**Intuition:** if an action led to a high return, make it more likely; if it led to a low return, make it less likely.

---

## REINFORCE

```
for each episode:
    collect τ with π_θ
    compute G_t = Σ_k γ^k r_{t+k}
    θ ← θ + α Σ_t ∇ log π_θ(a_t|s_t) G_t
```

This is an unbiased Monte Carlo estimate, but its **variance is enormous**. Every action in a good episode gets credit, including the bad ones.

---

## Baselines: Free Variance Reduction

Subtracting any function of the state b(s) leaves the gradient unbiased:
```
E_a[ ∇ log π(a|s) · b(s) ] = b(s) ∇ Σ_a π(a|s) = b(s) ∇ 1 = 0
```

The natural choice is b(s) = V(s), which gives the **advantage**:
```
A(s, a) = Q(s, a) - V(s)      "how much better than average was this action?"
```

---

## Actor-Critic

Replace the Monte Carlo return with a learned critic and bootstrap:
```
δ_t = r_t + γ V_w(s_{t+1}) - V_w(s_t)       (TD error ≈ advantage)

Actor:   θ ← θ + α_θ δ_t ∇ log π_θ(a_t|s_t)
Critic:  w ← w + α_w δ_t ∇ V_w(s_t)
```
Lower variance than REINFORCE, but biased when the critic is wrong.

---

## Generalized Advantage Estimation (GAE)

GAE interpolates smoothly between one-step TD and Monte Carlo:
```
Â_t^GAE(γ, λ) = Σ_{l=0}^∞ (γλ)^l δ_{t+l}
```

| λ | Equivalent to | Bias | Variance |
|---|---|---|---|
| 0 | One-step TD: δ_t | High | Low |
| 1 | Monte Carlo: G_t − V(s_t) | None | High |
| 0.9–0.97 | Common practice | Balanced | Balanced |

It can be computed in one backward pass: Â_t = δ_t + γλ Â_{t+1}.

---

## Entropy Regularization

```
J'(θ) = J(θ) + β · H(π_θ(·|s)),     H = −Σ_a π(a|s) log π(a|s)
```
This keeps the policy from collapsing to deterministic too early. Higher β means more exploration. If β is too high, the policy stays close to uniform and never commits.

---

## In the Code

| Concept | Location |
|---|---|
| Softmax-linear policy | `implementation.py`: `LinearPolicy` |
| REINFORCE | `reinforce`, `compute_returns` |
| Baseline + variance measurement | `reinforce_with_baseline`, `measure_variance_reduction` |
| GAE | `compute_gae`, `demonstrate_gae_lambda` |
| Actor-critic, entropy | `actor_critic`, `actor_critic_with_entropy` |
| PyTorch A2C | `model.py`: `ActorCriticAgent`, `GAEComputer` |

---

## Key Papers

- Williams (1992) — *Simple Statistical Gradient-Following Algorithms* (REINFORCE)
- Sutton et al. (2000) — *Policy Gradient Methods for RL with Function Approximation*
- Konda & Tsitsiklis (2000) — *Actor-Critic Algorithms*
- Mnih et al. (2016) — *Asynchronous Methods for Deep RL* (A3C)
- Schulman et al. (2016) — *High-Dimensional Continuous Control Using GAE*
