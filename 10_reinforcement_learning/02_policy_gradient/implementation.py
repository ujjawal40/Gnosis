"""
Policy Gradient Methods — From Scratch in NumPy
================================================

Implements the core policy gradient family:
  REINFORCE → Baselines → GAE → Actor-Critic → Entropy Regularization

All methods learn a *parameterized policy* directly, unlike value-based
methods (Q-learning/DQN) that derive a policy from value estimates.

Key insight: the policy gradient theorem gives us a gradient we can estimate
from trajectories without knowing the environment dynamics:

    ∇J(θ) = E_τ [ Σ_t  ∇ log π_θ(a_t | s_t) · Ψ_t ]

where Ψ_t can be the full return G_t (REINFORCE), advantage A_t
(actor-critic), or GAE estimate Â_t.
"""

import numpy as np
from typing import Tuple, List, Dict


# ============================================================================
# ENVIRONMENT: Simple CartPole (no gymnasium dependency)
# ============================================================================

class CartPoleEnv:
    """Minimal CartPole with continuous state, discrete actions (left/right).

    State: [x, x_dot, theta, theta_dot]
    Physics: Euler integration of the standard cart-pole equations.
    """

    def __init__(self):
        self.gravity = 9.8
        self.cart_mass = 1.0
        self.pole_mass = 0.1
        self.total_mass = self.cart_mass + self.pole_mass
        self.pole_half_len = 0.5
        self.force_mag = 10.0
        self.dt = 0.02
        self.n_actions = 2
        self.state_dim = 4

        self.x_threshold = 2.4
        self.theta_threshold = 12 * np.pi / 180  # 12 degrees
        self.state = None

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(-0.05, 0.05, size=4)
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag

        cos_th = np.cos(theta)
        sin_th = np.sin(theta)
        ml = self.pole_mass * self.pole_half_len

        temp = (force + ml * theta_dot**2 * sin_th) / self.total_mass
        theta_acc = (self.gravity * sin_th - cos_th * temp) / (
            self.pole_half_len * (4.0/3.0 - self.pole_mass * cos_th**2 / self.total_mass)
        )
        x_acc = temp - ml * theta_acc * cos_th / self.total_mass

        x += self.dt * x_dot
        x_dot += self.dt * x_acc
        theta += self.dt * theta_dot
        theta_dot += self.dt * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot])

        done = (abs(x) > self.x_threshold or abs(theta) > self.theta_threshold)
        reward = 1.0 if not done else 0.0
        return self.state.copy(), reward, done


# ============================================================================
# HELPER: Softmax policy with linear features
# ============================================================================

def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


class LinearPolicy:
    """π_θ(a|s) = softmax(θ^T s) — simplest differentiable policy."""

    def __init__(self, state_dim: int, n_actions: int):
        self.W = np.random.randn(state_dim, n_actions) * 0.01
        self.state_dim = state_dim
        self.n_actions = n_actions

    def probs(self, state: np.ndarray) -> np.ndarray:
        logits = state @ self.W
        return softmax(logits)

    def sample_action(self, state: np.ndarray) -> int:
        p = self.probs(state)
        return np.random.choice(self.n_actions, p=p)

    def log_prob_grad(self, state: np.ndarray, action: int) -> np.ndarray:
        """∇_θ log π(a|s) for a linear-softmax policy.

        = s ⊗ (e_a − π)  where e_a is a one-hot vector.
        """
        p = self.probs(state)
        one_hot = np.zeros(self.n_actions)
        one_hot[action] = 1.0
        grad = np.outer(state, one_hot - p)  # shape: (state_dim, n_actions)
        return grad


class ValueFunction:
    """V(s) ≈ w^T s — linear value function baseline."""

    def __init__(self, state_dim: int):
        self.w = np.zeros(state_dim)

    def predict(self, state: np.ndarray) -> float:
        return float(self.w @ state)

    def update(self, state: np.ndarray, target: float, lr: float = 0.01):
        pred = self.predict(state)
        self.w += lr * (target - pred) * state


# ============================================================================
# PART 1: REINFORCE — Vanilla Policy Gradient
# ============================================================================

def collect_episode(env: CartPoleEnv, policy: LinearPolicy, max_steps: int = 500):
    """Roll out one episode, recording (state, action, reward) at each step."""
    states, actions, rewards = [], [], []
    s = env.reset()
    for _ in range(max_steps):
        a = policy.sample_action(s)
        states.append(s)
        actions.append(a)
        s_next, r, done = env.step(a)
        rewards.append(r)
        if done:
            break
        s = s_next
    return states, actions, rewards


def compute_returns(rewards: List[float], gamma: float = 0.99) -> np.ndarray:
    """G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ... (discounted return from t)."""
    T = len(rewards)
    G = np.zeros(T)
    G[-1] = rewards[-1]
    for t in range(T - 2, -1, -1):
        G[t] = rewards[t] + gamma * G[t + 1]
    return G


def reinforce(env: CartPoleEnv, n_episodes: int = 500, gamma: float = 0.99,
              lr: float = 0.01) -> Tuple[List[float], LinearPolicy]:
    """REINFORCE: ∇J ≈ (1/N) Σ_τ Σ_t ∇ log π(a_t|s_t) · G_t"""
    policy = LinearPolicy(env.state_dim, env.n_actions)
    episode_rewards = []

    for ep in range(n_episodes):
        states, actions, rewards = collect_episode(env, policy)
        G = compute_returns(rewards, gamma)
        episode_rewards.append(sum(rewards))

        grad_accum = np.zeros_like(policy.W)
        for t in range(len(states)):
            grad_accum += policy.log_prob_grad(states[t], actions[t]) * G[t]
        policy.W += lr * grad_accum / len(states)

    return episode_rewards, policy


# ============================================================================
# PART 2: Baselines and Variance Reduction
# ============================================================================

def reinforce_with_baseline(env: CartPoleEnv, n_episodes: int = 500,
                            gamma: float = 0.99, lr_policy: float = 0.01,
                            lr_value: float = 0.01
                            ) -> Tuple[List[float], List[np.ndarray]]:
    """REINFORCE with state-value baseline: Ψ_t = G_t − V(s_t).

    Subtracting a baseline b(s) from G_t does NOT change the expected gradient
    (since E[∇ log π · b(s)] = 0 for any b independent of a), but it reduces
    the variance of the gradient estimate, often dramatically.
    """
    policy = LinearPolicy(env.state_dim, env.n_actions)
    value_fn = ValueFunction(env.state_dim)
    episode_rewards = []
    gradient_variances = []

    for ep in range(n_episodes):
        states, actions, rewards = collect_episode(env, policy)
        G = compute_returns(rewards, gamma)
        episode_rewards.append(sum(rewards))

        # Collect per-step gradient magnitudes to measure variance
        step_grad_norms = []
        grad_accum = np.zeros_like(policy.W)
        for t in range(len(states)):
            baseline = value_fn.predict(states[t])
            advantage = G[t] - baseline
            grad_t = policy.log_prob_grad(states[t], actions[t]) * advantage
            grad_accum += grad_t
            step_grad_norms.append(np.linalg.norm(grad_t))
            value_fn.update(states[t], G[t], lr_value)

        policy.W += lr_policy * grad_accum / len(states)
        gradient_variances.append(np.var(step_grad_norms))

    return episode_rewards, gradient_variances


def measure_variance_reduction(env: CartPoleEnv, n_episodes: int = 300):
    """Compare gradient variance with and without baseline."""
    print("\n--- PART 2: Variance Reduction via Baselines ---")

    # Without baseline (vanilla REINFORCE)
    policy_nb = LinearPolicy(env.state_dim, env.n_actions)
    var_no_baseline = []
    for ep in range(n_episodes):
        states, actions, rewards = collect_episode(env, policy_nb)
        G = compute_returns(rewards)
        norms = [np.linalg.norm(
            policy_nb.log_prob_grad(states[t], actions[t]) * G[t]
        ) for t in range(len(states))]
        var_no_baseline.append(np.var(norms))
        grad = sum(policy_nb.log_prob_grad(states[t], actions[t]) * G[t]
                    for t in range(len(states)))
        policy_nb.W += 0.01 * grad / len(states)

    # With baseline
    _, var_with_baseline = reinforce_with_baseline(env, n_episodes)

    avg_var_no = np.mean(var_no_baseline[-100:])
    avg_var_with = np.mean(var_with_baseline[-100:])
    print(f"  Avg gradient variance (last 100 eps):")
    print(f"    Without baseline: {avg_var_no:.4f}")
    print(f"    With baseline:    {avg_var_with:.4f}")
    print(f"    Variance reduction: {(1 - avg_var_with / max(avg_var_no, 1e-10)) * 100:.1f}%")


# ============================================================================
# PART 3: Generalized Advantage Estimation (GAE)
# ============================================================================

def compute_gae(rewards: List[float], values: List[float],
                gamma: float = 0.99, lam: float = 0.95) -> np.ndarray:
    """GAE(λ): Â_t = Σ_{l=0}^{T-t} (γλ)^l δ_{t+l}

    where δ_t = r_t + γ V(s_{t+1}) − V(s_t)   (TD residual)

    λ=0  → Â_t = δ_t = r_t + γV(s_{t+1}) − V(s_t)   [TD(0), low variance, high bias]
    λ=1  → Â_t = G_t − V(s_t)                          [MC, high variance, no bias]

    GAE smoothly interpolates between these extremes.
    """
    T = len(rewards)
    advantages = np.zeros(T)
    # values has T entries; V(s_{T}) = 0 for terminal
    next_val = 0.0
    gae = 0.0
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        next_val = values[t]
    return advantages


def demonstrate_gae_lambda(env: CartPoleEnv, n_episodes: int = 400):
    """Show how different λ values affect learning."""
    print("\n--- PART 3: GAE(λ) — Effect of Lambda ---")
    results = {}

    for lam in [0.0, 0.5, 0.95, 1.0]:
        policy = LinearPolicy(env.state_dim, env.n_actions)
        value_fn = ValueFunction(env.state_dim)
        ep_rewards = []

        for ep in range(n_episodes):
            states, actions, rewards = collect_episode(env, policy)
            values = [value_fn.predict(s) for s in states]
            advantages = compute_gae(rewards, values, gamma=0.99, lam=lam)
            G = compute_returns(rewards)
            ep_rewards.append(sum(rewards))

            grad = np.zeros_like(policy.W)
            for t in range(len(states)):
                grad += policy.log_prob_grad(states[t], actions[t]) * advantages[t]
                value_fn.update(states[t], G[t], lr=0.01)
            policy.W += 0.01 * grad / len(states)

        avg_last = np.mean(ep_rewards[-50:])
        results[lam] = avg_last

    print("  λ value | Avg reward (last 50 eps)")
    print("  --------|------------------------")
    for lam, r in sorted(results.items()):
        print(f"    {lam:.2f}   |  {r:.1f}")


# ============================================================================
# PART 4: Actor-Critic
# ============================================================================

def actor_critic(env: CartPoleEnv, n_episodes: int = 500, gamma: float = 0.99,
                 lr_actor: float = 0.01, lr_critic: float = 0.02
                 ) -> List[float]:
    """One-step Actor-Critic (online, bootstrapped).

    Unlike REINFORCE, we update at EVERY step (not end of episode), using the
    TD error δ = r + γV(s') − V(s) as the advantage estimate.

    Pros: lower variance (bootstrap from V instead of full return)
    Cons: introduces bias (V is an approximation)
    """
    actor = LinearPolicy(env.state_dim, env.n_actions)
    critic = ValueFunction(env.state_dim)
    episode_rewards = []

    for ep in range(n_episodes):
        s = env.reset()
        total_reward = 0.0
        done = False
        step = 0

        while not done and step < 500:
            a = actor.sample_action(s)
            s_next, r, done = env.step(a)
            total_reward += r

            v_s = critic.predict(s)
            v_next = 0.0 if done else critic.predict(s_next)
            delta = r + gamma * v_next - v_s  # TD error = advantage estimate

            # Actor: update policy in direction that increases π(a|s) if δ > 0
            grad = actor.log_prob_grad(s, a) * delta
            actor.W += lr_actor * grad

            # Critic: minimize (V(s) − (r + γV(s')))²
            critic.w += lr_critic * delta * s

            s = s_next
            step += 1

        episode_rewards.append(total_reward)

    return episode_rewards


# ============================================================================
# PART 5: Entropy Bonus
# ============================================================================

def actor_critic_with_entropy(env: CartPoleEnv, n_episodes: int = 500,
                              gamma: float = 0.99, lr_actor: float = 0.01,
                              lr_critic: float = 0.02,
                              entropy_coeff: float = 0.01
                              ) -> Tuple[List[float], List[float]]:
    """Actor-Critic with entropy regularization.

    Objective: J(θ) = E[Σ_t (r_t + α · H(π(·|s_t)))]

    H(π) = −Σ_a π(a|s) log π(a|s)   is maximized when policy is uniform.

    Adding entropy bonus encourages exploration and prevents premature
    convergence to a deterministic policy.
    """
    actor = LinearPolicy(env.state_dim, env.n_actions)
    critic = ValueFunction(env.state_dim)
    episode_rewards = []
    entropies = []

    for ep in range(n_episodes):
        s = env.reset()
        total_reward = 0.0
        ep_entropy = []
        done = False
        step = 0

        while not done and step < 500:
            probs = actor.probs(s)
            a = np.random.choice(env.n_actions, p=probs)
            s_next, r, done = env.step(a)
            total_reward += r

            # Entropy of current policy at this state
            H = -np.sum(probs * np.log(probs + 1e-10))
            ep_entropy.append(H)

            v_s = critic.predict(s)
            v_next = 0.0 if done else critic.predict(s_next)
            delta = r + gamma * v_next - v_s

            # Policy gradient + entropy gradient
            # ∇H = −∇ Σ_a π log π = −Σ_a (1 + log π) ∇π
            # For softmax: ∇_θ H = −Σ_a π(a)(log π(a) + 1) · s ⊗ (e_a − π)
            pg_grad = actor.log_prob_grad(s, a) * delta

            # Entropy gradient (encourages uniform distribution)
            entropy_grad = np.zeros_like(actor.W)
            for a_i in range(env.n_actions):
                entropy_grad += -(np.log(probs[a_i] + 1e-10) + 1) * probs[a_i] * \
                    np.outer(s, np.eye(env.n_actions)[a_i] - probs)

            actor.W += lr_actor * (pg_grad + entropy_coeff * entropy_grad)
            critic.w += lr_critic * delta * s

            s = s_next
            step += 1

        episode_rewards.append(total_reward)
        entropies.append(np.mean(ep_entropy) if ep_entropy else 0.0)

    return episode_rewards, entropies


# ============================================================================
# DEMO
# ============================================================================

def demo():
    """Run all policy gradient methods and compare."""
    np.random.seed(42)
    env = CartPoleEnv()

    # --- PART 1: REINFORCE ---
    print("=" * 65)
    print("PART 1: REINFORCE — Vanilla Policy Gradient")
    print("=" * 65)
    rewards_reinforce, _ = reinforce(env, n_episodes=400, lr=0.01)
    avg_first = np.mean(rewards_reinforce[:50])
    avg_last = np.mean(rewards_reinforce[-50:])
    print(f"  REINFORCE: first 50 eps avg = {avg_first:.1f}, last 50 eps avg = {avg_last:.1f}")

    # --- PART 2: Variance reduction ---
    print("\n" + "=" * 65)
    print("PART 2: Baselines and Variance Reduction")
    print("=" * 65)
    measure_variance_reduction(env, n_episodes=300)

    # --- PART 3: GAE(λ) ---
    print("\n" + "=" * 65)
    print("PART 3: Generalized Advantage Estimation")
    print("=" * 65)
    demonstrate_gae_lambda(env, n_episodes=400)

    # --- PART 4: Actor-Critic ---
    print("\n" + "=" * 65)
    print("PART 4: Actor-Critic (Online, One-Step)")
    print("=" * 65)
    rewards_ac = actor_critic(env, n_episodes=400)
    avg_ac = np.mean(rewards_ac[-50:])
    print(f"  Actor-Critic: last 50 eps avg = {avg_ac:.1f}")
    print(f"  vs REINFORCE:  last 50 eps avg = {avg_last:.1f}")
    print(f"  Actor-Critic updates at every step (online), REINFORCE at episode end.")

    # --- PART 5: Entropy bonus ---
    print("\n" + "=" * 65)
    print("PART 5: Entropy Regularization")
    print("=" * 65)
    results_entropy = {}
    for coeff in [0.0, 0.01, 0.1]:
        rews, ents = actor_critic_with_entropy(env, n_episodes=400, entropy_coeff=coeff)
        avg_r = np.mean(rews[-50:])
        avg_e = np.mean(ents[-50:])
        results_entropy[coeff] = (avg_r, avg_e)
        print(f"  entropy_coeff={coeff:.2f}: avg_reward={avg_r:.1f}, avg_entropy={avg_e:.3f}")

    print("\n  Higher entropy → more exploration but potentially slower convergence.")
    print("  Optimal coefficient balances exploration vs exploitation.")

    # --- Summary ---
    print("\n" + "=" * 65)
    print("SUMMARY: Policy Gradient Method Comparison")
    print("=" * 65)
    print(f"  {'Method':<30} {'Avg Reward (last 50)'}")
    print(f"  {'-'*30} {'-'*20}")
    print(f"  {'REINFORCE':<30} {avg_last:.1f}")
    print(f"  {'Actor-Critic':<30} {avg_ac:.1f}")
    for coeff, (avg_r, _) in results_entropy.items():
        print(f"  {'AC + entropy=' + str(coeff):<30} {avg_r:.1f}")


if __name__ == "__main__":
    demo()
