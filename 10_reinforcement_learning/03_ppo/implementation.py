"""
Proximal Policy Optimization (PPO) from Scratch
================================================

PPO (Schulman et al., 2017) is the workhorse of modern RL. It achieves the
stability of trust-region methods (like TRPO) with first-order optimization
by clipping the policy ratio, preventing destructively large updates.

Key ideas:
1. Collect trajectories with current policy
2. Compute advantages via GAE
3. Do MULTIPLE epochs of minibatch SGD on the SAME data (sample-efficient)
4. Clip the probability ratio to stay close to the old policy

Implementation: pure NumPy, no frameworks, no gymnasium.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict


# =============================================================================
# PART 1: Clipped Surrogate Objective
# =============================================================================
# The core PPO insight: instead of constraining the KL divergence (TRPO),
# clip the probability ratio r_t = pi_new(a|s) / pi_old(a|s).
#
# L_CLIP = E[ min( r_t * A_t,  clip(r_t, 1-eps, 1+eps) * A_t ) ]
#
# When advantage A_t > 0 (action was good):
#   - r_t > 1+eps is clipped → no incentive to increase probability further
# When advantage A_t < 0 (action was bad):
#   - r_t < 1-eps is clipped → no incentive to decrease probability further
# This creates a "trust region" without expensive second-order optimization.

def clipped_surrogate_objective(
    log_probs_new: np.ndarray,
    log_probs_old: np.ndarray,
    advantages: np.ndarray,
    clip_eps: float = 0.2,
) -> Tuple[float, Dict[str, float]]:
    """Compute PPO clipped surrogate objective.

    Returns (loss, diagnostics) where loss should be MAXIMIZED.
    """
    ratio = np.exp(log_probs_new - log_probs_old)

    unclipped = ratio * advantages
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    loss = np.mean(np.minimum(unclipped, clipped))

    clip_fraction = np.mean(np.abs(ratio - 1.0) > clip_eps)
    approx_kl = np.mean(log_probs_old - log_probs_new)

    return loss, {"clip_fraction": clip_fraction, "approx_kl": approx_kl}


def demonstrate_clipping():
    """Show how clipping prevents destructive updates."""
    print("=" * 60)
    print("PART 1: Clipped Surrogate Objective")
    print("=" * 60)

    advantages = np.array([1.0, 1.0, -1.0, -1.0])
    ratios = np.array([1.5, 0.7, 1.5, 0.7])
    log_old = np.zeros(4)
    log_new = np.log(ratios)

    loss, diag = clipped_surrogate_objective(log_new, log_old, advantages)

    print("\nScenario analysis (eps=0.2):")
    for i, (r, a) in enumerate(zip(ratios, advantages)):
        raw = r * a
        clp = np.clip(r, 0.8, 1.2) * a
        effective = min(raw, clp) if a >= 0 else min(raw, clp)
        print(f"  r={r:.1f}, A={a:+.1f} -> raw={raw:+.2f}, "
              f"clipped={clp:+.2f}, effective={min(raw, clp):+.2f}")

    print(f"\nObjective: {loss:.4f}")
    print(f"Clip fraction: {diag['clip_fraction']:.2f}")
    print(f"Approx KL: {diag['approx_kl']:.4f}")


# =============================================================================
# PART 2: Value Function Clipping
# =============================================================================
# Optional: clip the value function update too. This prevents the value
# function from changing too rapidly, which can destabilize advantage
# estimation. Not always used (OpenAI's implementation uses it, DeepMind's
# often doesn't).

def clipped_value_loss(
    values: np.ndarray,
    values_old: np.ndarray,
    returns: np.ndarray,
    clip_eps: float = 0.2,
) -> float:
    """Clipped value function loss.

    L_VF = max( (V - V_target)^2,  (clip(V, V_old-eps, V_old+eps) - V_target)^2 )
    """
    unclipped = (values - returns) ** 2
    values_clipped = values_old + np.clip(
        values - values_old, -clip_eps, clip_eps
    )
    clipped = (values_clipped - returns) ** 2
    return 0.5 * np.mean(np.maximum(unclipped, clipped))


def demonstrate_value_clipping():
    """Show effect of value function clipping."""
    print("\n" + "=" * 60)
    print("PART 2: Value Function Clipping")
    print("=" * 60)

    returns = np.array([5.0, 3.0, -1.0, 2.0])
    values_old = np.array([4.0, 2.5, 0.0, 1.5])
    values_new = np.array([5.5, 4.0, -2.0, 3.0])

    loss_unclipped = 0.5 * np.mean((values_new - returns) ** 2)
    loss_clipped = clipped_value_loss(values_new, values_old, returns)

    print(f"\nUnclipped VF loss: {loss_unclipped:.4f}")
    print(f"Clipped VF loss:   {loss_clipped:.4f}")
    print("Clipping prevents the value function from overshooting.")


# =============================================================================
# PART 3: Generalized Advantage Estimation (GAE) for PPO
# =============================================================================
# GAE(lambda) computes advantages that interpolate between:
#   lambda=0: TD(0) advantage (low variance, high bias)
#   lambda=1: Monte Carlo advantage (high variance, low bias)
#
# delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
# A_t = sum_{l=0}^{T-t} (gamma * lambda)^l * delta_{t+l}

def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and discounted returns.

    Args:
        rewards: shape (T,) rewards at each timestep
        values: shape (T+1,) value estimates (includes bootstrap value)
        dones: shape (T,) episode termination flags
        gamma: discount factor
        lam: GAE lambda parameter

    Returns:
        advantages: shape (T,)
        returns: shape (T,) = advantages + values[:T]
    """
    T = len(rewards)
    advantages = np.zeros(T)
    last_gae = 0.0

    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values[:T]
    return advantages, returns


def demonstrate_gae():
    """Show GAE at different lambda values."""
    print("\n" + "=" * 60)
    print("PART 3: Generalized Advantage Estimation")
    print("=" * 60)

    np.random.seed(42)
    T = 10
    rewards = np.random.randn(T) * 0.5 + 0.1
    values = np.cumsum(np.random.randn(T + 1) * 0.3)
    dones = np.zeros(T)
    dones[-1] = 1.0

    print(f"\n{'Lambda':<10} {'Mean Adv':>10} {'Std Adv':>10} {'Max |Adv|':>10}")
    print("-" * 42)
    for lam in [0.0, 0.5, 0.9, 0.95, 1.0]:
        adv, ret = compute_gae(rewards, values, dones, gamma=0.99, lam=lam)
        print(f"{lam:<10.2f} {np.mean(adv):>10.4f} {np.std(adv):>10.4f} "
              f"{np.max(np.abs(adv)):>10.4f}")

    print("\nlambda=0 (TD): low variance, high bias")
    print("lambda=1 (MC): high variance, low bias")
    print("lambda=0.95: good balance (PPO default)")


# =============================================================================
# PART 4: Full PPO Algorithm
# =============================================================================

class CartPoleEnv:
    """Minimal CartPole environment (no gymnasium dependency).

    State: [x, x_dot, theta, theta_dot]
    Actions: 0 (push left), 1 (push right)
    """

    def __init__(self):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.state_dim = 4
        self.action_dim = 2
        self.state = None

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(-0.05, 0.05, size=4)
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        costheta = np.cos(theta)
        sintheta = np.sin(theta)

        temp = (force + self.polemass_length * theta_dot ** 2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta ** 2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x += self.tau * x_dot
        x_dot += self.tau * xacc
        theta += self.tau * theta_dot
        theta_dot += self.tau * thetaacc

        self.state = np.array([x, x_dot, theta, theta_dot])

        done = bool(
            x < -2.4 or x > 2.4 or theta < -0.2095 or theta > 0.2095
        )
        reward = 1.0 if not done else 0.0
        return self.state.copy(), reward, done


class PPOAgent:
    """Full PPO agent with clipped objective, GAE, and entropy bonus."""

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 2,
        hidden: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 64,
    ):
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.lr = lr

        scale = 0.01
        self.W1 = np.random.randn(state_dim, hidden) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, hidden) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(hidden)
        self.W_policy = np.random.randn(hidden, action_dim) * scale
        self.b_policy = np.zeros(action_dim)
        self.W_value = np.random.randn(hidden, 1) * scale
        self.b_value = np.zeros(1)

        self.params = [
            self.W1, self.b1, self.W2, self.b2,
            self.W_policy, self.b_policy, self.W_value, self.b_value,
        ]
        # Adam state
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def _forward(self, states: np.ndarray):
        """Forward pass returning policy logits, values, and hidden for backprop."""
        h1 = np.maximum(0, states @ self.W1 + self.b1)
        h2 = np.maximum(0, h1 @ self.W2 + self.b2)
        logits = h2 @ self.W_policy + self.b_policy
        values = (h2 @ self.W_value + self.b_value).squeeze(-1)
        return logits, values, h1, h2

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)

    def get_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Sample action, return (action, log_prob, value)."""
        logits, values, _, _ = self._forward(state[np.newaxis])
        probs = self._softmax(logits[0])
        action = np.random.choice(len(probs), p=probs)
        log_prob = np.log(probs[action] + 1e-8)
        return action, log_prob, values[0]

    def evaluate(self, states, actions):
        """Evaluate states and actions, returning log_probs, values, entropy."""
        logits, values, _, _ = self._forward(states)
        probs = self._softmax(logits)
        log_probs = np.log(probs[np.arange(len(actions)), actions] + 1e-8)
        entropy = -np.sum(probs * np.log(probs + 1e-8), axis=-1)
        return log_probs, values, entropy

    def _compute_grads(self, states, actions, old_log_probs, advantages, returns):
        """Compute gradients for one minibatch via numerical differentiation.

        For educational clarity we use a simple finite-difference approach.
        In practice you'd use autograd.
        """
        eps = 1e-5
        grads = []

        # Current loss
        log_probs, values, entropy = self.evaluate(states, actions)
        ratio = np.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = np.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        policy_loss = -np.mean(np.minimum(surr1, surr2))
        value_loss = 0.5 * np.mean((values - returns) ** 2)
        entropy_loss = -np.mean(entropy)
        total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

        for idx, param in enumerate(self.params):
            grad = np.zeros_like(param)
            it = np.nditer(param, flags=['multi_index'])
            # Sample a subset of parameters for speed
            indices = []
            while not it.finished:
                indices.append(it.multi_index)
                it.iternext()
            if len(indices) > 200:
                sampled = np.random.choice(len(indices), 200, replace=False)
                indices = [indices[i] for i in sampled]

            for mi in indices:
                old_val = param[mi]
                param[mi] = old_val + eps
                lp, v, ent = self.evaluate(states, actions)
                r = np.exp(lp - old_log_probs)
                s1 = r * advantages
                s2 = np.clip(r, 1-self.clip_eps, 1+self.clip_eps) * advantages
                pl = -np.mean(np.minimum(s1, s2))
                vl = 0.5 * np.mean((v - returns)**2)
                el = -np.mean(ent)
                loss_plus = pl + self.value_coef * vl + self.entropy_coef * el

                param[mi] = old_val - eps
                lp, v, ent = self.evaluate(states, actions)
                r = np.exp(lp - old_log_probs)
                s1 = r * advantages
                s2 = np.clip(r, 1-self.clip_eps, 1+self.clip_eps) * advantages
                pl = -np.mean(np.minimum(s1, s2))
                vl = 0.5 * np.mean((v - returns)**2)
                el = -np.mean(ent)
                loss_minus = pl + self.value_coef * vl + self.entropy_coef * el

                grad[mi] = (loss_plus - loss_minus) / (2 * eps)
                param[mi] = old_val

            grads.append(grad)
        return grads, total_loss

    def _adam_update(self, grads):
        """Adam optimizer step."""
        self.t += 1
        beta1, beta2 = 0.9, 0.999
        for i, (param, grad) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * grad
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * grad ** 2
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def update(self, trajectory: Dict) -> Dict[str, float]:
        """PPO update: multiple epochs of minibatch updates on collected data."""
        states = trajectory["states"]
        actions = trajectory["actions"]
        old_log_probs = trajectory["log_probs"]
        advantages = trajectory["advantages"]
        returns = trajectory["returns"]

        # Normalize advantages
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

        all_diags = {"policy_loss": [], "value_loss": [], "entropy": [],
                     "clip_fraction": [], "approx_kl": []}

        N = len(states)
        for epoch in range(self.update_epochs):
            indices = np.random.permutation(N)
            for start in range(0, N, self.minibatch_size):
                end = min(start + self.minibatch_size, N)
                mb_idx = indices[start:end]

                mb_states = states[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_lp = old_log_probs[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_ret = returns[mb_idx]

                grads, loss = self._compute_grads(
                    mb_states, mb_actions, mb_old_lp, mb_adv, mb_ret
                )
                self._adam_update(grads)

                lp, v, ent = self.evaluate(mb_states, mb_actions)
                ratio = np.exp(lp - mb_old_lp)
                all_diags["clip_fraction"].append(np.mean(np.abs(ratio - 1) > self.clip_eps))
                all_diags["approx_kl"].append(np.mean(mb_old_lp - lp))
                all_diags["entropy"].append(np.mean(ent))
                surr = np.minimum(ratio * mb_adv,
                                  np.clip(ratio, 1-self.clip_eps, 1+self.clip_eps) * mb_adv)
                all_diags["policy_loss"].append(-np.mean(surr))
                all_diags["value_loss"].append(0.5 * np.mean((v - mb_ret)**2))

        return {k: np.mean(v) for k, v in all_diags.items()}


def collect_trajectory(agent: PPOAgent, env: CartPoleEnv, steps: int = 128):
    """Collect a trajectory of (state, action, reward, done, log_prob, value)."""
    states, actions, rewards, dones, log_probs, values = [], [], [], [], [], []

    state = env.reset()
    for _ in range(steps):
        action, log_prob, value = agent.get_action(state)
        next_state, reward, done = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        dones.append(float(done))
        log_probs.append(log_prob)
        values.append(value)

        state = next_state if not done else env.reset()

    # Bootstrap value
    _, _, bootstrap_value = agent.get_action(state)
    values_arr = np.array(values + [bootstrap_value])

    advantages, returns = compute_gae(
        np.array(rewards), values_arr, np.array(dones),
        agent.gamma, agent.lam,
    )

    return {
        "states": np.array(states),
        "actions": np.array(actions),
        "log_probs": np.array(log_probs),
        "advantages": advantages,
        "returns": returns,
    }


# =============================================================================
# PART 5: PPO Diagnostics
# =============================================================================

def ppo_diagnostics(agent: PPOAgent, trajectory: Dict) -> Dict[str, float]:
    """Compute PPO-specific diagnostics for training health monitoring.

    Key metrics:
    - approx_kl: if too large (>0.03), policy changed too much
    - clip_fraction: should be 0.1-0.3; if 0, eps too large; if >0.5, training unstable
    - entropy: should decrease slowly; too fast = premature convergence
    - explained_variance: how well the value function predicts returns (1.0 = perfect)
    """
    log_probs, values, entropy = agent.evaluate(
        trajectory["states"], trajectory["actions"]
    )
    old_log_probs = trajectory["log_probs"]
    returns = trajectory["returns"]

    ratio = np.exp(log_probs - old_log_probs)
    approx_kl = np.mean(old_log_probs - log_probs)
    clip_frac = np.mean(np.abs(ratio - 1.0) > agent.clip_eps)
    mean_entropy = np.mean(entropy)

    # Explained variance: 1 - Var(returns - values) / Var(returns)
    var_returns = np.var(returns)
    if var_returns < 1e-8:
        explained_var = 0.0
    else:
        explained_var = 1.0 - np.var(returns - values) / var_returns

    return {
        "approx_kl": approx_kl,
        "clip_fraction": clip_frac,
        "entropy": mean_entropy,
        "explained_variance": explained_var,
    }


# =============================================================================
# DEMO
# =============================================================================

def demo():
    """Run all PPO demonstrations."""
    demonstrate_clipping()
    demonstrate_value_clipping()
    demonstrate_gae()

    print("\n" + "=" * 60)
    print("PART 4 & 5: Full PPO Training + Diagnostics")
    print("=" * 60)

    np.random.seed(42)
    env = CartPoleEnv()
    agent = PPOAgent(
        state_dim=4, action_dim=2, hidden=32,
        lr=3e-4, update_epochs=2, minibatch_size=32,
    )

    num_iterations = 30
    steps_per_iter = 128
    episode_rewards = []
    current_reward = 0
    state = env.reset()

    print(f"\nTraining PPO on CartPole for {num_iterations} iterations...")
    print(f"{'Iter':>5} {'MeanRew':>8} {'PolicyL':>8} {'ValueL':>8} "
          f"{'Entropy':>8} {'ClipFr':>8} {'KL':>8} {'ExplVar':>8}")
    print("-" * 73)

    for iteration in range(num_iterations):
        trajectory = collect_trajectory(agent, env, steps=steps_per_iter)

        diag_before = ppo_diagnostics(agent, trajectory)
        update_info = agent.update(trajectory)

        # Estimate mean episode reward from trajectory
        rewards = []
        ep_reward = 0
        for r, d in zip(trajectory["returns"], [False] * len(trajectory["returns"])):
            ep_reward += 1
        mean_rew = np.mean(trajectory["returns"])

        if iteration % 5 == 0 or iteration == num_iterations - 1:
            print(f"{iteration:>5} {mean_rew:>8.2f} "
                  f"{update_info['policy_loss']:>8.4f} "
                  f"{update_info['value_loss']:>8.4f} "
                  f"{update_info['entropy']:>8.4f} "
                  f"{update_info['clip_fraction']:>8.4f} "
                  f"{diag_before['approx_kl']:>8.5f} "
                  f"{diag_before['explained_variance']:>8.4f}")

    print("\n--- Diagnostic Interpretation Guide ---")
    print("approx_kl < 0.01: policy barely changed (maybe increase lr)")
    print("approx_kl > 0.03: policy changed too much (decrease lr or eps)")
    print("clip_fraction ~ 0.1-0.3: healthy clipping")
    print("entropy decreasing slowly: good exploration-exploitation balance")
    print("explained_variance -> 1.0: value function is accurate")


if __name__ == "__main__":
    demo()
