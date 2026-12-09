"""
Policy Gradient Experiments — REINFORCE vs Actor-Critic on CartPole
===================================================================
Compares vanilla REINFORCE, REINFORCE with baseline, and Actor-Critic
with Generalized Advantage Estimation (GAE). Includes ablations over
GAE lambda and entropy coefficient.

All environments are self-contained (no gymnasium dependency).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math


# ---------------------------------------------------------------------------
# Self-contained CartPole environment
# ---------------------------------------------------------------------------

class CartPole:
    """Classic cart-pole balancing (Barto, Sutton & Anderson, 1983)."""

    def __init__(self, max_steps=500):
        self.gravity = 9.8
        self.cart_mass = 1.0
        self.pole_mass = 0.1
        self.total_mass = self.cart_mass + self.pole_mass
        self.pole_half_len = 0.5
        self.force_mag = 10.0
        self.dt = 0.02
        self.theta_threshold = 12 * math.pi / 180
        self.x_threshold = 2.4
        self.max_steps = max_steps
        self.state_dim = 4
        self.action_dim = 2
        self.reset()

    def reset(self):
        self.state = np.random.uniform(-0.05, 0.05, size=4).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        tmp = (force + self.pole_mass * self.pole_half_len * theta_dot ** 2 * sin_t) / self.total_mass
        theta_acc = (self.gravity * sin_t - cos_t * tmp) / (
            self.pole_half_len * (4.0 / 3.0 - self.pole_mass * cos_t ** 2 / self.total_mass)
        )
        x_acc = tmp - self.pole_mass * self.pole_half_len * theta_acc * cos_t / self.total_mass
        x += self.dt * x_dot
        x_dot += self.dt * x_acc
        theta += self.dt * theta_dot
        theta_dot += self.dt * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1
        done = (abs(x) > self.x_threshold or abs(theta) > self.theta_threshold
                or self.steps >= self.max_steps)
        reward = 1.0 if not done else 0.0
        return self.state.copy(), reward, done


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.head(x), dim=-1)


class ValueNetwork(nn.Module):
    def __init__(self, state_dim=4, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collect_episode(env, policy, device):
    """Roll out one episode, returning lists of (state, action, reward, log_prob)."""
    states, actions, rewards, log_probs = [], [], [], []
    s = env.reset()
    done = False
    while not done:
        st = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
        probs = policy(st)
        dist = torch.distributions.Categorical(probs)
        a = dist.sample()
        log_p = dist.log_prob(a)
        entropy = dist.entropy()
        s_next, r, done = env.step(a.item())
        states.append(s)
        actions.append(a.item())
        rewards.append(r)
        log_probs.append(log_p)
        s = s_next
    return states, actions, rewards, log_probs


def discounted_returns(rewards, gamma=0.99):
    """Compute G_t = sum_{k=0}^{T-t} gamma^k * r_{t+k}."""
    G = []
    running = 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        G.insert(0, running)
    return G


# ---------------------------------------------------------------------------
# REINFORCE (with optional baseline)
# ---------------------------------------------------------------------------

def train_reinforce(episodes=500, gamma=0.99, lr=1e-3, use_baseline=False,
                    device=None, verbose=False):
    if device is None:
        device = get_device()
    env = CartPole()
    policy = PolicyNetwork().to(device)
    value_net = ValueNetwork().to(device) if use_baseline else None
    opt_p = torch.optim.Adam(policy.parameters(), lr=lr)
    opt_v = torch.optim.Adam(value_net.parameters(), lr=lr) if use_baseline else None

    reward_history = []
    for ep in range(episodes):
        states, actions, rewards, log_probs = collect_episode(env, policy, device)
        G = discounted_returns(rewards, gamma)
        G_t = torch.tensor(G, dtype=torch.float32, device=device)

        if use_baseline:
            s_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
            baselines = value_net(s_t).detach()
            advantages = G_t - baselines
            opt_v.zero_grad()
            v_loss = F.mse_loss(value_net(s_t), G_t)
            v_loss.backward()
            opt_v.step()
        else:
            advantages = G_t

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        policy_loss = 0
        for lp, adv in zip(log_probs, advantages):
            policy_loss -= lp * adv
        opt_p.zero_grad()
        policy_loss.backward()
        opt_p.step()

        ep_reward = sum(rewards)
        reward_history.append(ep_reward)
        if verbose and (ep + 1) % 100 == 0:
            mean_r = np.mean(reward_history[-100:])
            tag = "REINFORCE+baseline" if use_baseline else "REINFORCE"
            print(f"  [{tag}] Episode {ep+1:4d} | Mean reward (100): {mean_r:.1f}")

    return reward_history


# ---------------------------------------------------------------------------
# Actor-Critic with GAE
# ---------------------------------------------------------------------------

def compute_gae(rewards, values, gamma=0.99, gae_lambda=0.95):
    """Generalized Advantage Estimation (Schulman et al., 2016)."""
    advantages = []
    gae = 0.0
    next_val = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * gae_lambda * gae
        advantages.insert(0, gae)
        next_val = values[t]
    return advantages


def train_actor_critic(episodes=500, gamma=0.99, lr=1e-3, gae_lambda=0.95,
                       entropy_coef=0.01, device=None, verbose=False):
    if device is None:
        device = get_device()
    env = CartPole()
    policy = PolicyNetwork().to(device)
    value_net = ValueNetwork().to(device)
    opt = torch.optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=lr)

    reward_history = []
    for ep in range(episodes):
        states, actions, rewards, log_probs = collect_episode(env, policy, device)
        s_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        values = value_net(s_t).detach().cpu().numpy().tolist()
        advantages = compute_gae(rewards, values, gamma, gae_lambda)
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
        returns_t = adv_t + value_net(s_t).detach()
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        probs = policy(s_t)
        dist = torch.distributions.Categorical(probs)
        log_p = dist.log_prob(torch.tensor(actions, device=device))
        entropy = dist.entropy().mean()

        policy_loss = -(log_p * adv_t).mean()
        value_loss = F.mse_loss(value_net(s_t), returns_t)
        loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value_net.parameters()), 0.5)
        opt.step()

        ep_reward = sum(rewards)
        reward_history.append(ep_reward)
        if verbose and (ep + 1) % 100 == 0:
            mean_r = np.mean(reward_history[-100:])
            print(f"  [Actor-Critic] Episode {ep+1:4d} | Mean reward (100): {mean_r:.1f}")

    return reward_history


# ---------------------------------------------------------------------------
# Helpers for analysis
# ---------------------------------------------------------------------------

def episodes_to_solve(history, threshold=475, window=100):
    """First episode where the running-100 mean exceeds threshold, or -1."""
    for i in range(window, len(history)):
        if np.mean(history[i - window:i]) >= threshold:
            return i
    return -1


def print_reward_curve(history, label, step=100):
    print(f"\n  {label} — reward curve (per {step} episodes):")
    for i in range(0, len(history), step):
        chunk = history[i:i + step]
        mean = np.mean(chunk)
        bar = "#" * int(mean / 10)
        print(f"    Ep {i+1:4d}-{i+len(chunk):4d} | {mean:6.1f} | {bar}")


# ---------------------------------------------------------------------------
# Main experiments
# ---------------------------------------------------------------------------

def main():
    device = get_device()
    print(f"Device: {device}")
    NUM_EPISODES = 600
    results = {}

    # --- Experiment 1: REINFORCE vs REINFORCE+baseline vs Actor-Critic ---
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Method Comparison")
    print("=" * 70)

    print("\nTraining REINFORCE (no baseline)...")
    t0 = time.time()
    h1 = train_reinforce(NUM_EPISODES, use_baseline=False, device=device, verbose=True)
    t1 = time.time() - t0
    results["REINFORCE"] = (h1, t1)

    print("\nTraining REINFORCE + baseline...")
    t0 = time.time()
    h2 = train_reinforce(NUM_EPISODES, use_baseline=True, device=device, verbose=True)
    t2 = time.time() - t0
    results["REINFORCE+baseline"] = (h2, t2)

    print("\nTraining Actor-Critic (GAE lambda=0.95, entropy=0.01)...")
    t0 = time.time()
    h3 = train_actor_critic(NUM_EPISODES, gae_lambda=0.95, entropy_coef=0.01,
                            device=device, verbose=True)
    t3 = time.time() - t0
    results["Actor-Critic"] = (h3, t3)

    # --- Experiment 2: GAE lambda ablation ---
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: GAE Lambda Ablation")
    print("=" * 70)
    gae_results = {}
    for lam in [0.0, 0.5, 0.9, 0.95, 1.0]:
        print(f"\n  GAE lambda = {lam}")
        h = train_actor_critic(NUM_EPISODES, gae_lambda=lam, device=device)
        gae_results[lam] = h

    # --- Experiment 3: Entropy coefficient ablation ---
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Entropy Coefficient Ablation")
    print("=" * 70)
    ent_results = {}
    for ec in [0.0, 0.01, 0.05]:
        print(f"\n  entropy_coef = {ec}")
        h = train_actor_critic(NUM_EPISODES, entropy_coef=ec, device=device)
        ent_results[ec] = h

    # --- Summary tables ---
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print("\n--- Method Comparison ---")
    print(f"{'Method':<25} {'Mean(last 100)':>15} {'Solved at':>10} {'Variance':>10} {'Time (s)':>10}")
    print("-" * 75)
    for name, (hist, elapsed) in results.items():
        mean = np.mean(hist[-100:])
        var = np.var(hist[-100:])
        solved = episodes_to_solve(hist)
        solved_str = str(solved) if solved > 0 else "N/A"
        print(f"{name:<25} {mean:>15.1f} {solved_str:>10} {var:>10.1f} {elapsed:>10.1f}")

    for name, (hist, _) in results.items():
        print_reward_curve(hist, name)

    print("\n--- GAE Lambda Ablation ---")
    print(f"{'Lambda':>8} {'Mean(last 100)':>15} {'Solved at':>10} {'Variance':>10}")
    print("-" * 48)
    for lam, hist in gae_results.items():
        mean = np.mean(hist[-100:])
        var = np.var(hist[-100:])
        solved = episodes_to_solve(hist)
        solved_str = str(solved) if solved > 0 else "N/A"
        print(f"{lam:>8.2f} {mean:>15.1f} {solved_str:>10} {var:>10.1f}")

    print("\n--- Entropy Coefficient Ablation ---")
    print(f"{'Entropy':>8} {'Mean(last 100)':>15} {'Solved at':>10} {'Variance':>10}")
    print("-" * 48)
    for ec, hist in ent_results.items():
        mean = np.mean(hist[-100:])
        var = np.var(hist[-100:])
        solved = episodes_to_solve(hist)
        solved_str = str(solved) if solved > 0 else "N/A"
        print(f"{ec:>8.3f} {mean:>15.1f} {solved_str:>10} {var:>10.1f}")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
  1. Baselines reduce variance: REINFORCE+baseline converges faster and
     more stably than vanilla REINFORCE.
  2. Actor-Critic further reduces variance by bootstrapping from a learned
     value function instead of waiting for full returns.
  3. GAE lambda interpolates between TD(0) residuals (lambda=0, low variance
     but biased) and Monte Carlo returns (lambda=1, unbiased but high variance).
     lambda=0.95 is a good default.
  4. Entropy regularisation encourages exploration early on. Too much (0.05)
     can slow convergence; too little (0.0) risks premature collapse.
""")


if __name__ == "__main__":
    main()
