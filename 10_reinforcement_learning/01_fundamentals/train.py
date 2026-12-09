"""
Reinforcement Learning Fundamentals — Training Experiments

Compares tabular methods (Q-learning, SARSA) on GridWorld and CliffWalk,
then trains a DQN on a simple CartPole environment — all self-contained,
no gymnasium dependency.

Experiments:
1. Q-learning on GridWorld — convergence to optimal policy
2. SARSA vs Q-learning on CliffWorld — safe vs optimal path
3. DQN on CartPole — neural function approximation vs tabular limits
"""

import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU")
    return dev


# ============================================================================
# ENVIRONMENT 1: GridWorld (4x4)
# ============================================================================

class GridWorld:
    """4x4 grid. Start=(0,0), Goal=(3,3). Walls at (1,1),(2,2). -1 per step, +10 goal."""

    def __init__(self, size=4):
        self.size = size
        self.walls = {(1, 1), (2, 2)}
        self.goal = (size - 1, size - 1)
        self.n_states = size * size
        self.n_actions = 4  # up, right, down, left
        self.state = (0, 0)

    def reset(self):
        self.state = (0, 0)
        return self._flat(self.state)

    def _flat(self, s):
        return s[0] * self.size + s[1]

    def step(self, action):
        dr = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        nr = self.state[0] + dr[action][0]
        nc = self.state[1] + dr[action][1]
        if 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in self.walls:
            self.state = (nr, nc)
        done = self.state == self.goal
        reward = 10.0 if done else -1.0
        return self._flat(self.state), reward, done


# ============================================================================
# ENVIRONMENT 2: CliffWorld (4x12)
# ============================================================================

class CliffWorld:
    """Classic cliff-walking. Start bottom-left, goal bottom-right. Cliff along bottom row."""

    def __init__(self):
        self.rows, self.cols = 4, 12
        self.n_states = self.rows * self.cols
        self.n_actions = 4
        self.start = (3, 0)
        self.goal = (3, 11)
        self.cliff = {(3, c) for c in range(1, 11)}
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self._flat(self.state)

    def _flat(self, s):
        return s[0] * self.cols + s[1]

    def step(self, action):
        dr = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        nr = max(0, min(self.rows - 1, self.state[0] + dr[action][0]))
        nc = max(0, min(self.cols - 1, self.state[1] + dr[action][1]))
        self.state = (nr, nc)
        if self.state in self.cliff:
            self.state = self.start
            return self._flat(self.state), -100.0, False
        done = self.state == self.goal
        return self._flat(self.state), (-1.0 if not done else 0.0), done


# ============================================================================
# ENVIRONMENT 3: CartPole (self-contained)
# ============================================================================

class CartPole:
    """Minimal CartPole: balance a pole on a cart. 4D continuous state, 2 actions."""

    def __init__(self):
        self.gravity = 9.8
        self.cart_mass = 1.0
        self.pole_mass = 0.1
        self.total_mass = self.cart_mass + self.pole_mass
        self.pole_half_len = 0.5
        self.force_mag = 10.0
        self.dt = 0.02
        self.theta_limit = 12 * np.pi / 180
        self.x_limit = 2.4
        self.state = None

    def reset(self):
        self.state = np.random.uniform(-0.05, 0.05, size=4)
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        temp = (force + self.pole_mass * self.pole_half_len * theta_dot ** 2 * sin_t) / self.total_mass
        theta_acc = (self.gravity * sin_t - cos_t * temp) / (
            self.pole_half_len * (4.0 / 3.0 - self.pole_mass * cos_t ** 2 / self.total_mass)
        )
        x_acc = temp - self.pole_mass * self.pole_half_len * theta_acc * cos_t / self.total_mass
        self.state = np.array([
            x + self.dt * x_dot,
            x_dot + self.dt * x_acc,
            theta + self.dt * theta_dot,
            theta_dot + self.dt * theta_acc,
        ])
        done = abs(self.state[0]) > self.x_limit or abs(self.state[2]) > self.theta_limit
        reward = 1.0 if not done else 0.0
        return self.state.copy(), reward, done


# ============================================================================
# TABULAR METHODS
# ============================================================================

def train_q_learning(env, episodes=500, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = np.zeros((env.n_states, env.n_actions))
    rewards_per_ep = []
    for ep in range(episodes):
        s = env.reset()
        total_r = 0
        for _ in range(200):
            a = np.random.randint(env.n_actions) if np.random.random() < epsilon else np.argmax(Q[s])
            s2, r, done = env.step(a)
            Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s, a])
            s = s2
            total_r += r
            if done:
                break
        rewards_per_ep.append(total_r)
    return Q, rewards_per_ep


def train_sarsa(env, episodes=500, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = np.zeros((env.n_states, env.n_actions))
    rewards_per_ep = []
    for ep in range(episodes):
        s = env.reset()
        a = np.random.randint(env.n_actions) if np.random.random() < epsilon else np.argmax(Q[s])
        total_r = 0
        for _ in range(200):
            s2, r, done = env.step(a)
            a2 = np.random.randint(env.n_actions) if np.random.random() < epsilon else np.argmax(Q[s2])
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])
            s, a = s2, a2
            total_r += r
            if done:
                break
        rewards_per_ep.append(total_r)
    return Q, rewards_per_ep


# ============================================================================
# DQN
# ============================================================================

class DQNetwork(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_dqn(device, episodes=300, batch_size=64, gamma=0.99, lr=1e-3):
    env = CartPole()
    policy_net = DQNetwork().to(device)
    target_net = DQNetwork().to(device)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay = deque(maxlen=10000)
    epsilon = 1.0
    eps_decay = 0.995
    eps_min = 0.01
    rewards_per_ep = []

    for ep in range(episodes):
        state = env.reset()
        total_r = 0
        for _ in range(500):
            s_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            if random.random() < epsilon:
                action = random.randint(0, 1)
            else:
                with torch.no_grad():
                    action = policy_net(s_t).argmax(1).item()
            next_state, reward, done = env.step(action)
            replay.append((state, action, reward, next_state, done))
            state = next_state
            total_r += reward
            if done:
                break

            if len(replay) >= batch_size:
                batch = random.sample(replay, batch_size)
                states = torch.FloatTensor(np.array([t[0] for t in batch])).to(device)
                actions = torch.LongTensor([t[1] for t in batch]).to(device)
                rewards = torch.FloatTensor([t[2] for t in batch]).to(device)
                next_states = torch.FloatTensor(np.array([t[3] for t in batch])).to(device)
                dones = torch.FloatTensor([t[4] for t in batch]).to(device)

                q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    next_q = target_net(next_states).max(1)[0]
                targets = rewards + gamma * next_q * (1 - dones)

                loss = nn.MSELoss()(q_values, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(eps_min, epsilon * eps_decay)
        if ep % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())
        rewards_per_ep.append(total_r)

    return policy_net, rewards_per_ep


# ============================================================================
# VISUALIZATION HELPERS
# ============================================================================

def print_policy(Q, rows, cols, walls=None, goal=None):
    arrows = ["↑", "→", "↓", "←"]  # up right down left
    for r in range(rows):
        row_str = ""
        for c in range(cols):
            s = r * cols + c
            if walls and (r, c) in walls:
                row_str += "  #"
            elif goal and (r, c) == goal:
                row_str += "  G"
            else:
                row_str += f"  {arrows[np.argmax(Q[s])]}"
        print(row_str)
    print()


def smoothed(data, window=20):
    smoothed_vals = []
    for i in range(len(data)):
        lo = max(0, i - window + 1)
        smoothed_vals.append(np.mean(data[lo:i + 1]))
    return smoothed_vals


# ============================================================================
# MAIN EXPERIMENTS
# ============================================================================

def main():
    device = get_device()
    results = []

    # --- Experiment 1: Q-learning on GridWorld ---
    print("=" * 60)
    print("EXPERIMENT 1: Q-learning on 4x4 GridWorld")
    print("=" * 60)
    gw = GridWorld()
    t0 = time.time()
    Q_ql, rew_ql = train_q_learning(gw, episodes=500)
    t_ql = time.time() - t0
    solved_ep = next((i for i, r in enumerate(smoothed(rew_ql)) if r > 5), 500)
    print(f"  Converged around episode {solved_ep}")
    print("  Learned policy:")
    print_policy(Q_ql, 4, 4, walls={(1, 1), (2, 2)}, goal=(3, 3))
    results.append(("Q-learning (Grid)", solved_ep, f"{np.mean(rew_ql[-50:]):.1f}", f"{t_ql:.2f}s"))

    # --- Experiment 2: Q-learning vs SARSA on CliffWorld ---
    print("=" * 60)
    print("EXPERIMENT 2: Q-learning vs SARSA on CliffWorld")
    print("=" * 60)
    print("  Q-learning finds the optimal (risky) path along the cliff edge.")
    print("  SARSA finds the safe path one row above the cliff.\n")

    cw = CliffWorld()
    t0 = time.time()
    Q_cliff_ql, rew_cliff_ql = train_q_learning(cw, episodes=500, epsilon=0.1)
    t_cliff_ql = time.time() - t0

    cw2 = CliffWorld()
    t0 = time.time()
    Q_cliff_sa, rew_cliff_sa = train_sarsa(cw2, episodes=500, epsilon=0.1)
    t_cliff_sa = time.time() - t0

    print("  Q-learning policy (bottom 2 rows):")
    for r in range(2, 4):
        row_str = "    "
        arrows = ["↑", "→", "↓", "←"]
        for c in range(12):
            s = r * 12 + c
            if r == 3 and 1 <= c <= 10:
                row_str += " X"
            elif (r, c) == (3, 11):
                row_str += " G"
            else:
                row_str += f" {arrows[np.argmax(Q_cliff_ql[s])]}"
        print(row_str)

    print(f"\n  Q-learning avg reward (last 50): {np.mean(rew_cliff_ql[-50:]):.1f}")
    print(f"  SARSA avg reward (last 50):      {np.mean(rew_cliff_sa[-50:]):.1f}")
    print(f"  SARSA is safer (less cliff falls) despite slightly longer path.\n")
    results.append(("Q-learn (Cliff)", "-", f"{np.mean(rew_cliff_ql[-50:]):.1f}", f"{t_cliff_ql:.2f}s"))
    results.append(("SARSA (Cliff)", "-", f"{np.mean(rew_cliff_sa[-50:]):.1f}", f"{t_cliff_sa:.2f}s"))

    # --- Experiment 3: DQN on CartPole ---
    print("=" * 60)
    print("EXPERIMENT 3: DQN on CartPole (continuous state space)")
    print("=" * 60)
    print("  Tabular methods cannot handle 4D continuous states.")
    print("  DQN uses a neural network to approximate Q(s,a).\n")

    t0 = time.time()
    dqn_net, rew_dqn = train_dqn(device, episodes=300)
    t_dqn = time.time() - t0

    sm = smoothed(rew_dqn, window=30)
    solved_ep_dqn = next((i for i, r in enumerate(sm) if r >= 195), 300)
    print(f"  Solved (avg >= 195) around episode: {solved_ep_dqn}")
    print(f"  Final avg reward (last 30): {np.mean(rew_dqn[-30:]):.1f}")

    print("\n  Reward curve (every 30 episodes, smoothed):")
    for i in range(0, len(sm), 30):
        bar = "=" * int(sm[i] / 10)
        print(f"    Ep {i:3d}: {sm[i]:6.1f} |{bar}")

    results.append(("DQN (CartPole)", solved_ep_dqn, f"{np.mean(rew_dqn[-30:]):.1f}", f"{t_dqn:.2f}s"))

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Method':<22} {'Solved@':>8} {'Final Reward':>13} {'Time':>8}")
    print("-" * 55)
    for method, solved, reward, t in results:
        print(f"{method:<22} {str(solved):>8} {reward:>13} {t:>8}")

    print("\nKey Takeaways:")
    print("  - Tabular Q-learning converges fast on small discrete MDPs")
    print("  - SARSA is more conservative (on-policy) vs Q-learning (off-policy)")
    print("  - DQN extends Q-learning to continuous states via neural networks")
    print("  - Replay buffer + target network stabilize DQN training")


if __name__ == "__main__":
    main()
