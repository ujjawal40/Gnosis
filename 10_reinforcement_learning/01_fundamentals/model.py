"""
Reinforcement Learning Fundamentals — PyTorch Implementation
============================================================
Deep Q-Network (DQN) with experience replay and target networks.
Includes a self-contained CartPole environment (no gymnasium dependency).
"""

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Self-contained CartPole environment (no gymnasium dependency)
# ---------------------------------------------------------------------------

class CartPoleEnv:
    """Classic cart-pole balancing task implemented from scratch.

    State: [cart_position, cart_velocity, pole_angle, pole_angular_velocity]
    Actions: 0 = push left, 1 = push right
    Reward: +1 for every step the pole stays upright

    Physics follow the standard Barto, Sutton & Anderson (1983) formulation.
    """

    def __init__(self, max_steps: int = 500):
        self.gravity = 9.8
        self.cart_mass = 1.0
        self.pole_mass = 0.1
        self.total_mass = self.cart_mass + self.pole_mass
        self.pole_half_length = 0.5
        self.force_mag = 10.0
        self.dt = 0.02

        self.x_threshold = 2.4
        self.theta_threshold = 12 * math.pi / 180  # 12 degrees

        self.state_dim = 4
        self.action_dim = 2
        self.max_steps = max_steps

        self.state: Optional[np.ndarray] = None
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(-0.05, 0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        assert self.state is not None, "Call reset() first"
        x, x_dot, theta, theta_dot = self.state

        force = self.force_mag if action == 1 else -self.force_mag
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)

        # Equations of motion (semi-implicit Euler)
        ml = self.pole_mass * self.pole_half_length
        temp = (force + ml * theta_dot ** 2 * sin_theta) / self.total_mass
        theta_acc = (self.gravity * sin_theta - cos_theta * temp) / (
            self.pole_half_length * (4.0 / 3.0 - self.pole_mass * cos_theta ** 2 / self.total_mass)
        )
        x_acc = temp - ml * theta_acc * cos_theta / self.total_mass

        x += self.dt * x_dot
        x_dot += self.dt * x_acc
        theta += self.dt * theta_dot
        theta_dot += self.dt * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        done = (
            abs(x) > self.x_threshold
            or abs(theta) > self.theta_threshold
            or self.steps >= self.max_steps
        )
        reward = 0.0 if done and self.steps < self.max_steps else 1.0

        return self.state.copy(), reward, done


# ---------------------------------------------------------------------------
# Q-Network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """MLP Q-function approximator: state -> Q(s, a) for all actions."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size FIFO buffer with uniform random sampling."""

    def __init__(self, capacity: int = 100_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states = torch.tensor(np.array([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_states = torch.tensor(np.array([t.next_state for t in batch]), dtype=torch.float32)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------------
# Epsilon Scheduler
# ---------------------------------------------------------------------------

class EpsilonScheduler:
    """Decay exploration rate over training steps."""

    def __init__(self, start: float = 1.0, end: float = 0.01,
                 decay_steps: int = 10_000, mode: str = "linear"):
        self.start = start
        self.end = end
        self.decay_steps = decay_steps
        self.mode = mode
        self.step_count = 0

    def get(self) -> float:
        t = min(self.step_count / self.decay_steps, 1.0)
        if self.mode == "linear":
            return self.start + (self.end - self.start) * t
        else:  # exponential
            return self.end + (self.start - self.end) * math.exp(-5.0 * t)

    def step(self):
        self.step_count += 1


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """Deep Q-Network agent with target network and experience replay.

    Key ideas (Mnih et al., 2015):
    - Two networks: online (learns) and target (provides stable TD targets)
    - Experience replay decorrelates training samples
    - Epsilon-greedy exploration with annealing
    """

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128,
                 lr: float = 1e-3, gamma: float = 0.99, tau: float = 0.005,
                 buffer_size: int = 100_000, batch_size: int = 64,
                 eps_start: float = 1.0, eps_end: float = 0.01,
                 eps_decay_steps: int = 10_000, device: str = "cpu"):
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        self.q_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.eps = EpsilonScheduler(eps_start, eps_end, eps_decay_steps)

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.eps.get():
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q_net(s).argmax(dim=1).item())

    def update_target(self):
        """Polyak (soft) update: target <- tau * online + (1 - tau) * target."""
        for tp, op in zip(self.target_net.parameters(), self.q_net.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(op.data, alpha=self.tau)

    def train_step(self) -> Optional[float]:
        """Sample a batch from replay buffer and perform one gradient step.

        Returns the mean TD loss, or None if the buffer is too small.
        """
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q-values for chosen actions
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        loss = F.mse_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.update_target()
        self.eps.step()

        return loss.item()


# ---------------------------------------------------------------------------
# Training loop utility
# ---------------------------------------------------------------------------

def train_dqn(agent: DQNAgent, env: CartPoleEnv,
              num_episodes: int = 300, print_every: int = 20):
    """Train a DQN agent and return episode rewards."""
    rewards_history = []

    for ep in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0

        while True:
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.buffer.push(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward
            if done:
                break

        rewards_history.append(total_reward)

        if ep % print_every == 0:
            recent = np.mean(rewards_history[-print_every:])
            print(f"  Episode {ep:4d} | Reward {total_reward:6.1f} | "
                  f"Avg(last {print_every}) {recent:6.1f} | "
                  f"Eps {agent.eps.get():.3f} | Buffer {len(agent.buffer)}")

    return rewards_history


if __name__ == "__main__":
    print("=" * 60)
    print("DQN on Self-Contained CartPole")
    print("=" * 60)

    env = CartPoleEnv(max_steps=500)
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden=128,
        lr=1e-3,
        gamma=0.99,
        tau=0.005,
        batch_size=64,
        eps_decay_steps=5000,
    )

    print("\nTraining DQN for 200 episodes...")
    rewards = train_dqn(agent, env, num_episodes=200, print_every=20)

    print(f"\nFinal average reward (last 20 episodes): {np.mean(rewards[-20:]):.1f}")
    print(f"Best episode reward: {max(rewards):.1f}")
    print(f"Q-network parameters: {sum(p.numel() for p in agent.q_net.parameters()):,}")
