"""
Policy Gradient Methods — PyTorch Implementation
=================================================
REINFORCE, Actor-Critic (A2C), and Generalized Advantage Estimation.

From basic log-probability trick to full A2C with shared backbone, GAE,
entropy regularization, and value function clipping.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Self-contained CartPole environment (no gymnasium dependency)
# ---------------------------------------------------------------------------

class CartPoleEnv:
    """Classic cart-pole balancing task implemented from scratch."""

    def __init__(self, max_steps: int = 500):
        self.gravity = 9.8
        self.cart_mass = 1.0
        self.pole_mass = 0.1
        self.total_mass = self.cart_mass + self.pole_mass
        self.pole_half_len = 0.5
        self.force_mag = 10.0
        self.dt = 0.02
        self.max_steps = max_steps

        self.state_dim = 4
        self.action_dim = 2  # left, right

        self.state = None
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(-0.05, 0.05, size=4).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag

        cos_th = np.cos(theta)
        sin_th = np.sin(theta)
        temp = (force + self.pole_mass * self.pole_half_len * theta_dot**2 * sin_th) / self.total_mass
        theta_acc = (self.gravity * sin_th - cos_th * temp) / (
            self.pole_half_len * (4.0 / 3.0 - self.pole_mass * cos_th**2 / self.total_mass)
        )
        x_acc = temp - self.pole_mass * self.pole_half_len * theta_acc * cos_th / self.total_mass

        x += self.dt * x_dot
        x_dot += self.dt * x_acc
        theta += self.dt * theta_dot
        theta_dot += self.dt * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        done = (
            abs(x) > 2.4
            or abs(theta) > 0.2095
            or self.steps >= self.max_steps
        )
        reward = 1.0 if not done else 0.0
        return self.state.copy(), reward, done


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class ActorNetwork(nn.Module):
    """MLP policy network: state -> action probabilities."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.net(x), dim=-1)


class CriticNetwork(nn.Module):
    """MLP value function: state -> scalar V(s)."""

    def __init__(self, state_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ActorCriticNetwork(nn.Module):
    """Shared backbone with separate actor/critic heads."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden, action_dim)
        self.critic_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        probs = F.softmax(self.actor_head(features), dim=-1)
        value = self.critic_head(features).squeeze(-1)
        return probs, value


# ---------------------------------------------------------------------------
# Generalized Advantage Estimation
# ---------------------------------------------------------------------------

class GAEComputer:
    """Compute GAE-lambda advantages from trajectory data.

    A_t = sum_{l=0}^{T-t} (gamma * lam)^l * delta_{t+l}
    where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    """

    def __init__(self, gamma: float = 0.99, lam: float = 0.95):
        self.gamma = gamma
        self.lam = lam

    def __call__(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (advantages, returns)."""
        T = len(rewards)
        advantages = torch.zeros(T)
        gae = 0.0

        for t in reversed(range(T)):
            next_val = next_value if t == T - 1 else values[t + 1]
            next_non_terminal = 1.0 - dones[t].float()
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            gae = delta + self.gamma * self.lam * next_non_terminal * gae
            advantages[t] = gae

        returns = advantages + values
        return advantages, returns


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------

@dataclass
class RolloutBuffer:
    """On-policy trajectory storage."""

    states: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def store(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def to_tensors(self, device: torch.device = torch.device("cpu")):
        return (
            torch.tensor(np.array(self.states), dtype=torch.float32, device=device),
            torch.tensor(self.actions, dtype=torch.long, device=device),
            torch.tensor(self.rewards, dtype=torch.float32, device=device),
            torch.tensor(self.dones, dtype=torch.float32, device=device),
            torch.tensor(self.log_probs, dtype=torch.float32, device=device),
            torch.tensor(self.values, dtype=torch.float32, device=device),
        )

    def clear(self):
        for lst in [self.states, self.actions, self.rewards,
                     self.dones, self.log_probs, self.values]:
            lst.clear()

    def __len__(self):
        return len(self.states)


# ---------------------------------------------------------------------------
# REINFORCE Agent
# ---------------------------------------------------------------------------

class REINFORCEAgent:
    """Vanilla REINFORCE with optional learned baseline.

    Loss = -sum_t [ log pi(a_t|s_t) * G_t ]
    With baseline: G_t replaced by (G_t - V(s_t)).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        use_baseline: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        self.gamma = gamma
        self.device = device
        self.use_baseline = use_baseline

        self.actor = ActorNetwork(state_dim, action_dim).to(device)
        params = list(self.actor.parameters())
        if use_baseline:
            self.critic = CriticNetwork(state_dim).to(device)
            params += list(self.critic.parameters())
        else:
            self.critic = None
        self.optimizer = torch.optim.Adam(params, lr=lr)

    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.actor(s)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        value = self.critic(s).item() if self.critic else 0.0
        return action.item(), dist.log_prob(action).item(), value

    def update(self, buffer: RolloutBuffer) -> dict:
        states, actions, rewards, dones, old_log_probs, _ = buffer.to_tensors(self.device)

        # Compute discounted returns
        returns = torch.zeros_like(rewards)
        G = 0.0
        for t in reversed(range(len(rewards))):
            G = rewards[t] + self.gamma * G * (1.0 - dones[t])
            returns[t] = G

        probs = self.actor(states)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)

        if self.critic:
            values = self.critic(states)
            advantage = returns - values.detach()
            policy_loss = -(log_probs * advantage).mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + 0.5 * value_loss
        else:
            # Normalize returns for variance reduction
            returns_norm = (returns - returns.mean()) / (returns.std() + 1e-8)
            policy_loss = -(log_probs * returns_norm).mean()
            value_loss = torch.tensor(0.0)
            loss = policy_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"policy_loss": policy_loss.item(), "value_loss": value_loss.item()}


# ---------------------------------------------------------------------------
# Actor-Critic (A2C) Agent
# ---------------------------------------------------------------------------

class ActorCriticAgent:
    """Advantage Actor-Critic with GAE, entropy bonus, and gradient clipping."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: torch.device = torch.device("cpu"),
    ):
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.device = device

        self.network = ActorCriticNetwork(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
        self.gae = GAEComputer(gamma, gae_lambda)

    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs, value = self.network(s)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

    def update(self, buffer: RolloutBuffer) -> dict:
        states, actions, rewards, dones, old_log_probs, values = buffer.to_tensors(self.device)

        advantages, returns = self.gae(rewards, values, dones)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        probs, new_values = self.network(states)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        policy_loss = -(log_probs * advantages.detach()).mean()
        value_loss = F.mse_loss(new_values, returns.detach())
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "total_loss": loss.item(),
        }
