"""
PPO (Proximal Policy Optimization) — PyTorch Implementation
============================================================
Full PPO-Clip with shared actor-critic network, GAE, and minibatch updates.
Self-contained CartPole environment included (no gymnasium dependency).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Self-contained CartPole environment
# ---------------------------------------------------------------------------

class CartPoleEnv:
    """Minimal CartPole-v1 (no gymnasium). 4-dim state, 2 actions (left/right)."""

    def __init__(self):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.x_threshold = 2.4
        self.theta_threshold = 12 * math.pi / 180
        self.state_dim = 4
        self.action_dim = 2
        self.state: Optional[np.ndarray] = None

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(-0.05, 0.05, size=(4,)).astype(np.float32)
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_th, sin_th = math.cos(theta), math.sin(theta)
        temp = (force + self.polemass_length * theta_dot ** 2 * sin_th) / self.total_mass
        theta_acc = (self.gravity * sin_th - cos_th * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos_th ** 2 / self.total_mass)
        )
        x_acc = temp - self.polemass_length * theta_acc * cos_th / self.total_mass
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * x_acc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        done = bool(
            x < -self.x_threshold or x > self.x_threshold
            or theta < -self.theta_threshold or theta > self.theta_threshold
        )
        reward = 0.0 if done else 1.0
        return self.state.copy(), reward, done


# ---------------------------------------------------------------------------
# PPO Configuration
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    epochs_per_update: int = 4
    minibatch_size: int = 64
    entropy_coeff: float = 0.01
    value_coeff: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 2048
    hidden_dim: int = 64


# ---------------------------------------------------------------------------
# Actor-Critic Network
# ---------------------------------------------------------------------------

class PPOActorCritic(nn.Module):
    """Shared-backbone MLP with separate actor (policy) and critic (value) heads."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self, state: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self(state)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


# ---------------------------------------------------------------------------
# Rollout Buffer with GAE
# ---------------------------------------------------------------------------

class PPOBuffer:
    """Stores rollout data and computes GAE advantages."""

    def __init__(self, capacity: int, state_dim: int, device: torch.device):
        self.device = device
        self.states = torch.zeros(capacity, state_dim, device=device)
        self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(capacity, device=device)
        self.rewards = torch.zeros(capacity, device=device)
        self.dones = torch.zeros(capacity, device=device)
        self.values = torch.zeros(capacity, device=device)
        self.advantages = torch.zeros(capacity, device=device)
        self.returns = torch.zeros(capacity, device=device)
        self.ptr = 0
        self.capacity = capacity

    def store(self, state, action, log_prob, reward, done, value):
        i = self.ptr
        self.states[i] = torch.as_tensor(state, device=self.device)
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.values[i] = value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float):
        gae = 0.0
        for t in reversed(range(self.ptr)):
            next_val = last_value if t == self.ptr - 1 else self.values[t + 1].item()
            next_non_terminal = 1.0 - self.dones[t].item()
            delta = self.rewards[t].item() + gamma * next_val * next_non_terminal - self.values[t].item()
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
        self.returns[:self.ptr] = self.advantages[:self.ptr] + self.values[:self.ptr]

    def get_minibatches(self, minibatch_size: int):
        n = self.ptr
        indices = torch.randperm(n, device=self.device)
        for start in range(0, n, minibatch_size):
            end = min(start + minibatch_size, n)
            idx = indices[start:end]
            yield (
                self.states[idx],
                self.actions[idx],
                self.log_probs[idx],
                self.returns[idx],
                self.advantages[idx],
            )

    def reset(self):
        self.ptr = 0


# ---------------------------------------------------------------------------
# Diagnostics tracker
# ---------------------------------------------------------------------------

@dataclass
class PPODiagnostics:
    approx_kl: float = 0.0
    clip_fraction: float = 0.0
    entropy: float = 0.0
    explained_variance: float = 0.0
    policy_loss: float = 0.0
    value_loss: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "approx_kl": self.approx_kl,
            "clip_fraction": self.clip_fraction,
            "entropy": self.entropy,
            "explained_variance": self.explained_variance,
            "policy_loss": self.policy_loss,
            "value_loss": self.value_loss,
        }


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------

class PPOAgent:
    """Full PPO-Clip agent: rollout collection, GAE, clipped updates."""

    def __init__(self, env: CartPoleEnv, config: PPOConfig, device: torch.device):
        self.env = env
        self.config = config
        self.device = device
        self.ac = PPOActorCritic(
            env.state_dim, env.action_dim, config.hidden_dim
        ).to(device)
        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=config.lr, eps=1e-5)
        self.buffer = PPOBuffer(config.rollout_steps, env.state_dim, device)

    def collect_rollout(self) -> float:
        state = self.env.reset()
        ep_reward, ep_count, total_reward = 0.0, 0, 0.0
        self.buffer.reset()

        for _ in range(self.config.rollout_steps):
            with torch.no_grad():
                s_t = torch.as_tensor(state, device=self.device).unsqueeze(0)
                action, log_prob, _, value = self.ac.get_action_and_value(s_t)

            next_state, reward, done = self.env.step(action.item())
            self.buffer.store(state, action.item(), log_prob.item(), reward, done, value.item())
            ep_reward += reward
            state = next_state

            if done:
                total_reward += ep_reward
                ep_count += 1
                ep_reward = 0.0
                state = self.env.reset()

        with torch.no_grad():
            s_t = torch.as_tensor(state, device=self.device).unsqueeze(0)
            _, last_value = self.ac(s_t)
        self.buffer.compute_gae(last_value.item(), self.config.gamma, self.config.gae_lambda)

        return total_reward / max(ep_count, 1)

    def update(self) -> PPODiagnostics:
        cfg = self.config
        diag = PPODiagnostics()
        total_batches = 0

        adv = self.buffer.advantages[:self.buffer.ptr]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.buffer.advantages[:self.buffer.ptr] = adv

        for _ in range(cfg.epochs_per_update):
            for states, actions, old_log_probs, returns, advantages in self.buffer.get_minibatches(cfg.minibatch_size):
                _, new_log_probs, entropy, new_values = self.ac.get_action_and_value(states, actions)

                log_ratio = new_log_probs - old_log_probs
                ratio = log_ratio.exp()

                # Clipped surrogate objective
                pg_loss1 = -advantages * ratio
                pg_loss2 = -advantages * torch.clamp(ratio, 1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                value_loss = F.mse_loss(new_values, returns)
                entropy_loss = entropy.mean()

                loss = policy_loss + cfg.value_coeff * value_loss - cfg.entropy_coeff * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_epsilon).float().mean().item()

                diag.approx_kl += approx_kl
                diag.clip_fraction += clip_frac
                diag.entropy += entropy_loss.item()
                diag.policy_loss += policy_loss.item()
                diag.value_loss += value_loss.item()
                total_batches += 1

        if total_batches > 0:
            diag.approx_kl /= total_batches
            diag.clip_fraction /= total_batches
            diag.entropy /= total_batches
            diag.policy_loss /= total_batches
            diag.value_loss /= total_batches

        vals = self.buffer.values[:self.buffer.ptr].detach()
        rets = self.buffer.returns[:self.buffer.ptr].detach()
        var_ret = rets.var()
        diag.explained_variance = (1 - (rets - vals).var() / (var_ret + 1e-8)).item()

        return diag

    def train(self, num_updates: int = 50, verbose: bool = True) -> List[float]:
        rewards = []
        for i in range(num_updates):
            mean_reward = self.collect_rollout()
            diag = self.update()
            rewards.append(mean_reward)
            if verbose and (i + 1) % 5 == 0:
                print(
                    f"  Update {i+1:3d} | Reward: {mean_reward:7.1f} | "
                    f"KL: {diag.approx_kl:.4f} | Clip: {diag.clip_fraction:.2f} | "
                    f"Ent: {diag.entropy:.3f} | EV: {diag.explained_variance:.2f}"
                )
        return rewards
