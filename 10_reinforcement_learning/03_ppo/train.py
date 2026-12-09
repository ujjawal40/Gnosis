"""
PPO Training Experiments
========================
Train PPO on CartPole (self-contained) with ablations over clip epsilon,
GAE lambda, and update epochs. Compare PPO vs vanilla REINFORCE.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from dataclasses import dataclass


def get_device():
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("Using CPU")
    return torch.device("cpu")


# ── Self-contained CartPole ──────────────────────────────────────────────

class CartPole:
    """Minimal CartPole with no external dependencies."""

    def __init__(self):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.length = 0.5
        self.force_mag = 10.0
        self.dt = 0.02
        self.x_threshold = 2.4
        self.theta_threshold = 12 * np.pi / 180
        self.state = None
        self.steps = 0

    def reset(self):
        self.state = np.random.uniform(-0.05, 0.05, size=4)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_th, sin_th = np.cos(theta), np.sin(theta)
        total_mass = self.masscart + self.masspole
        temp = (force + self.masspole * self.length * theta_dot ** 2 * sin_th) / total_mass
        theta_acc = (self.gravity * sin_th - cos_th * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos_th ** 2 / total_mass)
        )
        x_acc = temp - self.masspole * self.length * theta_acc * cos_th / total_mass
        x += self.dt * x_dot
        x_dot += self.dt * x_acc
        theta += self.dt * theta_dot
        theta_dot += self.dt * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1
        done = (abs(x) > self.x_threshold or abs(theta) > self.theta_threshold
                or self.steps >= 500)
        reward = 1.0 if not done else 0.0
        return self.state.copy(), reward, done


# ── Networks ─────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    def __init__(self, obs_dim=4, act_dim=2, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.shared(x)
        return F.softmax(self.actor(h), dim=-1), self.critic(h).squeeze(-1)

    def act(self, obs):
        with torch.no_grad():
            probs, val = self.forward(obs.unsqueeze(0))
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), val.item()


# ── Rollout collection ───────────────────────────────────────────────────

@dataclass
class Rollout:
    states: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: list
    dones: list
    values: torch.Tensor


def collect_rollouts(env, model, device, n_steps=2048):
    states, actions, log_probs, rewards, dones, values = [], [], [], [], [], []
    obs = env.reset()
    for _ in range(n_steps):
        s_t = torch.tensor(obs, dtype=torch.float32, device=device)
        a, lp, v = model.act(s_t)
        next_obs, r, done = env.step(a)
        states.append(s_t)
        actions.append(a)
        log_probs.append(lp)
        rewards.append(r)
        dones.append(done)
        values.append(v)
        obs = next_obs if not done else env.reset()
    return Rollout(
        torch.stack(states), torch.tensor(actions, device=device),
        torch.tensor(log_probs, device=device), rewards, dones,
        torch.tensor(values, device=device),
    )


# ── GAE ──────────────────────────────────────────────────────────────────

def compute_gae(rollout, gamma=0.99, lam=0.95, last_value=0.0):
    adv = np.zeros(len(rollout.rewards), dtype=np.float32)
    gae = 0.0
    vals = rollout.values.cpu().numpy()
    for t in reversed(range(len(rollout.rewards))):
        next_val = last_value if t == len(rollout.rewards) - 1 else vals[t + 1]
        next_non_terminal = 0.0 if rollout.dones[t] else 1.0
        delta = rollout.rewards[t] + gamma * next_val * next_non_terminal - vals[t]
        gae = delta + gamma * lam * next_non_terminal * gae
        adv[t] = gae
    returns = adv + vals
    return torch.tensor(adv, device=rollout.states.device), torch.tensor(returns, device=rollout.states.device)


# ── PPO update ───────────────────────────────────────────────────────────

def ppo_update(model, optimizer, rollout, advantages, returns,
               clip_eps=0.2, n_epochs=4, batch_size=256, ent_coef=0.01):
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    n = len(rollout.states)
    total_kl, total_clip_frac, total_entropy = 0.0, 0.0, 0.0
    n_updates = 0

    for _ in range(n_epochs):
        idx = torch.randperm(n, device=rollout.states.device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = idx[start:end]
            probs, vals = model(rollout.states[b])
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(rollout.actions[b])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - rollout.log_probs[b])
            surr1 = ratio * advantages[b]
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages[b]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(vals, returns[b])
            loss = policy_loss + 0.5 * value_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                approx_kl = (rollout.log_probs[b] - new_lp).mean().item()
                clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
            total_kl += approx_kl
            total_clip_frac += clip_frac
            total_entropy += entropy.item()
            n_updates += 1

    return (total_kl / n_updates, total_clip_frac / n_updates,
            total_entropy / n_updates)


# ── REINFORCE baseline ───────────────────────────────────────────────────

def train_reinforce(device, n_episodes=500, gamma=0.99):
    env = CartPole()
    policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(),
                           nn.Linear(64, 64), nn.Tanh(),
                           nn.Linear(64, 2)).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    rewards_hist = []
    for ep in range(n_episodes):
        obs = env.reset()
        log_probs, ep_rewards = [], []
        done = False
        while not done:
            s = torch.tensor(obs, dtype=torch.float32, device=device)
            probs = F.softmax(policy(s), dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            obs, r, done = env.step(action.item())
            ep_rewards.append(r)

        G, returns = 0.0, []
        for r in reversed(ep_rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, device=device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = sum(-lp * G for lp, G in zip(log_probs, returns)) / len(returns)
        opt.zero_grad()
        loss.backward()
        opt.step()
        rewards_hist.append(sum(ep_rewards))
    return rewards_hist


# ── PPO training loop ────────────────────────────────────────────────────

def train_ppo(device, clip_eps=0.2, gae_lam=0.95, n_epochs=4,
              total_steps=50_000, rollout_len=2048):
    env = CartPole()
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    rewards_hist = []
    ep_reward, ep_count = 0.0, 0
    obs = env.reset()
    steps_done = 0

    while steps_done < total_steps:
        rollout = collect_rollouts(env, model, device, n_steps=rollout_len)
        with torch.no_grad():
            _, last_v = model(rollout.states[-1].unsqueeze(0))
        advantages, returns = compute_gae(rollout, lam=gae_lam, last_value=last_v.item())
        kl, cf, ent = ppo_update(model, optimizer, rollout, advantages, returns,
                                 clip_eps=clip_eps, n_epochs=n_epochs)

        ep_rewards_this = []
        running = 0.0
        for r, d in zip(rollout.rewards, rollout.dones):
            running += r
            if d:
                ep_rewards_this.append(running)
                running = 0.0
        mean_r = np.mean(ep_rewards_this) if ep_rewards_this else 0.0
        rewards_hist.append(mean_r)
        steps_done += rollout_len

    return rewards_hist, kl, cf


# ── Main experiments ─────────────────────────────────────────────────────

def main():
    device = get_device()
    results = []

    print("\n" + "=" * 70)
    print("EXPERIMENT 1: PPO Clip Epsilon Ablation")
    print("=" * 70)
    for eps in [0.1, 0.2, 0.3]:
        t0 = time.time()
        rews, kl, cf = train_ppo(device, clip_eps=eps)
        elapsed = time.time() - t0
        mean_r = np.mean(rews[-5:]) if rews else 0
        results.append({"config": f"PPO eps={eps}", "reward": mean_r,
                        "kl": kl, "clip_frac": cf, "time": elapsed})
        print(f"  eps={eps:.1f}  mean_reward={mean_r:.1f}  kl={kl:.4f}  "
              f"clip_frac={cf:.3f}  time={elapsed:.1f}s")

    print("\n" + "=" * 70)
    print("EXPERIMENT 2: GAE Lambda Ablation")
    print("=" * 70)
    for lam in [0.9, 0.95, 0.99]:
        t0 = time.time()
        rews, kl, cf = train_ppo(device, gae_lam=lam)
        elapsed = time.time() - t0
        mean_r = np.mean(rews[-5:]) if rews else 0
        results.append({"config": f"PPO lam={lam}", "reward": mean_r,
                        "kl": kl, "clip_frac": cf, "time": elapsed})
        print(f"  lam={lam:.2f}  mean_reward={mean_r:.1f}  kl={kl:.4f}  "
              f"clip_frac={cf:.3f}  time={elapsed:.1f}s")

    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Update Epochs Ablation")
    print("=" * 70)
    for ep in [1, 3, 5, 10]:
        t0 = time.time()
        rews, kl, cf = train_ppo(device, n_epochs=ep)
        elapsed = time.time() - t0
        mean_r = np.mean(rews[-5:]) if rews else 0
        results.append({"config": f"PPO epochs={ep}", "reward": mean_r,
                        "kl": kl, "clip_frac": cf, "time": elapsed})
        print(f"  epochs={ep:2d}  mean_reward={mean_r:.1f}  kl={kl:.4f}  "
              f"clip_frac={cf:.3f}  time={elapsed:.1f}s")

    print("\n" + "=" * 70)
    print("EXPERIMENT 4: PPO vs REINFORCE")
    print("=" * 70)
    t0 = time.time()
    reinforce_rews = train_reinforce(device, n_episodes=300)
    rf_time = time.time() - t0
    rf_mean = np.mean(reinforce_rews[-50:])
    print(f"  REINFORCE  mean_reward(last 50)={rf_mean:.1f}  time={rf_time:.1f}s")

    t0 = time.time()
    ppo_rews, kl, cf = train_ppo(device)
    ppo_time = time.time() - t0
    ppo_mean = np.mean(ppo_rews[-5:]) if ppo_rews else 0
    print(f"  PPO        mean_reward(last 5)={ppo_mean:.1f}  time={ppo_time:.1f}s")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Config':<22} {'Reward':>8} {'KL':>8} {'ClipFrac':>9} {'Time(s)':>8}")
    print("-" * 60)
    for r in results:
        print(f"{r['config']:<22} {r['reward']:>8.1f} {r['kl']:>8.4f} "
              f"{r['clip_frac']:>9.3f} {r['time']:>8.1f}")
    print(f"{'REINFORCE':<22} {rf_mean:>8.1f} {'n/a':>8} {'n/a':>9} {rf_time:>8.1f}")
    print(f"{'PPO (default)':<22} {ppo_mean:>8.1f} {kl:>8.4f} {cf:>9.3f} {ppo_time:>8.1f}")

    print("\nKey takeaways:")
    print("  - PPO is more sample-efficient and stable than REINFORCE")
    print("  - Clip epsilon 0.2 is a robust default; higher eps = more policy change per update")
    print("  - GAE lambda 0.95 balances bias/variance; 0.99 ~ MC, 0.9 ~ TD(0)")
    print("  - More update epochs squeeze more from each rollout but risk stale data (high KL)")


if __name__ == "__main__":
    main()
