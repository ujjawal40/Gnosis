"""
RLHF and Direct Preference Optimization (DPO) in PyTorch.

Implements the full alignment pipeline:
1. SimpleLanguageModel — tiny autoregressive transformer for demonstration
2. RewardModel — scalar reward from sequences (Bradley-Terry)
3. RLHFTrainer — PPO fine-tuning with KL penalty against a frozen reference
4. DPOTrainer — Direct Preference Optimization, bypassing the reward model
"""

import copy
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Tiny Transformer Language Model
# ---------------------------------------------------------------------------

class SimpleLanguageModel(nn.Module):
    """Minimal autoregressive transformer (2 layers, causal masking)."""

    def __init__(self, vocab_size: int = 100, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, max_len: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _causal_mask(self, seq_len: int, device: torch.device):
        return nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits (B, T, vocab_size)."""
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(positions)
        mask = self._causal_mask(T, input_ids.device)
        x = self.transformer(x, mask=mask, is_causal=True)
        return self.head(x)

    def log_probs_of(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Per-token log probs for the *given* tokens (B, T-1)."""
        logits = self.forward(input_ids)[:, :-1]          # predict next token
        targets = input_ids[:, 1:]
        log_p = F.log_softmax(logits, dim=-1)
        return log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new: int = 20,
                 temperature: float = 1.0) -> torch.Tensor:
        """Autoregressive sampling. prompt shape (B, T0)."""
        ids = prompt
        for _ in range(max_new):
            logits = self.forward(ids[:, -self.max_len:])[:, -1]
            probs = F.softmax(logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, 1)
            ids = torch.cat([ids, next_tok], dim=1)
        return ids


# ---------------------------------------------------------------------------
# Reward Model (Bradley-Terry)
# ---------------------------------------------------------------------------

class RewardModel(nn.Module):
    """Transformer encoder → scalar reward per sequence."""

    def __init__(self, vocab_size: int = 100, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, max_len: int = 64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.reward_head = nn.Linear(d_model, 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return scalar reward per sequence (B,)."""
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(positions)
        x = self.encoder(x)
        pooled = x.mean(dim=1)                             # mean-pool
        return self.reward_head(pooled).squeeze(-1)

    @staticmethod
    def preference_loss(r_chosen: torch.Tensor,
                        r_rejected: torch.Tensor) -> torch.Tensor:
        """Bradley-Terry loss: -log sigma(r_w - r_l)."""
        return -F.logsigmoid(r_chosen - r_rejected).mean()


# ---------------------------------------------------------------------------
# Reference Model Wrapper
# ---------------------------------------------------------------------------

class ReferenceModelWrapper:
    """Frozen copy of a language model for KL computation."""

    def __init__(self, model: SimpleLanguageModel):
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def log_probs_of(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.log_probs_of(input_ids)


# ---------------------------------------------------------------------------
# Preference Dataset (synthetic)
# ---------------------------------------------------------------------------

class PreferenceDataset:
    """Generate synthetic preference pairs from a ground-truth reward fn."""

    def __init__(self, model: SimpleLanguageModel,
                 reward_fn=None, n_pairs: int = 256,
                 prompt_len: int = 4, response_len: int = 12,
                 vocab_size: int = 100, device: str = "cpu"):
        self.pairs = []
        if reward_fn is None:
            reward_fn = lambda ids: -ids.float().var(dim=-1)

        prompts = torch.randint(0, vocab_size, (n_pairs, prompt_len),
                                device=device)
        with torch.no_grad():
            seq_a = model.generate(prompts, max_new=response_len)
            seq_b = model.generate(prompts, max_new=response_len)
        r_a = reward_fn(seq_a)
        r_b = reward_fn(seq_b)
        for i in range(n_pairs):
            if r_a[i] >= r_b[i]:
                self.pairs.append((seq_a[i], seq_b[i], prompts[i]))
            else:
                self.pairs.append((seq_b[i], seq_a[i], prompts[i]))

    def sample(self, batch_size: int):
        idx = torch.randint(0, len(self.pairs), (batch_size,))
        chosen = torch.stack([self.pairs[i][0] for i in idx])
        rejected = torch.stack([self.pairs[i][1] for i in idx])
        prompts = torch.stack([self.pairs[i][2] for i in idx])
        return chosen, rejected, prompts


# ---------------------------------------------------------------------------
# RLHF Trainer (PPO-style)
# ---------------------------------------------------------------------------

@dataclass
class RLHFConfig:
    lr: float = 1e-4
    kl_coeff: float = 0.1
    clip_epsilon: float = 0.2
    value_coeff: float = 0.5
    entropy_coeff: float = 0.01
    gamma: float = 1.0
    ppo_epochs: int = 4
    batch_size: int = 16
    response_len: int = 12


class RLHFTrainer:
    """PPO fine-tuning of a language model with a learned reward model."""

    def __init__(self, policy: SimpleLanguageModel,
                 reward_model: RewardModel,
                 config: RLHFConfig | None = None):
        self.cfg = config or RLHFConfig()
        self.policy = policy
        self.reward_model = reward_model
        self.ref = ReferenceModelWrapper(policy)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.cfg.lr)

    def collect_rollouts(self, prompts: torch.Tensor):
        """Generate responses and compute rewards."""
        with torch.no_grad():
            sequences = self.policy.generate(prompts,
                                             max_new=self.cfg.response_len)
            rewards = self.reward_model(sequences)
            old_log_probs = self.policy.log_probs_of(sequences)
            ref_log_probs = self.ref.log_probs_of(sequences)
        kl = (old_log_probs - ref_log_probs).sum(dim=-1)
        adjusted_rewards = rewards - self.cfg.kl_coeff * kl
        return sequences, old_log_probs, adjusted_rewards

    def ppo_step(self, sequences, old_log_probs, advantages):
        """One PPO update epoch over the rollout."""
        new_log_probs = self.policy.log_probs_of(sequences)
        ratio = (new_log_probs - old_log_probs.detach()).exp()
        ratio_mean = ratio.mean(dim=-1)

        eps = self.cfg.clip_epsilon
        clipped = torch.clamp(ratio_mean, 1 - eps, 1 + eps)
        policy_loss = -torch.min(ratio_mean * advantages,
                                 clipped * advantages).mean()

        logits = self.policy(sequences)[:, :-1]
        entropy = -(F.softmax(logits, -1) * F.log_softmax(logits, -1)).sum(-1)
        entropy_bonus = entropy.mean()

        loss = policy_loss - self.cfg.entropy_coeff * entropy_bonus
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()
        return {"loss": loss.item(), "entropy": entropy_bonus.item(),
                "approx_kl": (1 - ratio_mean).mean().item()}

    def train_step(self, prompts: torch.Tensor) -> dict:
        sequences, old_lp, rewards = self.collect_rollouts(prompts)
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        metrics = {}
        for _ in range(self.cfg.ppo_epochs):
            metrics = self.ppo_step(sequences, old_lp, advantages)
        metrics["mean_reward"] = rewards.mean().item()
        return metrics


# ---------------------------------------------------------------------------
# DPO Trainer
# ---------------------------------------------------------------------------

@dataclass
class DPOConfig:
    lr: float = 1e-4
    beta: float = 0.1


class DPOTrainer:
    """Direct Preference Optimization — no reward model needed.

    Loss = -E[ log sigma( beta * (log pi(y_w|x) - log pi_ref(y_w|x))
                        - beta * (log pi(y_l|x) - log pi_ref(y_l|x)) ) ]
    """

    def __init__(self, policy: SimpleLanguageModel,
                 config: DPOConfig | None = None):
        self.cfg = config or DPOConfig()
        self.policy = policy
        self.ref = ReferenceModelWrapper(policy)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.cfg.lr)

    def compute_loss(self, chosen: torch.Tensor,
                     rejected: torch.Tensor) -> torch.Tensor:
        pi_w = self.policy.log_probs_of(chosen).sum(-1)
        pi_l = self.policy.log_probs_of(rejected).sum(-1)
        with torch.no_grad():
            ref_w = self.ref.log_probs_of(chosen).sum(-1)
            ref_l = self.ref.log_probs_of(rejected).sum(-1)
        logits = self.cfg.beta * ((pi_w - ref_w) - (pi_l - ref_l))
        return -F.logsigmoid(logits).mean()

    def train_step(self, chosen: torch.Tensor,
                   rejected: torch.Tensor) -> dict:
        loss = self.compute_loss(chosen, rejected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        with torch.no_grad():
            pi_w = self.policy.log_probs_of(chosen).sum(-1)
            pi_l = self.policy.log_probs_of(rejected).sum(-1)
            margin = (pi_w - pi_l).mean().item()
        return {"loss": loss.item(), "margin": margin}
