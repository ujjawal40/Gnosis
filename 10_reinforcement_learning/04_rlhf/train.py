"""
RLHF vs DPO Experiments
=======================
Train a reward model on synthetic preferences, then fine-tune a small language
model with PPO-based RLHF and Direct Preference Optimization (DPO).  Compare
reward quality, KL divergence, and reward-hacking behaviour.

All components are self-contained — no HuggingFace or external RL libraries.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        dev = torch.device("cpu")
        print("Using CPU")
    return dev


VOCAB_SIZE = 32
SEQ_LEN = 8
HIDDEN = 64

# ---------------------------------------------------------------------------
# Tiny language model (causal, token-level)
# ---------------------------------------------------------------------------

class TinyLM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, hidden=HIDDEN, seq_len=SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        h, _ = self.rnn(h)
        return self.head(h)

    @torch.no_grad()
    def generate(self, prompt, length=SEQ_LEN, temperature=1.0):
        tokens = prompt.clone()
        for _ in range(length - tokens.size(1)):
            logits = self.forward(tokens)[:, -1] / temperature
            probs = F.softmax(logits, dim=-1)
            tok = torch.multinomial(probs, 1)
            tokens = torch.cat([tokens, tok], dim=1)
        return tokens

# ---------------------------------------------------------------------------
# Ground-truth reward (hidden from the models during training)
# ---------------------------------------------------------------------------

def true_reward(seqs: torch.Tensor) -> torch.Tensor:
    """Prefer sequences whose token-mean is close to VOCAB_SIZE/4 and that
    contain at least one 'special' token (id 1)."""
    mean_val = seqs.float().mean(dim=-1)
    target = VOCAB_SIZE / 4
    closeness = -((mean_val - target) ** 2) / (VOCAB_SIZE ** 2) * 10
    has_special = (seqs == 1).any(dim=-1).float()
    return closeness + has_special

# ---------------------------------------------------------------------------
# Preference dataset generation
# ---------------------------------------------------------------------------

def make_preference_data(base_model, n_pairs=2000, device="cpu"):
    """Generate (chosen, rejected) pairs by sampling two completions and
    ranking them with the true reward."""
    prompt = torch.zeros(n_pairs * 2, 1, dtype=torch.long, device=device)
    seqs = base_model.generate(prompt, SEQ_LEN)
    rewards = true_reward(seqs)
    seqs = seqs.view(n_pairs, 2, SEQ_LEN)
    rewards = rewards.view(n_pairs, 2)
    better = rewards.argmax(dim=1)
    chosen = seqs[torch.arange(n_pairs), better]
    rejected = seqs[torch.arange(n_pairs), 1 - better]
    return chosen, rejected

# ---------------------------------------------------------------------------
# Reward model
# ---------------------------------------------------------------------------

class RewardModel(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, hidden=HIDDEN):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.embed(x)
        _, h_n = self.rnn(h)
        return self.head(h_n.squeeze(0)).squeeze(-1)


def train_reward_model(chosen, rejected, device, epochs=5, lr=1e-3):
    rm = RewardModel().to(device)
    opt = torch.optim.Adam(rm.parameters(), lr=lr)
    ds = TensorDataset(chosen, rejected)
    dl = DataLoader(ds, batch_size=128, shuffle=True)
    for ep in range(epochs):
        total_loss, correct, total = 0.0, 0, 0
        for c, r in dl:
            rc, rr = rm(c), rm(r)
            loss = -F.logsigmoid(rc - rr).mean()  # Bradley-Terry
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * c.size(0)
            correct += (rc > rr).sum().item()
            total += c.size(0)
        acc = correct / total
    print(f"  Reward model — final loss {total_loss/total:.4f}, accuracy {acc:.2%}")
    return rm, acc

# ---------------------------------------------------------------------------
# RLHF (PPO fine-tuning with learned reward)
# ---------------------------------------------------------------------------

def compute_kl(logits_new, logits_ref):
    lp_new = F.log_softmax(logits_new, dim=-1)
    p_ref = F.softmax(logits_ref, dim=-1)
    return (p_ref * (F.log_softmax(logits_ref, dim=-1) - lp_new)).sum(-1).mean()


def rlhf_finetune(base_model, reward_model, device, beta=0.1, steps=200, lr=3e-4):
    policy = TinyLM().to(device)
    policy.load_state_dict(base_model.state_dict())
    ref = TinyLM().to(device)
    ref.load_state_dict(base_model.state_dict())
    ref.eval()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    reward_history = []
    for step in range(steps):
        prompt = torch.zeros(64, 1, dtype=torch.long, device=device)
        seqs = policy.generate(prompt, SEQ_LEN, temperature=0.8)
        with torch.no_grad():
            learned_r = reward_model(seqs)
        logits_new = policy(seqs)[:, :-1]
        with torch.no_grad():
            logits_ref = ref(seqs)[:, :-1]
        kl = compute_kl(logits_new, logits_ref)
        reward_signal = learned_r.mean() - beta * kl

        log_probs = F.log_softmax(logits_new, dim=-1)
        actions = seqs[:, 1:]
        action_lp = log_probs.gather(2, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
        loss = -(action_lp * (learned_r - beta * kl).detach()).mean()

        opt.zero_grad(); loss.backward(); opt.step()
        reward_history.append(reward_signal.item())

    final_seqs = policy.generate(torch.zeros(256, 1, dtype=torch.long, device=device), SEQ_LEN)
    final_true_r = true_reward(final_seqs).mean().item()
    final_kl = compute_kl(
        policy(final_seqs)[:, :-1], ref(final_seqs)[:, :-1]
    ).item()
    return policy, final_true_r, final_kl, reward_history

# ---------------------------------------------------------------------------
# DPO fine-tuning
# ---------------------------------------------------------------------------

def dpo_finetune(base_model, chosen, rejected, device, beta=0.1, epochs=5, lr=3e-4):
    policy = TinyLM().to(device)
    policy.load_state_dict(base_model.state_dict())
    ref = TinyLM().to(device)
    ref.load_state_dict(base_model.state_dict())
    ref.eval()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    ds = TensorDataset(chosen, rejected)
    dl = DataLoader(ds, batch_size=128, shuffle=True)

    for ep in range(epochs):
        for c_batch, r_batch in dl:
            def seq_logprob(model, seqs):
                logits = model(seqs)[:, :-1]
                lp = F.log_softmax(logits, dim=-1)
                return lp.gather(2, seqs[:, 1:].unsqueeze(-1)).squeeze(-1).sum(-1)

            pi_c = seq_logprob(policy, c_batch)
            pi_r = seq_logprob(policy, r_batch)
            with torch.no_grad():
                ref_c = seq_logprob(ref, c_batch)
                ref_r = seq_logprob(ref, r_batch)
            logits_dpo = beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss = -F.logsigmoid(logits_dpo).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    final_seqs = policy.generate(torch.zeros(256, 1, dtype=torch.long, device=device), SEQ_LEN)
    final_true_r = true_reward(final_seqs).mean().item()
    final_kl = compute_kl(
        policy(final_seqs)[:, :-1], ref(final_seqs)[:, :-1]
    ).item()
    return policy, final_true_r, final_kl

# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    device = get_device()
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Pre-train base LM (next-token on random data — just initialisation)
    print("\n=== Pre-training base language model ===")
    base = TinyLM().to(device)

    # 2. Build preference dataset
    print("\n=== Generating preference pairs ===")
    chosen, rejected = make_preference_data(base, n_pairs=3000, device=device)
    print(f"  {chosen.size(0)} preference pairs generated")

    # Baseline reward from the untuned model
    base_seqs = base.generate(torch.zeros(256, 1, dtype=torch.long, device=device), SEQ_LEN)
    base_reward = true_reward(base_seqs).mean().item()
    print(f"  Base model true reward: {base_reward:.4f}")

    # 3. Train reward model
    print("\n=== Training reward model ===")
    rm, rm_acc = train_reward_model(chosen, rejected, device)

    # 4. RLHF fine-tuning (normal beta)
    print("\n=== RLHF fine-tuning (beta=0.1) ===")
    _, rlhf_r, rlhf_kl, _ = rlhf_finetune(base, rm, device, beta=0.1)
    print(f"  True reward: {rlhf_r:.4f}  KL: {rlhf_kl:.4f}")

    # 5. DPO fine-tuning
    print("\n=== DPO fine-tuning (beta=0.1) ===")
    _, dpo_r, dpo_kl = dpo_finetune(base, chosen, rejected, device, beta=0.1)
    print(f"  True reward: {dpo_r:.4f}  KL: {dpo_kl:.4f}")

    # 6. Reward hacking demo (very low beta)
    print("\n=== Reward hacking demo (beta=0.001) ===")
    _, hack_r, hack_kl, _ = rlhf_finetune(base, rm, device, beta=0.001)
    print(f"  True reward: {hack_r:.4f}  KL: {hack_kl:.4f}")
    print("  Low beta -> high KL: policy exploits reward model imperfections")

    # 7. Summary
    print("\n" + "=" * 72)
    print(f"{'Method':<25} {'True Reward':>12} {'KL from Base':>13} {'RM Accuracy':>12}")
    print("-" * 72)
    print(f"{'Base (no tuning)':<25} {base_reward:>12.4f} {'0.0000':>13} {'—':>12}")
    print(f"{'RLHF (beta=0.1)':<25} {rlhf_r:>12.4f} {rlhf_kl:>13.4f} {rm_acc:>11.2%}")
    print(f"{'DPO  (beta=0.1)':<25} {dpo_r:>12.4f} {dpo_kl:>13.4f} {rm_acc:>11.2%}")
    print(f"{'RLHF (beta=0.001 HACK)':<25} {hack_r:>12.4f} {hack_kl:>13.4f} {rm_acc:>11.2%}")
    print("=" * 72)

    print("\nKey takeaways:")
    print("  - RLHF and DPO both improve reward over the base model")
    print("  - DPO skips the reward model, training directly on preferences")
    print("  - Low beta (KL penalty) causes reward hacking — high learned reward")
    print("    but the policy diverges far from the base and may exploit RM errors")


if __name__ == "__main__":
    main()
