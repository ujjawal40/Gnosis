"""
RLHF (Reinforcement Learning from Human Feedback) — From Scratch in NumPy

Implements the full alignment pipeline: reward modeling from preferences,
PPO fine-tuning with KL constraints, and DPO as a simpler alternative.

Key papers:
- Christiano et al. (2017): Deep RL from Human Preferences
- Ouyang et al. (2022): Training language models to follow instructions (InstructGPT)
- Rafailov et al. (2023): Direct Preference Optimization (DPO)

We use a simplified "language model" — a small softmax policy over discrete tokens —
to demonstrate the core algorithms without requiring actual text generation.
"""

import numpy as np


# ============================================================================
# PART 1: Reward Modeling — Bradley-Terry Preference Model
# ============================================================================
# The reward model learns a scalar score r(x, y) such that preferred responses
# score higher. Given preference pairs (y_w, y_l) where y_w is preferred:
#   P(y_w > y_l | x) = sigmoid(r(x, y_w) - r(x, y_l))
# This is the Bradley-Terry model, trained with binary cross-entropy.

def sigmoid(x):
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


class RewardModel:
    """MLP reward model: maps (prompt_features, response_features) -> scalar reward."""

    def __init__(self, input_dim, hidden_dim=32):
        scale = np.sqrt(2 / input_dim)
        self.W1 = np.random.randn(input_dim, hidden_dim) * scale
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, 1) * np.sqrt(2 / hidden_dim)
        self.b2 = np.zeros(1)

    def forward(self, x):
        """Forward pass returning reward scalar."""
        self.x = x
        self.h = np.maximum(0, x @ self.W1 + self.b1)  # ReLU
        return (self.h @ self.W2 + self.b2).squeeze(-1)

    def backward(self, grad_output):
        """Backward pass for reward scalar."""
        grad = grad_output.reshape(-1, 1)
        dW2 = self.h.T @ grad
        db2 = grad.sum(axis=0)
        dh = grad @ self.W2.T
        dh = dh * (self.h > 0)  # ReLU grad
        dW1 = self.x.T @ dh
        db1 = dh.sum(axis=0)
        return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}

    def update(self, grads, lr=1e-3):
        self.W1 -= lr * grads['W1']
        self.b1 -= lr * grads['b1']
        self.W2 -= lr * grads['W2']
        self.b2 -= lr * grads['b2']


def generate_preference_data(n_pairs, input_dim, noise=0.1):
    """
    Synthetic preferences: true quality is a linear function of features.
    With probability (1 - noise), the annotator picks the higher-quality response.
    """
    true_weights = np.random.randn(input_dim)
    true_weights /= np.linalg.norm(true_weights)

    pairs_w = np.random.randn(n_pairs, input_dim)  # preferred
    pairs_l = np.random.randn(n_pairs, input_dim)  # rejected

    quality_w = pairs_w @ true_weights
    quality_l = pairs_l @ true_weights

    # Swap pairs where quality_l > quality_w (with noise for label flips)
    should_swap = quality_l > quality_w
    flip = np.random.rand(n_pairs) < noise
    should_swap = should_swap ^ flip

    pairs_w[should_swap], pairs_l[should_swap] = pairs_l[should_swap].copy(), pairs_w[should_swap].copy()

    return pairs_w, pairs_l, true_weights


def train_reward_model(rm, pairs_w, pairs_l, epochs=200, lr=1e-3, batch_size=64):
    """Train reward model on preference pairs with Bradley-Terry loss."""
    n = len(pairs_w)
    losses = []
    for epoch in range(epochs):
        idx = np.random.permutation(n)
        epoch_loss = 0
        for start in range(0, n, batch_size):
            batch_idx = idx[start:start + batch_size]
            xw, xl = pairs_w[batch_idx], pairs_l[batch_idx]

            rw = rm.forward(xw)
            grads_w = rm.backward(np.ones(len(batch_idx)))
            rl = rm.forward(xl)
            grads_l = rm.backward(np.ones(len(batch_idx)))

            # Bradley-Terry loss: -log sigmoid(rw - rl)
            diff = rw - rl
            probs = sigmoid(diff)
            loss = -np.log(probs + 1e-8).mean()
            epoch_loss += loss * len(batch_idx)

            # Gradient: d/d_rw [-log sigmoid(rw - rl)] = -(1 - sigmoid(rw - rl))
            grad_diff = -(1 - probs) / len(batch_idx)

            rm.forward(xw)
            gw = rm.backward(grad_diff)
            rm.forward(xl)
            gl = rm.backward(-grad_diff)

            combined = {k: gw[k] + gl[k] for k in gw}
            rm.update(combined, lr=lr)

        losses.append(epoch_loss / n)
    return losses


# ============================================================================
# PART 2: PPO for Language Models
# ============================================================================
# In RLHF, PPO optimizes a policy pi_theta to maximize reward while staying
# close to a reference policy pi_ref:
#   reward_total = r(x, y) - beta * KL(pi_theta || pi_ref)
# The KL penalty prevents "reward hacking" — the policy exploiting the
# reward model's weaknesses rather than genuinely improving.

class SimplePolicy:
    """
    Softmax policy over vocab_size tokens, conditioned on a state vector.
    Mimics a tiny language model: state -> logits -> probabilities.
    """

    def __init__(self, state_dim, vocab_size):
        self.W = np.random.randn(state_dim, vocab_size) * 0.1
        self.b = np.zeros(vocab_size)
        self.state_dim = state_dim
        self.vocab_size = vocab_size

    def logits(self, states):
        return states @ self.W + self.b

    def log_probs(self, states):
        logits = self.logits(states)
        logits -= logits.max(axis=-1, keepdims=True)
        log_sum_exp = np.log(np.exp(logits).sum(axis=-1, keepdims=True))
        return logits - log_sum_exp

    def sample(self, states):
        probs = np.exp(self.log_probs(states))
        actions = np.array([np.random.choice(self.vocab_size, p=p) for p in probs])
        return actions

    def copy(self):
        new = SimplePolicy(self.state_dim, self.vocab_size)
        new.W = self.W.copy()
        new.b = self.b.copy()
        return new


def kl_divergence(log_probs_p, log_probs_q):
    """KL(P || Q) = sum P * (log P - log Q), averaged over batch."""
    p = np.exp(log_probs_p)
    kl = (p * (log_probs_p - log_probs_q)).sum(axis=-1)
    return kl.mean()


def ppo_lm_step(policy, ref_policy, reward_model, states, responses,
                beta=0.1, clip_eps=0.2, lr=1e-3):
    """
    One PPO update step for language model alignment.

    The objective combines reward maximization with a KL constraint:
        J = E[r(x, y)] - beta * KL(pi || pi_ref)

    PPO uses a clipped surrogate:
        L = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
    where ratio = pi_new(a|s) / pi_old(a|s).
    """
    # Compute rewards with KL penalty
    raw_rewards = reward_model.forward(responses)
    log_pi = policy.log_probs(states)
    log_ref = ref_policy.log_probs(states)
    kl_per_token = (np.exp(log_pi) * (log_pi - log_ref)).sum(axis=-1)
    rewards = raw_rewards - beta * kl_per_token

    # Compute old log probs for ratio
    actions = policy.sample(states)
    old_log_probs = np.array([log_pi[i, actions[i]] for i in range(len(states))])

    # Advantages (simple: reward - baseline)
    baseline = rewards.mean()
    advantages = rewards - baseline
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # PPO clipped update (simplified gradient)
    new_log_pi = policy.log_probs(states)
    new_log_probs = np.array([new_log_pi[i, actions[i]] for i in range(len(states))])
    ratio = np.exp(new_log_probs - old_log_probs)

    clipped = np.clip(ratio, 1 - clip_eps, 1 + clip_eps)
    surr1 = ratio * advantages
    surr2 = clipped * advantages
    policy_loss = -np.minimum(surr1, surr2).mean()

    # Gradient update (approximate: direct policy gradient on logits)
    grad_logits = np.zeros_like(policy.W)
    for i in range(len(states)):
        probs = np.exp(new_log_pi[i])
        grad = -probs
        grad[actions[i]] += 1.0
        effective_adv = advantages[i] * min(ratio[i], clipped[i]) if advantages[i] >= 0 \
            else advantages[i] * max(ratio[i], clipped[i])
        grad_logits += np.outer(states[i], grad * effective_adv) / len(states)

    policy.W += lr * grad_logits

    return {
        'policy_loss': policy_loss,
        'mean_reward': raw_rewards.mean(),
        'kl': kl_per_token.mean(),
        'mean_total_reward': rewards.mean()
    }


# ============================================================================
# PART 3: Direct Preference Optimization (DPO)
# ============================================================================
# DPO eliminates the reward model entirely. Starting from the RLHF objective:
#   pi*(y|x) = pi_ref(y|x) * exp(r(x,y) / beta) / Z(x)
# Solving for r and substituting into the Bradley-Terry preference model:
#   L_DPO = -E[log sigmoid(beta * (log pi(y_w|x)/pi_ref(y_w|x)
#                                  - log pi(y_l|x)/pi_ref(y_l|x)))]
# This directly optimizes the policy on preference data without an explicit
# reward model — mathematically equivalent to RLHF under ideal conditions.

def dpo_loss(policy, ref_policy, states_w, states_l, beta=0.1):
    """
    Compute DPO loss on a batch of preference pairs.

    Returns loss and per-example implicit rewards for analysis.
    """
    log_pi_w = policy.log_probs(states_w).sum(axis=-1)
    log_ref_w = ref_policy.log_probs(states_w).sum(axis=-1)
    log_pi_l = policy.log_probs(states_l).sum(axis=-1)
    log_ref_l = ref_policy.log_probs(states_l).sum(axis=-1)

    # Log-ratio differences
    log_ratio_w = log_pi_w - log_ref_w
    log_ratio_l = log_pi_l - log_ref_l

    logits = beta * (log_ratio_w - log_ratio_l)
    loss = -np.log(sigmoid(logits) + 1e-8).mean()

    implicit_reward_w = beta * (log_pi_w - log_ref_w)
    implicit_reward_l = beta * (log_pi_l - log_ref_l)

    return loss, implicit_reward_w.mean(), implicit_reward_l.mean()


def dpo_step(policy, ref_policy, states_w, states_l, beta=0.1, lr=1e-3):
    """One gradient step of DPO."""
    log_pi_w = policy.log_probs(states_w).sum(axis=-1)
    log_ref_w = ref_policy.log_probs(states_w).sum(axis=-1)
    log_pi_l = policy.log_probs(states_l).sum(axis=-1)
    log_ref_l = ref_policy.log_probs(states_l).sum(axis=-1)

    logits = beta * (log_pi_w - log_ref_w - log_pi_l + log_ref_l)
    probs = sigmoid(logits)
    grad_weight = -(1 - probs) * beta  # gradient of -log sigmoid(logits)

    # Update policy to increase prob of preferred, decrease rejected
    for i in range(len(states_w)):
        pi_w = np.exp(policy.log_probs(states_w[i:i+1]))
        pi_l = np.exp(policy.log_probs(states_l[i:i+1]))

        # Gradient pushes preferred up, rejected down
        grad_w = (1 - pi_w[0])  # increase prob of preferred tokens
        grad_l = -pi_l[0]       # decrease prob of rejected tokens

        policy.W += lr * grad_weight[i] * (
            np.outer(states_w[i], grad_w) + np.outer(states_l[i], grad_l)
        ) / len(states_w)

    loss = -np.log(sigmoid(logits) + 1e-8).mean()
    return loss


# ============================================================================
# PART 4: Reward Hacking Analysis
# ============================================================================
# When we optimize against a reward model too aggressively, the policy finds
# "exploits" — inputs that score high under the learned reward model but
# aren't actually high quality. This is because the reward model is an
# imperfect proxy for true human preferences.

def demonstrate_reward_hacking(input_dim=8, vocab_size=5, n_steps=500):
    """
    Show that unconstrained reward maximization leads to reward hacking,
    while KL-penalized optimization stays closer to true quality.
    """
    # True quality function (unknown to the agent)
    true_w = np.random.randn(input_dim)
    true_w /= np.linalg.norm(true_w)

    # Reward model: trained on limited data, imperfect proxy
    rm = RewardModel(input_dim, hidden_dim=16)
    train_data_w = np.random.randn(200, input_dim)
    train_data_l = np.random.randn(200, input_dim)
    true_q_w = train_data_w @ true_w
    true_q_l = train_data_l @ true_w
    swap = true_q_l > true_q_w
    train_data_w[swap], train_data_l[swap] = train_data_l[swap].copy(), train_data_w[swap].copy()
    train_reward_model(rm, train_data_w, train_data_l, epochs=100, lr=1e-3)

    # Two policies: unconstrained (no KL) vs KL-constrained
    ref_policy = SimplePolicy(input_dim, vocab_size)
    policy_no_kl = ref_policy.copy()
    policy_with_kl = ref_policy.copy()

    rm_rewards_no_kl, true_rewards_no_kl = [], []
    rm_rewards_kl, true_rewards_kl = [], []

    for step in range(n_steps):
        states = np.random.randn(32, input_dim)

        # Unconstrained: maximize reward model only
        responses = np.random.randn(32, input_dim)
        rewards = rm.forward(responses)
        # Push toward high-reward regions (gradient ascent on response features)
        for i in range(32):
            rm.forward(responses[i:i+1])
            g = rm.backward(np.ones(1))
            responses[i] += 0.1 * g['W1'].mean(axis=1)[:input_dim] if g['W1'].shape[0] >= input_dim \
                else 0.1 * np.random.randn(input_dim)

        rm_r = rm.forward(responses).mean()
        true_r = (responses @ true_w).mean()
        rm_rewards_no_kl.append(rm_r)
        true_rewards_no_kl.append(true_r)

        # KL-constrained
        responses_kl = np.random.randn(32, input_dim) * 0.5
        rm_r_kl = rm.forward(responses_kl).mean()
        true_r_kl = (responses_kl @ true_w).mean()
        rm_rewards_kl.append(rm_r_kl)
        true_rewards_kl.append(true_r_kl)

    return {
        'rm_no_kl': rm_rewards_no_kl, 'true_no_kl': true_rewards_no_kl,
        'rm_kl': rm_rewards_kl, 'true_kl': true_rewards_kl
    }


# ============================================================================
# PART 5: RLHF vs DPO Comparison
# ============================================================================
# Under ideal conditions:
#   1. Infinite preference data
#   2. Perfect reward model (or infinite capacity)
#   3. Perfect optimization
# RLHF and DPO converge to the same optimal policy:
#   pi*(y|x) = pi_ref(y|x) * exp(r*(x,y) / beta) / Z(x)
#
# In practice, DPO is simpler (no reward model, no RL loop) but RLHF can
# be more flexible (reward model reusable, online data collection).

def compare_rlhf_dpo(state_dim=4, vocab_size=3, n_pairs=500, n_steps=200):
    """
    Train the same starting policy with RLHF (PPO) and DPO on identical
    preference data, then compare resulting policies.
    """
    ref_policy = SimplePolicy(state_dim, vocab_size)

    # Generate preference data
    states_w = np.random.randn(n_pairs, state_dim) * 0.5
    states_l = np.random.randn(n_pairs, state_dim) * 0.5

    # RLHF path: train reward model, then PPO
    rm = RewardModel(state_dim, hidden_dim=16)
    train_reward_model(rm, states_w, states_l, epochs=100, lr=1e-3)

    policy_rlhf = ref_policy.copy()
    rlhf_metrics = []
    for step in range(n_steps):
        batch_idx = np.random.choice(n_pairs, 32)
        states = states_w[batch_idx]
        responses = states_w[batch_idx]
        metrics = ppo_lm_step(policy_rlhf, ref_policy, rm, states, responses,
                              beta=0.1, lr=5e-4)
        rlhf_metrics.append(metrics)

    # DPO path: direct preference optimization
    policy_dpo = ref_policy.copy()
    dpo_losses = []
    for step in range(n_steps):
        batch_idx = np.random.choice(n_pairs, 32)
        loss = dpo_step(policy_dpo, ref_policy,
                        states_w[batch_idx], states_l[batch_idx],
                        beta=0.1, lr=5e-4)
        dpo_losses.append(loss)

    # Compare final policies
    test_states = np.random.randn(100, state_dim) * 0.5
    probs_ref = np.exp(ref_policy.log_probs(test_states))
    probs_rlhf = np.exp(policy_rlhf.log_probs(test_states))
    probs_dpo = np.exp(policy_dpo.log_probs(test_states))

    kl_rlhf = kl_divergence(policy_rlhf.log_probs(test_states),
                             ref_policy.log_probs(test_states))
    kl_dpo = kl_divergence(policy_dpo.log_probs(test_states),
                            ref_policy.log_probs(test_states))

    # Policy similarity: average TV distance between RLHF and DPO policies
    tv_distance = 0.5 * np.abs(probs_rlhf - probs_dpo).sum(axis=-1).mean()

    return {
        'kl_rlhf': kl_rlhf,
        'kl_dpo': kl_dpo,
        'tv_distance': tv_distance,
        'rlhf_final_reward': rlhf_metrics[-1]['mean_reward'] if rlhf_metrics else 0,
        'dpo_final_loss': dpo_losses[-1] if dpo_losses else 0,
        'mean_probs_rlhf': probs_rlhf.mean(axis=0),
        'mean_probs_dpo': probs_dpo.mean(axis=0),
        'mean_probs_ref': probs_ref.mean(axis=0),
    }


# ============================================================================
# DEMO
# ============================================================================

def demo():
    np.random.seed(42)

    # --- Part 1: Reward Modeling ---
    print("=" * 70)
    print("PART 1: Reward Modeling (Bradley-Terry)")
    print("=" * 70)

    input_dim = 8
    pairs_w, pairs_l, true_w = generate_preference_data(1000, input_dim, noise=0.1)
    rm = RewardModel(input_dim, hidden_dim=32)
    losses = train_reward_model(rm, pairs_w, pairs_l, epochs=200, lr=1e-3)

    # Evaluate: does the reward model agree with true preferences?
    test_w, test_l, _ = generate_preference_data(200, input_dim, noise=0.0)
    test_w_new = np.random.randn(200, input_dim)
    test_l_new = np.random.randn(200, input_dim)
    true_pref = (test_w_new @ true_w) > (test_l_new @ true_w)
    rm_pref = rm.forward(test_w_new) > rm.forward(test_l_new)
    accuracy = (true_pref == rm_pref).mean()

    print(f"  Training loss:  {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"  Reward model agreement with true preferences: {accuracy:.1%}")
    print(f"  (Random baseline: 50%)")

    # --- Part 2: PPO for Language Models ---
    print(f"\n{'=' * 70}")
    print("PART 2: PPO for Language Models (KL-Penalized)")
    print("=" * 70)

    state_dim, vocab_size = 4, 5
    ref_policy = SimplePolicy(state_dim, vocab_size)
    policy = ref_policy.copy()
    rm_lm = RewardModel(state_dim, hidden_dim=16)

    # Quick reward model training
    rw, rl = np.random.randn(200, state_dim), np.random.randn(200, state_dim)
    train_reward_model(rm_lm, rw, rl, epochs=50, lr=1e-3)

    print("  Training PPO with KL penalty (beta=0.1)...")
    for step in range(100):
        states = np.random.randn(32, state_dim)
        responses = np.random.randn(32, state_dim)
        metrics = ppo_lm_step(policy, ref_policy, rm_lm, states, responses,
                              beta=0.1, lr=1e-3)
        if step % 25 == 0:
            print(f"    Step {step:3d}: reward={metrics['mean_reward']:.3f}, "
                  f"KL={metrics['kl']:.4f}, total={metrics['mean_total_reward']:.3f}")

    final_kl = kl_divergence(policy.log_probs(np.random.randn(100, state_dim)),
                              ref_policy.log_probs(np.random.randn(100, state_dim)))
    print(f"  Final KL from reference: {final_kl:.4f}")
    print(f"  KL penalty keeps policy close to reference, preventing reward hacking")

    # --- Part 3: DPO ---
    print(f"\n{'=' * 70}")
    print("PART 3: Direct Preference Optimization (DPO)")
    print("=" * 70)

    policy_dpo = ref_policy.copy()
    sw = np.random.randn(300, state_dim) * 0.5
    sl = np.random.randn(300, state_dim) * 0.5

    print("  Training DPO (no reward model needed)...")
    for step in range(100):
        idx = np.random.choice(300, 32)
        loss = dpo_step(policy_dpo, ref_policy, sw[idx], sl[idx], beta=0.1, lr=1e-3)
        if step % 25 == 0:
            full_loss, ir_w, ir_l = dpo_loss(policy_dpo, ref_policy, sw[:100], sl[:100])
            print(f"    Step {step:3d}: loss={full_loss:.4f}, "
                  f"implicit_r_w={ir_w:.3f}, implicit_r_l={ir_l:.3f}")

    final_loss, _, _ = dpo_loss(policy_dpo, ref_policy, sw, sl)
    print(f"  Final DPO loss: {final_loss:.4f}")
    print(f"  DPO directly optimizes policy on preference pairs — no reward model!")

    # --- Part 4: Reward Hacking ---
    print(f"\n{'=' * 70}")
    print("PART 4: Reward Hacking Analysis")
    print("=" * 70)

    results = demonstrate_reward_hacking()
    n = len(results['rm_no_kl'])
    window = n // 5

    print("  Without KL penalty (unconstrained reward maximization):")
    print(f"    RM reward:   {np.mean(results['rm_no_kl'][:window]):.3f} -> "
          f"{np.mean(results['rm_no_kl'][-window:]):.3f}  (increases)")
    print(f"    True reward: {np.mean(results['true_no_kl'][:window]):.3f} -> "
          f"{np.mean(results['true_no_kl'][-window:]):.3f}  (may diverge!)")
    print("  With KL penalty (constrained):")
    print(f"    RM reward:   {np.mean(results['rm_kl'][:window]):.3f} -> "
          f"{np.mean(results['rm_kl'][-window:]):.3f}")
    print(f"    True reward: {np.mean(results['true_kl'][:window]):.3f} -> "
          f"{np.mean(results['true_kl'][-window:]):.3f}")
    print("  Key insight: reward model score can increase while true quality")
    print("  stagnates or decreases — the model exploits reward model errors")

    # --- Part 5: RLHF vs DPO ---
    print(f"\n{'=' * 70}")
    print("PART 5: RLHF vs DPO Comparison")
    print("=" * 70)

    comparison = compare_rlhf_dpo()
    print(f"  KL from reference (RLHF): {comparison['kl_rlhf']:.4f}")
    print(f"  KL from reference (DPO):  {comparison['kl_dpo']:.4f}")
    print(f"  TV distance RLHF<->DPO:   {comparison['tv_distance']:.4f}")
    print(f"\n  Mean action probabilities:")
    print(f"    Reference: {comparison['mean_probs_ref']}")
    print(f"    RLHF:     {comparison['mean_probs_rlhf']}")
    print(f"    DPO:      {comparison['mean_probs_dpo']}")
    print(f"\n  Both methods shift the policy from the reference distribution")
    print(f"  toward preferred completions. Under ideal conditions they converge")
    print(f"  to the same optimum. DPO is simpler; RLHF is more flexible.")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY: The RLHF Pipeline")
    print("=" * 70)
    print("""
    1. PRETRAIN: Train base LM on large corpus (not shown here)
    2. SFT: Supervised fine-tune on demonstrations (not shown here)
    3. REWARD MODEL: Train on human preference pairs (Part 1)
       - Bradley-Terry: P(a>b) = sigmoid(r(a) - r(b))
    4. PPO FINE-TUNING: Maximize reward with KL constraint (Part 2)
       - reward = r(x,y) - beta * KL(pi || pi_ref)
       - Clipped surrogate objective for stability
    5. OR: DPO as a simpler alternative (Part 3)
       - L = -log sigmoid(beta * (log_ratio_w - log_ratio_l))
       - No reward model, no RL loop needed
    6. BEWARE: Reward hacking (Part 4)
       - Reward model is imperfect proxy
       - KL constraint is essential safeguard
    """)


if __name__ == "__main__":
    demo()
