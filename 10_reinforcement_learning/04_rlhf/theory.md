# Reinforcement Learning from Human Feedback (RLHF)

## The Alignment Problem

A pretrained language model predicts what text comes next on the internet. That is not the same as what is **helpful, honest, and harmless**. We cannot write down a reward function for "a good answer", but humans can easily say which of two answers they prefer.

RLHF turns those comparisons into a training signal.

---

## The Three-Stage Pipeline

```
1. SFT:     pretrained LM ──supervised fine-tune on demonstrations──▶ π_SFT
2. Reward:  human preference pairs (x, y_w ≻ y_l) ──▶ reward model r_φ(x, y)
3. RL:      optimize π_θ against r_φ with PPO, staying close to π_ref = π_SFT
```

---

## Stage 2: The Bradley-Terry Model

Assume each response has a latent quality score r(x, y). The probability that a human prefers y_w over y_l is:
```
P(y_w ≻ y_l | x) = exp(r(x,y_w)) / (exp(r(x,y_w)) + exp(r(x,y_l)))
                 = σ( r(x,y_w) − r(x,y_l) )
```

Fit it by maximum likelihood, which is binary cross-entropy on the reward difference:
```
L_RM(φ) = −E[ log σ( r_φ(x,y_w) − r_φ(x,y_l) ) ]
```

Only **differences** are identified: r and r + c(x) produce the same preferences.

---

## Stage 3: KL-Regularized RL

```
max_θ  E_{x, y~π_θ}[ r_φ(x, y) ] − β · KL( π_θ(·|x) || π_ref(·|x) )
```

In practice the KL term is added to the per-token reward:
```
R(x, y) = r_φ(x, y) − β Σ_t [ log π_θ(y_t|x,y_<t) − log π_ref(y_t|x,y_<t) ]
```
and PPO then optimizes this, with tokens as actions and the prefix as the state.

### Why the KL Term? Reward Hacking

The reward model is only an imperfect **proxy**, trained on a narrow distribution of responses. An optimizer pushed hard enough finds inputs where r_φ is high but true quality is not (Goodhart's law: "when a measure becomes a target, it ceases to be a good measure"). Examples include repetition, sycophancy, and length gaming. The KL penalty keeps π_θ in the region where r_φ can still be trusted.

| β | Behavior |
|---|---|
| Too low | Proxy reward climbs while true reward falls (hacking) |
| Too high | Policy barely moves from π_ref |

---

## DPO: Skipping the Reward Model

**Key insight:** the KL-regularized objective has a closed-form optimum:
```
π*(y|x) = (1/Z(x)) π_ref(y|x) exp( r(x,y) / β )
```

Rearrange it to express the reward in terms of the policy:
```
r(x,y) = β log [ π*(y|x) / π_ref(y|x) ] + β log Z(x)
```

Substitute into Bradley-Terry. The intractable Z(x) **cancels** in the difference:
```
L_DPO(θ) = −E[ log σ( β log π_θ(y_w|x)/π_ref(y_w|x)  −  β log π_θ(y_l|x)/π_ref(y_l|x) ) ]
```

The language model is secretly its own reward model. DPO is a supervised loss on preference pairs: no sampling, no critic, no PPO.

### RLHF vs DPO

| | RLHF (PPO) | DPO |
|---|---|---|
| Models in memory | policy, ref, reward, critic | policy, ref |
| Data | on-policy samples | fixed offline preference pairs |
| Stability | sensitive to PPO hyperparameters | simple classification loss |
| Exploration | can find responses outside the dataset | limited to the dataset |
| Optimum (in the ideal case) | π* | the same π* |

With infinite data and a perfect reward model, both target the same optimal policy. In practice they differ because of finite data, optimization, and on-policy vs offline training.

---

## In the Code

| Concept | Location |
|---|---|
| Bradley-Terry reward model | `implementation.py`: `RewardModel`, `train_reward_model` |
| PPO with KL penalty | `ppo_lm_step`, `kl_divergence` |
| DPO loss | `dpo_loss`, `dpo_step` |
| Reward hacking | `demonstrate_reward_hacking` |
| RLHF vs DPO | `compare_rlhf_dpo` |
| PyTorch trainers | `model.py`: `RLHFTrainer`, `DPOTrainer` |

---

## Key Papers

- Bradley & Terry (1952) — *Rank Analysis of Incomplete Block Designs*
- Christiano et al. (2017) — *Deep RL from Human Preferences*
- Stiennon et al. (2020) — *Learning to Summarize from Human Feedback*
- Ouyang et al. (2022) — *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT)
- Gao et al. (2023) — *Scaling Laws for Reward Model Overoptimization*
- Rafailov et al. (2023) — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*
