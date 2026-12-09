# Reinforcement Learning Fundamentals

## From Labels to Rewards

Supervised learning is told the right answer for every input. Reinforcement learning only gets a **scalar reward**, often delayed, and its own actions decide what data it sees next. The agent has to work out which of its past decisions caused a good or bad outcome. This is the **credit assignment** problem.

---

## The Markov Decision Process

An MDP is a tuple (S, A, P, R, γ):
- **S**: states, **A**: actions
- **P(s'|s, a)**: transition dynamics
- **R(s, a)**: reward
- **γ ∈ [0, 1)**: discount factor (how much the future counts)

**Markov property:** the next state depends only on the current state and action, not on the history.

The goal is a policy π(a|s) that maximizes the expected discounted **return**:
```
G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ... = Σ_k γ^k r_{t+k}
```

---

## Value Functions and the Bellman Equations

```
V^π(s)    = E_π[G_t | s_t = s]                 (how good is this state?)
Q^π(s, a) = E_π[G_t | s_t = s, a_t = a]        (how good is this action here?)
```

**Bellman expectation equation:** a value is the immediate reward plus the discounted value of where you land:
```
V^π(s) = Σ_a π(a|s) [ R(s,a) + γ Σ_s' P(s'|s,a) V^π(s') ]
```

**Bellman optimality equation:** the optimal agent picks the best action:
```
V*(s)    = max_a [ R(s,a) + γ Σ_s' P(s'|s,a) V*(s') ]
Q*(s, a) = R(s,a) + γ Σ_s' P(s'|s,a) max_a' Q*(s', a')
```

Once you have Q*, the optimal policy is greedy: π*(s) = argmax_a Q*(s, a).

---

## Dynamic Programming (Model Known)

**Value iteration** applies the optimality equation as an update until it stops changing:
```
V_{k+1}(s) ← max_a [ R(s,a) + γ Σ_s' P(s'|s,a) V_k(s') ]
```
The Bellman operator is a γ-contraction, so this converges to V* from any starting point.

**Policy iteration** alternates two steps:
1. **Evaluate:** solve for V^π under the current policy
2. **Improve:** π ← greedy(V^π)

Each improvement step is guaranteed not to make the policy worse. It usually converges in far fewer outer iterations than value iteration, but each iteration costs more.

---

## Learning From Experience (Model Unknown)

**Monte Carlo:** run full episodes and average the observed returns.
```
Q(s, a) ← average of G_t over all first visits to (s, a)
```
Unbiased, but high variance, and it has to wait until the episode ends.

**Temporal Difference (TD):** bootstrap from your own current estimate.
```
TD error:   δ = r + γ V(s') - V(s)
TD(0):      V(s) ← V(s) + α δ
```
Lower variance and learns online, but biased by the current estimate.

### Q-Learning vs SARSA

| | Update target | Type |
|---|---|---|
| **SARSA** | r + γ Q(s', a') where a' is the action actually taken | On-policy |
| **Q-learning** | r + γ max_a' Q(s', a') | Off-policy |

**The cliff-walking lesson:** Q-learning learns the optimal path along the cliff edge, because it assumes greedy behavior in the future. SARSA accounts for its own ε-greedy exploration and learns the safer path further from the edge. During training SARSA collects more reward, while Q-learning learns the better final policy.

---

## Exploration vs Exploitation

**ε-greedy:** take a random action with probability ε and the greedy action otherwise. If you never explore, you never find out that a different action might be better.

---

## Deep Q-Networks

Tabular Q fails when the state space is large or continuous (e.g. CartPole). DQN approximates Q(s, a; θ) with a neural network and adds two stabilizers:
1. **Experience replay:** sample past transitions uniformly, which breaks the correlation between consecutive samples
2. **Target network:** compute targets with a slowly-updated copy θ⁻, so the target doesn't move with every gradient step
```
L(θ) = E[(r + γ max_a' Q(s', a'; θ⁻) - Q(s, a; θ))²]
```

---

## In the Code

| Concept | Location |
|---|---|
| GridWorld, CliffWorld | `implementation.py`: `GridWorld`, `CliffWorld` |
| Value / policy iteration | `value_iteration`, `policy_evaluation`, `policy_iteration` |
| Monte Carlo control | `monte_carlo_control` |
| Q-learning, SARSA | `q_learning`, `sarsa` |
| DQN, replay, target net | `model.py`: `DQNAgent`, `ReplayBuffer`, `QNetwork` |

---

## Key Papers

- Bellman (1957) — *Dynamic Programming*
- Watkins & Dayan (1992) — *Q-learning*
- Rummery & Niranjan (1994) — SARSA
- Sutton & Barto (2018) — *Reinforcement Learning: An Introduction*, 2nd ed.
- Mnih et al. (2015) — *Human-level control through deep reinforcement learning* (DQN)
