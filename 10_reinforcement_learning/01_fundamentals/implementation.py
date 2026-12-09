"""
Reinforcement Learning Fundamentals — From Scratch in NumPy
===========================================================

Tabular RL methods on GridWorld: the algorithms that every deep RL method
builds upon.  We implement the full progression from dynamic programming
(value/policy iteration — requires a known model) through Monte Carlo
(model-free, high variance) to temporal-difference learning (model-free,
lower variance, bootstrapping).

Key concepts:
  - Markov Decision Process (MDP): (S, A, P, R, gamma)
  - Bellman equations: the recursive structure of value functions
  - On-policy (SARSA) vs off-policy (Q-learning) control
  - Exploration vs exploitation (epsilon-greedy)
"""

import numpy as np
from collections import defaultdict

# ============================================================================
# PART 1: GridWorld Environment
# ============================================================================

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # up, down, left, right
ACTION_NAMES = {0: "U", 1: "D", 2: "L", 3: "R"}


class GridWorld:
    """
    Configurable grid world MDP.

    The agent starts at `start`, aims to reach `goal`, and must avoid walls.
    Each step costs -1 (encourages shortest path).  Reaching the goal gives
    +10.  Stepping into a wall or off the grid keeps the agent in place.

    The transition model is deterministic: P(s'|s,a) = 1 for the intended
    next state.  This keeps the focus on the RL algorithms, not stochastic
    dynamics.
    """

    def __init__(self, rows=5, cols=5, start=(0, 0), goal=(4, 4),
                 walls=None, step_reward=-1.0, goal_reward=10.0):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.walls = set(walls) if walls else {(1, 1), (2, 1), (3, 1), (1, 3)}
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.n_states = rows * cols
        self.n_actions = 4
        self.state = start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        """Take action, return (next_state, reward, done)."""
        dr, dc = ACTIONS[action]
        nr, nc = self.state[0] + dr, self.state[1] + dc

        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls:
            self.state = (nr, nc)

        if self.state == self.goal:
            return self.state, self.goal_reward, True

        return self.state, self.step_reward, False

    def get_next_state(self, state, action):
        """Deterministic transition model (for DP methods)."""
        dr, dc = ACTIONS[action]
        nr, nc = state[0] + dr, state[1] + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls:
            return (nr, nc)
        return state

    def get_reward(self, state, action, next_state):
        if next_state == self.goal:
            return self.goal_reward
        return self.step_reward

    def all_states(self):
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in self.walls:
                    yield (r, c)

    def render(self, values=None, policy=None):
        """ASCII rendering with optional value/policy overlay."""
        lines = []
        for r in range(self.rows):
            row_str = ""
            for c in range(self.cols):
                if (r, c) in self.walls:
                    row_str += "  ###  "
                elif (r, c) == self.goal:
                    row_str += " GOAL  "
                elif policy is not None and (r, c) in policy:
                    row_str += f"  {ACTION_NAMES[policy[(r,c)]]}    "
                elif values is not None and (r, c) in values:
                    row_str += f"{values[(r,c)]:6.1f} "
                else:
                    row_str += "   .   "
            lines.append(row_str)
        return "\n".join(lines)


# ============================================================================
# PART 2: Value Iteration
# ============================================================================

def value_iteration(env, gamma=0.99, theta=1e-6, max_iter=1000):
    """
    Bellman optimality equation solved iteratively:

        V(s) = max_a [ R(s,a,s') + gamma * V(s') ]

    We sweep over all states, updating V until the maximum change (delta)
    drops below theta.  The optimal policy is then extracted greedily.

    Complexity: O(|S|^2 * |A|) per iteration (here O(|S|*|A|) since
    transitions are deterministic).
    """
    V = {}
    for s in env.all_states():
        V[s] = 0.0
    V[env.goal] = 0.0

    for iteration in range(max_iter):
        delta = 0.0
        for s in env.all_states():
            if s == env.goal:
                continue
            old_v = V[s]
            action_values = []
            for a in range(env.n_actions):
                s_next = env.get_next_state(s, a)
                r = env.get_reward(s, a, s_next)
                action_values.append(r + gamma * V.get(s_next, 0.0))
            V[s] = max(action_values)
            delta = max(delta, abs(V[s] - old_v))

        if delta < theta:
            print(f"  Value iteration converged in {iteration + 1} iterations (delta={delta:.2e})")
            break

    policy = {}
    for s in env.all_states():
        if s == env.goal:
            continue
        best_a, best_val = 0, -float("inf")
        for a in range(env.n_actions):
            s_next = env.get_next_state(s, a)
            r = env.get_reward(s, a, s_next)
            val = r + gamma * V.get(s_next, 0.0)
            if val > best_val:
                best_a, best_val = a, val
        policy[s] = best_a

    return V, policy


# ============================================================================
# PART 3: Policy Iteration
# ============================================================================

def policy_evaluation(env, policy, gamma=0.99, theta=1e-6, max_iter=1000):
    """
    Evaluate a fixed policy by solving V^pi iteratively:

        V^pi(s) = R(s, pi(s), s') + gamma * V^pi(s')

    This is a system of linear equations; iterating is simpler than inverting
    the (I - gamma * P^pi) matrix for large state spaces.
    """
    V = {s: 0.0 for s in env.all_states()}
    for _ in range(max_iter):
        delta = 0.0
        for s in env.all_states():
            if s == env.goal:
                continue
            a = policy.get(s, 0)
            s_next = env.get_next_state(s, a)
            r = env.get_reward(s, a, s_next)
            new_v = r + gamma * V.get(s_next, 0.0)
            delta = max(delta, abs(new_v - V[s]))
            V[s] = new_v
        if delta < theta:
            break
    return V


def policy_iteration(env, gamma=0.99, max_iter=100):
    """
    Alternate:
      1. Policy evaluation  — compute V^pi exactly (up to convergence)
      2. Policy improvement — set pi(s) = argmax_a [R + gamma * V(s')]

    Guaranteed to converge in at most |A|^|S| steps (usually far fewer).
    Often converges in 3-6 iterations even on large grids because each
    improvement step can fix many states at once.
    """
    policy = {s: 0 for s in env.all_states() if s != env.goal}

    for iteration in range(max_iter):
        V = policy_evaluation(env, policy, gamma)

        stable = True
        for s in env.all_states():
            if s == env.goal:
                continue
            old_a = policy[s]
            best_a, best_val = 0, -float("inf")
            for a in range(env.n_actions):
                s_next = env.get_next_state(s, a)
                r = env.get_reward(s, a, s_next)
                val = r + gamma * V.get(s_next, 0.0)
                if val > best_val:
                    best_a, best_val = a, val
            policy[s] = best_a
            if old_a != best_a:
                stable = False

        if stable:
            print(f"  Policy iteration converged in {iteration + 1} iterations")
            return V, policy

    print(f"  Policy iteration: max iterations reached ({max_iter})")
    return V, policy


# ============================================================================
# PART 4: Monte Carlo Methods
# ============================================================================

def generate_episode(env, policy_fn, max_steps=200):
    """Generate one complete episode following policy_fn."""
    episode = []
    state = env.reset()
    for _ in range(max_steps):
        action = policy_fn(state)
        next_state, reward, done = env.step(action)
        episode.append((state, action, reward))
        state = next_state
        if done:
            break
    return episode


def monte_carlo_control(env, gamma=0.99, epsilon=0.1, n_episodes=5000):
    """
    First-visit Monte Carlo control with epsilon-greedy exploration.

    For each (s, a) pair, we average the returns from the first time it
    appears in an episode.  No bootstrapping — we wait until the episode
    ends, which means:
      + Unbiased estimates of Q(s,a)
      - High variance (whole-episode returns are noisy)
      - Only works for episodic tasks

    The epsilon-greedy policy ensures continued exploration:
        pi(a|s) = 1-epsilon+epsilon/|A|  if a = argmax Q(s,·)
                   epsilon/|A|            otherwise
    """
    Q = defaultdict(lambda: np.zeros(env.n_actions))
    returns_count = defaultdict(lambda: np.zeros(env.n_actions))
    returns_sum = defaultdict(lambda: np.zeros(env.n_actions))

    def epsilon_greedy(state):
        if np.random.random() < epsilon:
            return np.random.randint(env.n_actions)
        return int(np.argmax(Q[state]))

    episode_rewards = []

    for ep in range(n_episodes):
        episode = generate_episode(env, epsilon_greedy)
        total_reward = sum(r for _, _, r in episode)
        episode_rewards.append(total_reward)

        G = 0.0
        visited = set()
        for t in reversed(range(len(episode))):
            s, a, r = episode[t]
            G = gamma * G + r

            if (s, a) not in visited:
                visited.add((s, a))
                returns_sum[s][a] += G
                returns_count[s][a] += 1
                Q[s][a] = returns_sum[s][a] / returns_count[s][a]

    policy = {}
    for s in env.all_states():
        if s != env.goal and s in Q:
            policy[s] = int(np.argmax(Q[s]))

    avg_last = np.mean(episode_rewards[-500:]) if len(episode_rewards) >= 500 else np.mean(episode_rewards)
    print(f"  Monte Carlo: {n_episodes} episodes, avg reward (last 500) = {avg_last:.1f}")
    return Q, policy, episode_rewards


# ============================================================================
# PART 5: Temporal Difference Learning
# ============================================================================

def q_learning(env, gamma=0.99, alpha=0.1, epsilon=0.1, n_episodes=5000):
    """
    Q-learning (off-policy TD control).

    Update rule:
        Q(s,a) += alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

    Off-policy: the target uses max (greedy) regardless of what action the
    agent actually took.  This allows the agent to learn the optimal policy
    while following an exploratory (epsilon-greedy) behavior policy.

    The key advantage over MC: we update after every step (bootstrapping),
    so we don't need to wait for the episode to end.  Lower variance, but
    biased (bootstrap target depends on current Q estimates).
    """
    Q = defaultdict(lambda: np.zeros(env.n_actions))
    episode_rewards = []

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0.0

        for _ in range(200):
            if np.random.random() < epsilon:
                action = np.random.randint(env.n_actions)
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, done = env.step(action)
            total_reward += reward

            # Off-policy: use max over next actions
            best_next = np.max(Q[next_state]) if not done else 0.0
            td_error = reward + gamma * best_next - Q[state][action]
            Q[state][action] += alpha * td_error

            state = next_state
            if done:
                break

        episode_rewards.append(total_reward)

    policy = {}
    for s in env.all_states():
        if s != env.goal and s in Q:
            policy[s] = int(np.argmax(Q[s]))

    avg_last = np.mean(episode_rewards[-500:]) if len(episode_rewards) >= 500 else np.mean(episode_rewards)
    print(f"  Q-learning: {n_episodes} episodes, avg reward (last 500) = {avg_last:.1f}")
    return Q, policy, episode_rewards


def sarsa(env, gamma=0.99, alpha=0.1, epsilon=0.1, n_episodes=5000):
    """
    SARSA (on-policy TD control).

    Update rule:
        Q(s,a) += alpha * [ r + gamma * Q(s',a') - Q(s,a) ]

    On-policy: the target uses the action a' that the agent will *actually*
    take (from the same epsilon-greedy policy).  This makes SARSA more
    conservative — it accounts for the exploration noise in its value
    estimates.

    Classic example: cliff-walking.  Q-learning learns the optimal (risky)
    path along the cliff edge because it evaluates the greedy policy.
    SARSA learns the safer path away from the cliff because it accounts
    for the chance of random exploratory steps falling off.
    """
    Q = defaultdict(lambda: np.zeros(env.n_actions))
    episode_rewards = []

    def epsilon_greedy(state):
        if np.random.random() < epsilon:
            return np.random.randint(env.n_actions)
        return int(np.argmax(Q[state]))

    for ep in range(n_episodes):
        state = env.reset()
        action = epsilon_greedy(state)
        total_reward = 0.0

        for _ in range(200):
            next_state, reward, done = env.step(action)
            total_reward += reward

            next_action = epsilon_greedy(next_state) if not done else 0
            # On-policy: use the action we will actually take
            next_q = Q[next_state][next_action] if not done else 0.0
            td_error = reward + gamma * next_q - Q[state][action]
            Q[state][action] += alpha * td_error

            state = next_state
            action = next_action
            if done:
                break

        episode_rewards.append(total_reward)

    policy = {}
    for s in env.all_states():
        if s != env.goal and s in Q:
            policy[s] = int(np.argmax(Q[s]))

    avg_last = np.mean(episode_rewards[-500:]) if len(episode_rewards) >= 500 else np.mean(episode_rewards)
    print(f"  SARSA: {n_episodes} episodes, avg reward (last 500) = {avg_last:.1f}")
    return Q, policy, episode_rewards


# ============================================================================
# Cliff-Walking Environment (demonstrates SARSA vs Q-learning difference)
# ============================================================================

class CliffWorld(GridWorld):
    """
    4x12 grid with a cliff along the bottom row.  The agent starts at
    bottom-left and must reach bottom-right.  Stepping on the cliff
    gives -100 and resets to start.

    Q-learning learns the optimal path along the cliff edge (risky).
    SARSA learns the safer path one row above (accounting for exploration).
    """

    def __init__(self):
        super().__init__(rows=4, cols=12, start=(3, 0), goal=(3, 11),
                         walls=set(), step_reward=-1.0, goal_reward=0.0)
        self.cliff = {(3, c) for c in range(1, 11)}

    def step(self, action):
        dr, dc = ACTIONS[action]
        nr, nc = self.state[0] + dr, self.state[1] + dc

        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            self.state = (nr, nc)

        if self.state in self.cliff:
            self.state = self.start
            return self.state, -100.0, False

        if self.state == self.goal:
            return self.state, 0.0, True

        return self.state, self.step_reward, False


# ============================================================================
# Demo
# ============================================================================

def demo():
    print("=" * 70)
    print("REINFORCEMENT LEARNING FUNDAMENTALS — FROM SCRATCH")
    print("=" * 70)
    np.random.seed(42)

    # --- GridWorld setup ---
    env = GridWorld(rows=5, cols=5, start=(0, 0), goal=(4, 4),
                    walls={(1, 1), (2, 1), (3, 1), (1, 3)})
    print("\nGridWorld (5x5):")
    print(env.render())

    # --- Part 2: Value Iteration ---
    print("\n" + "-" * 50)
    print("PART 2: Value Iteration")
    print("-" * 50)
    V_vi, pi_vi = value_iteration(env, gamma=0.99)
    print("\nLearned values:")
    print(env.render(values=V_vi))
    print("\nOptimal policy:")
    print(env.render(policy=pi_vi))

    # --- Part 3: Policy Iteration ---
    print("\n" + "-" * 50)
    print("PART 3: Policy Iteration")
    print("-" * 50)
    V_pi, pi_pi = policy_iteration(env, gamma=0.99)
    print("\nLearned values:")
    print(env.render(values=V_pi))
    policies_match = all(pi_vi.get(s) == pi_pi.get(s) for s in env.all_states() if s != env.goal)
    print(f"\nPolicies match value iteration: {policies_match}")

    # --- Part 4: Monte Carlo ---
    print("\n" + "-" * 50)
    print("PART 4: Monte Carlo Control")
    print("-" * 50)
    Q_mc, pi_mc, rewards_mc = monte_carlo_control(env, n_episodes=10000)
    print("\nMC policy:")
    print(env.render(policy=pi_mc))

    # --- Part 5: Temporal Difference ---
    print("\n" + "-" * 50)
    print("PART 5: Temporal Difference Learning")
    print("-" * 50)
    print("\nQ-learning on GridWorld:")
    Q_ql, pi_ql, rewards_ql = q_learning(env, n_episodes=10000)
    print("Policy:")
    print(env.render(policy=pi_ql))

    print("\nSARSA on GridWorld:")
    Q_sa, pi_sa, rewards_sa = sarsa(env, n_episodes=10000)
    print("Policy:")
    print(env.render(policy=pi_sa))

    # --- Cliff-walking comparison ---
    print("\n" + "-" * 50)
    print("SARSA vs Q-learning on Cliff-Walking")
    print("-" * 50)
    print("4x12 grid, cliff along bottom row (cols 1-10)")
    print("Q-learning: optimal but risky (along cliff edge)")
    print("SARSA: safer path (one row above cliff)\n")

    cliff = CliffWorld()
    _, pi_cliff_ql, rew_cliff_ql = q_learning(cliff, epsilon=0.1, n_episodes=5000)
    cliff2 = CliffWorld()
    _, pi_cliff_sa, rew_cliff_sa = sarsa(cliff2, epsilon=0.1, n_episodes=5000)

    # Show the row the agent prefers at column 5 (middle of the cliff)
    ql_row = None
    sa_row = None
    for r in range(4):
        if (r, 5) in pi_cliff_ql:
            if pi_cliff_ql[(r, 5)] == 3:  # moving right
                ql_row = r
        if (r, 5) in pi_cliff_sa:
            if pi_cliff_sa[(r, 5)] == 3:
                sa_row = r

    print(f"  Q-learning prefers row {ql_row} at mid-cliff (row 3 = cliff edge)")
    print(f"  SARSA prefers row {sa_row} at mid-cliff (row 2 = one above cliff)")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Method':<25} {'Type':<15} {'Model?':<10} {'Variance':<10} {'Bias':<8}")
    print("-" * 68)
    print(f"{'Value Iteration':<25} {'DP':<15} {'Yes':<10} {'None':<10} {'None':<8}")
    print(f"{'Policy Iteration':<25} {'DP':<15} {'Yes':<10} {'None':<10} {'None':<8}")
    print(f"{'Monte Carlo':<25} {'MC':<15} {'No':<10} {'High':<10} {'None':<8}")
    print(f"{'Q-learning':<25} {'TD (off)':<15} {'No':<10} {'Low':<10} {'Some':<8}")
    print(f"{'SARSA':<25} {'TD (on)':<15} {'No':<10} {'Low':<10} {'Some':<8}")
    print()
    print("Key insight: TD methods bootstrap (use current Q estimates in updates),")
    print("trading some bias for much lower variance than Monte Carlo.")
    print("Q-learning (off-policy) learns optimal policy regardless of behavior;")
    print("SARSA (on-policy) is safer because it accounts for exploration noise.")


if __name__ == "__main__":
    demo()
