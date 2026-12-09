# Continual Learning — Learning Without Forgetting

## The Problem

Humans learn new skills without erasing old ones. Neural networks trained sequentially on task A and then task B usually lose A almost entirely. This is **catastrophic forgetting** (McCloskey & Cohen, 1989).

Why: gradient descent on L_B moves the shared weights wherever reduces L_B, with no term saying "don't break A". The weights that encoded A get overwritten.

This is the **stability–plasticity dilemma**: a network must stay plastic enough to learn new tasks and stable enough to keep old ones.

## Elastic Weight Consolidation (EWC)

Not all weights matter equally for task A. Protect the important ones and let the rest move.

From a Bayesian view, after task A the posterior p(θ | D_A) is approximated by a Gaussian (Laplace approximation) centered at θ*_A, with precision given by the **Fisher information**:
```
F_i = E_{x∼D_A, y∼p_θ(y|x)} [ (∂ log p(y | x, θ) / ∂θ_i)² ]
```
F_i measures how sharply the log-likelihood depends on θ_i: high F_i means that weight matters for A.

Learning task B then minimizes:
```
L(θ) = L_B(θ) + (λ / 2) Σ_i F_i (θ_i − θ*_A,i)²
```
Each weight sits on a spring anchored at its old value, with stiffness F_i. λ sets the trade-off:
- λ = 0: plain fine-tuning; catastrophic forgetting.
- λ too large: the network is frozen and can't learn B.

The **empirical Fisher** uses the true labels instead of samples from the model, and only the diagonal is kept. Both are approximations that make EWC tractable.

## Online EWC

Standard EWC stores one (F, θ*) pair per task, so memory grows linearly with the number of tasks. Online EWC keeps a single running estimate:
```
F̃_t = γ · F̃_{t−1} + F_t,       anchor = θ*_t
```
γ < 1 lets very old tasks fade gradually. Memory is constant in the number of tasks.

## Other Families

- **Replay:** store or generate old examples and mix them into new training (experience replay, generative replay). Often the strongest baseline.
- **Architectural:** add capacity per task (Progressive Networks, which freeze old columns and add lateral connections). No forgetting, but growth is unbounded.
- **Other regularizers:** Synaptic Intelligence (path-integral importance), MAS, LwF (distill the old model's outputs).

## Measuring It

Build an accuracy matrix R where R_{i,j} = accuracy on task j after training on task i, for T tasks.
```
Average Accuracy  ACC = (1/T) Σ_j R_{T,j}
Backward Transfer BWT = (1/(T−1)) Σ_{j<T} (R_{T,j} − R_{j,j})      (negative = forgetting)
Forward Transfer  FWT = (1/(T−1)) Σ_{j>1} (R_{j−1,j} − b_j)        (b_j = random-init baseline)
```

## Connection to the Code

- `SimpleMLP` + `make_task_data` + `demo_catastrophic_forgetting`: train on A, then B, and watch A collapse.
- `compute_fisher_diagonal`: the empirical diagonal Fisher from squared per-sample gradients.
- `EWC`: stores a (Fisher, anchor) pair per task and adds the quadratic penalty.
- `OnlineEWC`: a running Fisher with decay γ.
- `compute_cl_metrics`: ACC, BWT and FWT from the accuracy matrix.

## References
- McCloskey & Cohen (1989) "Catastrophic Interference in Connectionist Networks"
- Kirkpatrick et al. (2017) "Overcoming Catastrophic Forgetting in Neural Networks" (EWC)
- Schwarz et al. (2018) "Progress & Compress" (Online EWC)
- Zenke, Poole & Ganguli (2017) "Continual Learning Through Synaptic Intelligence"
- Rusu et al. (2016) "Progressive Neural Networks"
- Lopez-Paz & Ranzato (2017) "Gradient Episodic Memory" (ACC/BWT/FWT metrics)
