# Multi-Task Learning — One Network, Many Objectives

## The Idea

Train one model on several related tasks at once:
```
L_total = Σ_t w_t · L_t(θ_shared, θ_t)
```
Shared structure acts as an **inductive bias**: features that help several tasks are more likely to be real, general features rather than noise. Benefits: better generalization, data efficiency for low-resource tasks, and one model to deploy instead of many.

## Architectures

**Hard parameter sharing:** a shared backbone with task-specific heads.
```
x → [shared encoder] → h → head_1 → ŷ_1
                          → head_2 → ŷ_2
```
Strong regularization; the risk of overfitting drops roughly in proportion to the number of tasks (Baxter, 1997).

**Soft parameter sharing (Cross-Stitch Networks):** each task has its own network, and learned linear units mix activations between them at each layer:
```
[x̃_A]   [α_AA  α_AB] [x_A]
[x̃_B] = [α_BA  α_BB] [x_B]
```
The network learns *how much* to share at each depth, instead of you deciding.

## The Hard Part: Balancing Tasks

Tasks differ in loss scale, difficulty and convergence speed. With naive equal weights, one task can dominate the shared gradients.

**Loss-ratio weighting:** normalize each loss by its initial value, so all tasks start on equal footing.

**Uncertainty weighting (Kendall et al.)** treats each task's homoscedastic noise σ_t as a learnable parameter:
```
L = Σ_t [ (1 / 2σ_t²) · L_t + log σ_t ]
```
Noisy or hard tasks get down-weighted automatically, and the log σ_t term stops σ from growing without bound. In practice you learn s_t = log σ_t² for stability.

**GradNorm (Chen et al.)** balances gradient *magnitudes* rather than losses. With G_t = ‖∇_W w_t L_t‖ on the last shared layer and relative training rate r_t = (L_t / L_t(0)) / mean(·):
```
L_grad = Σ_t | G_t − mean(G) · r_t^α |
```
The weights w_t are updated to minimize L_grad, so tasks that are training slowly get larger gradients. α controls how aggressively.

## Negative Transfer and Gradient Conflict

When tasks compete, their gradients on the shared parameters point in conflicting directions (negative cosine similarity), and joint training can be worse than separate models. Remedies include projecting conflicting gradients (PCGrad) and grouping tasks by affinity.

## Connection to the Code

- `SharedBackbone`: hard sharing with per-task heads.
- `uniform_weighting`, `loss_ratio_weighting`: baseline weighting schemes.
- `UncertaintyWeighting`: learnable log-variances.
- `GradNorm`: gradient-norm balancing with asymmetry parameter α.
- `CrossStitch`: learned soft sharing between two task columns.

## References
- Caruana (1997) "Multitask Learning"
- Misra et al. (2016) "Cross-Stitch Networks for Multi-task Learning"
- Kendall, Gal & Cipolla (2018) "Multi-Task Learning Using Uncertainty to Weigh Losses"
- Chen et al. (2018) "GradNorm"
- Yu et al. (2020) "Gradient Surgery for Multi-Task Learning" (PCGrad)
- Ruder (2017) "An Overview of Multi-Task Learning in Deep Neural Networks"
