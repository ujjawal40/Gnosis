# Contrastive & Self-Supervised Learning — Learning Without Labels

## The Problem

Labels are expensive; unlabeled data is nearly free. Can a network learn good representations from the data alone?

Self-supervised learning creates a supervisory signal from the data itself. The contrastive family uses one principle: **pull together representations of things that should be similar, push apart things that should be different.**

## Metric Learning Losses

**Contrastive loss (Hadsell et al.)**, on pairs with a similarity label y:
```
L = y · d² + (1 − y) · max(0, m − d)²,      d = ‖z_1 − z_2‖
```
Similar pairs are pulled together; dissimilar pairs are pushed at least margin m apart.

**Triplet loss (FaceNet)**, on an anchor a, positive p and negative n:
```
L = max(0, ‖a − p‖² − ‖a − n‖² + m)
```
Easy triplets give zero gradient, so **hard negative mining** (picking the closest negatives) is essential.

## SimCLR and NT-Xent

Take a batch of N images and create two augmented views of each (2N total). For each view, its partner is the positive and the other 2N − 2 views are negatives.

```
ℓ_i = −log [ exp(sim(z_i, z_j)/τ) / Σ_{k≠i} exp(sim(z_i, z_k)/τ) ]
```

where sim is cosine similarity and τ is a temperature. This is cross-entropy where the "correct class" is your augmented twin. It is also a lower bound on the mutual information between views (InfoNCE).

Key findings: strong augmentation is crucial (crop + color jitter), a projection head helps, and large batches (more negatives) help.

## Non-Contrastive Methods: No Negatives Needed

Without negatives, the trivial solution is to map everything to a constant (**representational collapse**). Two ways to avoid it:

**BYOL** uses asymmetry. An *online* network with an extra predictor tries to predict a *target* network's projection. The target is an exponential moving average of the online network:
```
L = 2 − 2 · cos( q(z_online), sg(z_target) )
θ_target ← τ θ_target + (1 − τ) θ_online
```
The predictor plus the stop-gradient (sg) plus the EMA prevent collapse empirically.

**Barlow Twins** uses redundancy reduction. Compute the cross-correlation matrix C between the two views' embeddings, normalized over the batch, and push it to the identity:
```
L = Σ_i (1 − C_ii)² + λ Σ_i Σ_{j≠i} C_ij²
```
The diagonal term gives invariance to augmentation; the off-diagonal term decorrelates features, so they can't all encode the same thing.

## Connection to the Code

- `contrastive_loss`, `triplet_loss`, `hard_negative_mining`: classic metric learning.
- `nt_xent_loss`: SimCLR's loss over a 2N batch.
- `byol_loss` + `ema_update`: the BYOL objective and target update.
- `barlow_twins_loss`: the cross-correlation objective.
- `SimpleEncoder`: a small encoder plus projection head used by `demo()`.

## Evaluating Representations

Freeze the encoder and train a **linear probe** on labeled data. High linear-probe accuracy means the representation organizes the data in a linearly separable way.

## References
- Hadsell, Chopra & LeCun (2006) "Dimensionality Reduction by Learning an Invariant Mapping"
- Schroff et al. (2015) "FaceNet"
- Oord et al. (2018) "Representation Learning with Contrastive Predictive Coding" (InfoNCE)
- Chen et al. (2020) "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR)
- Grill et al. (2020) "Bootstrap Your Own Latent" (BYOL)
- Zbontar et al. (2021) "Barlow Twins"
