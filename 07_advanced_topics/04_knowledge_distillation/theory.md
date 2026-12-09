# Knowledge Distillation — Compressing What a Model Knows

## The Problem

Large models are accurate but expensive to deploy. Small models are cheap but, trained from scratch on hard labels, noticeably worse. Can a small **student** learn from a large **teacher** better than from the labels alone?

## Dark Knowledge

A one-hot label says "this is a 2". A trained teacher's output says "this is a 2, it looks a bit like a 7, and nothing like a 4". These **relative probabilities among wrong classes** encode the teacher's learned similarity structure. Hinton called it *dark knowledge*.

With a normal softmax, those small probabilities are nearly zero and carry no gradient signal. So we soften them.

## Temperature-Scaled Softmax

```
p_i(T) = exp(z_i / T) / Σ_j exp(z_j / T)
```

- T = 1: standard softmax.
- T > 1: flatter distribution; the ratios between small probabilities become visible.
- T → ∞: uniform.

## Distillation Loss

```
L = α · T² · KL( p_teacher(T) ‖ p_student(T) ) + (1 − α) · CE( y, p_student(1) )
```

- The **soft term** matches the student's softened distribution to the teacher's.
- The **hard term** keeps the student anchored to the true labels.
- The **T² factor** matters: the gradients of the soft term scale as 1/T², so multiplying by T² keeps both terms on comparable scales when you change T.

## Feature Distillation (FitNets)

Match intermediate representations, not just outputs:

```
L_feat = Σ_l ‖ r_l(h_l^student) − h_l^teacher ‖²
```

where r_l is a small learned projection when the dimensions differ. This gives the student "hints" about *how* the teacher computes, not just what it outputs.

## Why It Works

- Soft targets carry more bits of information per example than hard labels.
- They act as a strong, data-dependent regularizer: the student learns smoother decision boundaries.
- Gradients from soft targets have lower variance than gradients from one-hot labels.

## Connection to the Code

- `softmax(logits, temperature)` and `kl_divergence` implement the softened distributions.
- `SimpleNetwork` is used for both the wide teacher and the narrow student.
- `distillation_loss` combines the T²-scaled KL term with cross-entropy, weighted by α.
- `feature_distillation_loss` implements the FitNets-style hint loss.
- `demo()` trains a teacher, then compares a student trained on labels alone against one trained with distillation.

## Variants Worth Knowing

- **Self-distillation:** teacher and student share an architecture; it still helps ("Born-Again Networks").
- **Online distillation:** peers teach each other during training.
- **LLM distillation:** smaller language models trained on a larger model's token distributions.

## References
- Hinton, Vinyals & Dean (2015) "Distilling the Knowledge in a Neural Network"
- Romero et al. (2015) "FitNets: Hints for Thin Deep Nets"
- Furlanello et al. (2018) "Born-Again Neural Networks"
- Sanh et al. (2019) "DistilBERT"
