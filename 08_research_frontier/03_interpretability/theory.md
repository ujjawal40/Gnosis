# Interpretability: Which Inputs Drove This Prediction?

## Motivation

A network that is 98% accurate can still be right for the wrong reasons: it
might classify wolves by the snow in the background, or diagnose pneumonia
from the hospital's scanner watermark. **Attribution methods** answer a
narrow but useful question: *for this input and this output, how much did
each input feature contribute?*

`implementation.py` builds a small two-layer MLP (`InterpretableMLP`) with a
hand-written `backward_to_input`, then implements four families of attribution
on top of it.

---

## 1. Gradient Saliency

### The Math (Simonyan et al., 2014)
```
S(x) = | ∂y_c / ∂x |
```
`y_c` is the score for target class c. The gradient is a first-order Taylor
approximation: around x, `y_c(x + ε) ≈ y_c(x) + ∇y_c · ε`. Features with large
gradient are the ones where a small nudge would most change the output.

### The Problem
Gradients describe the **local slope**, not the **contribution**. ReLU
networks are piecewise linear, so gradients jump between regions and saliency
maps are noisy. And a saturated feature (one that has already pushed the
output as far as it can) has near-zero gradient, even though it matters.

### SmoothGrad (Smilkov et al., 2017)
```
S_smooth(x) = (1/n) Σ_i | ∇y_c(x + ε_i) |,    ε_i ~ N(0, σ²)
```
Averaging over noisy copies smooths out the jumps. `smooth_gradient_saliency`
uses n = 50 and σ = 0.1.

---

## 2. Integrated Gradients

### The Idea (Sundararajan et al., 2017)
Instead of the gradient at one point, integrate it along a straight path from
a **baseline** x′ (an input meaning "no information", usually zeros) to x:

```
IG_i(x) = (x_i − x′_i) · ∫₀¹ ∂y_c(x′ + α(x − x′)) / ∂x_i  dα
```

### Why It Fixes Saturation
Along the path, a saturated feature *did* have a large gradient before it
saturated. Integrating captures that contribution.

### The Completeness Axiom
By the fundamental theorem of calculus for path integrals:
```
Σ_i IG_i(x) = y_c(x) − y_c(x′)
```
Attributions add up exactly to the change in output. That turns attribution
into accounting: every unit of the prediction is assigned to some feature.

### Connection to the Code
`integrated_gradients` approximates the integral with a Riemann sum over
`n_steps + 1` points. You can check completeness numerically: sum the
attributions and compare with `y_c(x) − y_c(0)`. The gap shrinks as
`n_steps` grows.

### The Catch
The answer depends on the baseline. A black image is a natural baseline for
photos; for tabular data, "zero" may itself be a meaningful value.

---

## 3. Occlusion Sensitivity

### The Idea (Zeiler & Fergus, 2014)
Don't use gradients at all. Remove a feature (or patch) and see what happens:
```
I_i = p_c(x) − p_c(x with feature i set to 0)
```

### Trade-offs
- **Pro:** model-agnostic and easy to explain. It measures an actual change
  in output, not a local slope.
- **Con:** costs one forward pass per patch, and "set to 0" can push the input
  off the data distribution, so you partly measure the model's reaction to
  strange inputs.

`occlusion_sensitivity` takes a `patch_size`. For images, a patch larger than
one pixel avoids the case where neighboring pixels make up for the missing
one.

---

## 4. Permutation Importance (a Rough Shapley Approximation)

### Shapley Values (the ideal)
From cooperative game theory: feature i's attribution is its average marginal
contribution over every ordering of features:
```
φ_i = Σ_{S ⊆ F\{i}} [ |S|! (|F|−|S|−1)! / |F|! ] · ( f(S ∪ {i}) − f(S) )
```
Shapley values are the unique attribution that satisfies efficiency (sums to
the output), symmetry, dummy (unused features get zero), and additivity. But
they cost exponentially many evaluations.

### What the Code Does
`permutation_importance` replaces one feature at a time with values drawn from
a background dataset and averages the drop in probability. That's the
"marginal contribution with all other features present" term. It's a single
slice of the Shapley sum, not the full average over subsets, so it
**misses interactions** between features. KernelSHAP and sampling-based Shapley
estimators make up the difference.

Replacing a feature with background samples, rather than zero, keeps inputs
closer to the data distribution than occlusion does.

---

## Comparing the Methods

| Method | Cost (forward + backward passes) | Satisfies completeness | Handles saturation | Needs gradients |
|--------|------------------------|---------------|-------------------|-----------------|
| Gradient | 1 | No | No | Yes |
| SmoothGrad | n | No | Partly | Yes |
| Integrated Gradients | n steps | **Yes** | Yes | Yes |
| Occlusion | #patches | No | Yes | No |
| Permutation / Shapley | #features × n | Shapley: yes | Yes | No |

---

## Beyond Attribution

Attribution tells you *which inputs* mattered, not *what the network computes*.
Two directions go further:
- **Probing classifiers:** train a linear model on a hidden layer to test
  whether a concept is linearly decodable there.
- **Mechanistic interpretability:** reverse-engineer circuits (attention
  heads, MLP neurons, sparse-autoencoder features) into human-readable
  algorithms.

These aren't implemented here yet, but they're the natural next step.

---

## Key Papers
- Simonyan, Vedaldi & Zisserman (2014), *Deep Inside Convolutional Networks*
- Zeiler & Fergus (2014), *Visualizing and Understanding Convolutional Networks*
- Smilkov et al. (2017), *SmoothGrad: Removing Noise by Adding Noise*
- Sundararajan, Taly & Yan (2017), *Axiomatic Attribution for Deep Networks* (Integrated Gradients)
- Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* (SHAP)
- Adebayo et al. (2018), *Sanity Checks for Saliency Maps*
- Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits*
