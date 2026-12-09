# Residual Networks — Why Deeper Stopped Meaning Worse

## The Degradation Problem

By 2015, the lesson from AlexNet and VGG was "deeper is better." But stacking more layers onto a plain CNN hit a wall: a 56-layer plain network had **higher training error** than a 20-layer one (He et al., 2016).

This is not overfitting — training error itself got worse. Since a deeper network can trivially represent a shallower one (just make the extra layers identity maps), the deeper network *should* be at least as good. The problem is that SGD can't find that solution. **Plain layers find it hard to learn the identity.**

Residual networks fix this with one change: add the input back to the output.

---

## 1. Residual Learning

### The Reformulation

Let $H(x)$ be the mapping we want a block to learn. Instead of learning $H$ directly, the block learns the **residual**:

$$F(x) = H(x) - x \quad\Longrightarrow\quad y = F(x) + x$$

```
Plain:      x → [Conv → BN → ReLU → Conv → BN] → ReLU → y
Residual:   x → [Conv → BN → ReLU → Conv → BN] → (+x) → ReLU → y
```

If the optimal $H$ is close to identity, the block only needs to push $F(x) \to 0$, which weight decay and small initializations do naturally. Learning "do nothing" goes from hard to the default.

### Projection Shortcuts

When the block changes spatial size (stride 2) or channel count, $x$ and $F(x)$ no longer have the same shape. The shortcut then becomes a learned projection:

$$y = F(x) + W_s x$$

where $W_s$ is a 1×1 convolution with matching stride. In the code this is the `need_projection` flag in `BasicResidualBlock`, set when `stride != 1` or `in_channels != out_channels`.

---

## 2. Why Gradients Flow: The Derivation

Consider a stack of residual blocks $x_{l+1} = x_l + F(x_l, W_l)$ (ignoring the final ReLU, as in pre-activation ResNets). Unrolling from layer $l$ to a deeper layer $L$:

$$x_L = x_l + \sum_{i=l}^{L-1} F(x_i, W_i)$$

Differentiating the loss $\mathcal{L}$:

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L}\left(1 + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} F(x_i, W_i)\right)$$

The **"1"** is the key term. However deep the network, the gradient at $x_L$ reaches $x_l$ directly, without passing through any weight matrices. It can't vanish unless the residual term happens to cancel it exactly.

Compare a plain network, where the gradient is a product of Jacobians:

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L}\prod_{i=l}^{L-1} \frac{\partial F(x_i)}{\partial x_i}$$

If each Jacobian has spectral norm slightly below 1 (say 0.9), after 50 layers the gradient shrinks by $0.9^{50} \approx 0.005$. If slightly above 1, it explodes. **A product is fragile; a sum is not.**

`analyze_gradient_flow()` measures this empirically: it backpropagates a random gradient through plain, residual, and highway stacks of depth 5, 10, 20, and 50 and records the gradient norm at each layer.

---

## 3. Bottleneck Blocks

Deep ResNets (50/101/152 layers) use a cheaper block:

```
x → 1×1 (reduce C → C/4) → 3×3 (C/4 → C/4) → 1×1 (expand C/4 → C) → (+x)
```

### Cost Comparison

For $C$ channels on an $H \times W$ feature map, FLOPs per block are:

| Block | Convolutions | Multiply-adds per position |
|-------|-------------|---------------------------|
| Basic (two 3×3, $C \to C$) | $2 \cdot 9C^2$ | $18C^2$ |
| Bottleneck ($C = 4m$) | $1\cdot4m^2 + 9m^2 + 4m^2$ | $17m^2 = 1.06\,C^2$ |

With the 4× channel reduction, the bottleneck is ~17× cheaper than a basic block at the same width, so the network can be much deeper and wider for the same budget. In the code, `BottleneckBlock.EXPANSION = 4` sets the reduction ratio: `mid_channels` is the narrow width, and the block outputs `mid_channels * 4` channels.

---

## 4. Relatives: Highway and Dense Connections

### Highway Networks (Srivastava et al., 2015)

Highway networks came before ResNet and use a **learned gate** instead of a fixed identity:

$$T(x) = \sigma(W_T x + b_T), \qquad H(x) = \text{ReLU}(W_H x + b_H)$$
$$y = T(x) \odot H(x) + (1 - T(x)) \odot x$$

- $T \to 0$: the layer passes $x$ through unchanged ("highway")
- $T \to 1$: the layer fully transforms

`HighwayBlock` initializes `b_T = -2`, so $\sigma(-2) \approx 0.12$: each layer starts mostly as pass-through, which keeps deep stacks trainable from the first step. ResNet can be read as a highway network with the gate fixed at $T = 0.5$ on both paths (up to scale) and no parameters spent on gating. The fact that ResNet works as well or better shows that the identity path matters more than learning when to use it.

### Dense Connections (Huang et al., 2017)

DenseNet replaces addition with **concatenation**:

$$x_l = H_l([x_0, x_1, \ldots, x_{l-1}])$$

Every layer sees the feature maps of all previous layers in the block. Each layer adds only `growth_rate` ($k$) new channels, so after $n$ layers a block has $C_0 + nk$ channels (tracked as `DenseBlock.out_channels`).

| | ResNet | DenseNet |
|---|---|---|
| Combine | $F(x) + x$ (sum) | $[x, F(x)]$ (concat) |
| Features | Overwritten / refined | Preserved and reused |
| Channels | Constant within a stage | Grow linearly with depth |
| Gradient path | Identity through the sum | Direct edge from every later layer |

---

## 5. Intuition: Ensembles and Iterative Refinement

Two complementary ways to see why residual nets work:

1. **Implicit ensemble** (Veit et al., 2016): unrolling $n$ residual blocks gives $2^n$ paths of different lengths from input to output. Most of the gradient flows through the short paths, so a ResNet behaves like an ensemble of relatively shallow networks. Deleting a single block from a trained ResNet barely hurts accuracy, which a plain net can't survive.

2. **Iterative refinement:** each block nudges the representation, $x \leftarrow x + F(x)$, like a step of gradient descent or a forward-Euler step of an ODE. That second view leads directly to Neural ODEs (`07_advanced_topics/02_neural_ode`), where $\frac{dx}{dt} = F(x, t)$.

---

## 6. Practical Notes

- **Batch norm after each conv** (`batch_norm_forward`) keeps the residual branch at a sensible scale. Some variants zero-initialize the last BN's $\gamma$ in each block, so every block starts as an exact identity.
- **Pre-activation ResNets** (He et al., 2016b) move BN and ReLU *before* the convs and drop the ReLU after the addition. This gives a fully clean identity path, matching the derivation in Section 2.
- **Global average pooling** (`global_avg_pool`) replaces large fully connected heads, cutting parameters and adding some robustness to spatial translation.
- Skip connections are now everywhere: every Transformer sublayer is `x + Sublayer(LayerNorm(x))`.

---

## Code Map

| Concept | Code |
|---------|------|
| Conv, BN, ReLU, pooling primitives | `conv2d_forward`, `batch_norm_forward`, `relu`, `global_avg_pool` |
| $y = F(x) + x$ with projection shortcut | `BasicResidualBlock` |
| 1×1 → 3×3 → 1×1 with 4× expansion | `BottleneckBlock` |
| Concatenative connectivity | `DenseLayer`, `DenseBlock` |
| Gated skip connection | `HighwayBlock` |
| Plain vs residual vs highway gradient norms | `analyze_gradient_flow()` |

---

## Key Papers

- He, Zhang, Ren, Sun (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- He, Zhang, Ren, Sun (2016b). *Identity Mappings in Deep Residual Networks.* ECCV.
- Srivastava, Greff, Schmidhuber (2015). *Highway Networks / Training Very Deep Networks.* NeurIPS.
- Huang, Liu, van der Maaten, Weinberger (2017). *Densely Connected Convolutional Networks.* CVPR.
- Veit, Wilber, Belongie (2016). *Residual Networks Behave Like Ensembles of Relatively Shallow Networks.* NeurIPS.
- Ioffe, Szegedy (2015). *Batch Normalization.* ICML.
