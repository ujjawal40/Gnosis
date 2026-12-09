# Quantization — Fewer Bits, Same Model

## The Problem

FP32 weights take 4 bytes each, so a 7B-parameter model needs 28 GB just for weights. Inference is usually **memory-bandwidth bound** (see Module 09): moving the weights costs more than computing with them. Storing weights in 8 or 4 bits cuts memory 4–8× and speeds up inference, as long as accuracy survives.

## Affine (Asymmetric) Quantization

Map a real range [x_min, x_max] onto integers [q_min, q_max]:

```
scale = (x_max − x_min) / (q_max − q_min)
zero_point = round(q_min − x_min / scale)

q = clamp( round(x / scale) + zero_point, q_min, q_max )
x̂ = scale · (q − zero_point)
```

The zero point guarantees that real 0.0 maps exactly to an integer. That matters for zero padding and ReLU outputs.

## Symmetric Quantization

Force zero_point = 0 and use a range symmetric around zero:
```
scale = max|x| / (2^{b−1} − 1)
q = clamp( round(x / scale), −(2^{b−1} − 1), 2^{b−1} − 1 )
```
Simpler integer arithmetic; wastes some range for skewed distributions. Standard for weights.

## Quantization Error

Rounding error is roughly uniform on [−scale/2, scale/2], so:
```
MSE ≈ scale² / 12
```
Each extra bit halves the scale and improves SNR by about 6 dB. Outliers are the enemy: one large value inflates the scale for every other value in the group.

## Granularity: Per-Tensor vs Per-Channel

Different output channels of a weight matrix can have very different ranges. **Per-channel quantization** gives each row its own scale, which greatly reduces error at little cost. Going further, **per-group** quantization (e.g. groups of 128) is what makes 4-bit LLM weights viable.

## Integer Arithmetic

A quantized linear layer computes in integers and rescales once at the end:
```
y = s_x s_w · Σ_k (q_x,k − z_x)(q_w,k − z_w) + b
```
Accumulation happens in int32 to avoid overflow. ReLU on quantized values is just `max(q, zero_point)`.

## PTQ vs QAT

**Post-Training Quantization (PTQ):** quantize a trained model, calibrating activation ranges on a small dataset. Fast; fine at 8 bits; degrades at 4 bits and below.

**Quantization-Aware Training (QAT):** simulate quantization during training with **fake quantization** (quantize then immediately dequantize in the forward pass). Rounding has zero gradient almost everywhere, so we use the **Straight-Through Estimator**:
```
∂ round(x) / ∂x ≈ 1      (inside the clamp range; 0 outside)
```
The network learns weights that are robust to rounding.

## Connection to the Code

- `compute_scale_zero_point`, `quantize`, `dequantize`: affine quantization.
- `symmetric_quantize` / `symmetric_dequantize`: the symmetric variant.
- `per_channel_quantize`: one scale per output channel.
- `quantized_linear`, `quantized_relu`: integer-domain operations.
- `quantization_error`: MSE and SNR as functions of bit width.
- `fake_quantize`, `FakeQuantizedLinear`: QAT with the straight-through estimator.

## References
- Jacob et al. (2018) "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference"
- Krishnamoorthi (2018) "Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper"
- Bengio, Léonard & Courville (2013) "Estimating or Propagating Gradients Through Stochastic Neurons" (STE)
- Dettmers et al. (2022) "LLM.int8()"
- Frantar et al. (2023) "GPTQ"
