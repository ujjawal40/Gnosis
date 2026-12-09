# Positional Encodings — Teaching Attention About Order

## The Problem Positional Encodings Solve

Self-attention is **permutation-equivariant**. Shuffle the input tokens and the outputs shuffle the same way:
```
Attention(PX) = P · Attention(X)      for any permutation matrix P
```

So "dog bites man" and "man bites dog" look identical to a bare Transformer. Something has to inject **where** each token sits. There are two broad families:
- **Absolute:** give each position its own signal (sinusoidal, learned).
- **Relative:** make the attention score depend on the distance i − j (RoPE, ALiBi, T5 bias).

---

## 1. Sinusoidal Encoding (Vaswani et al., 2017)

Add a fixed vector to each token embedding:
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
x_pos = embed(token) + PE(pos)
```

Each pair of dimensions is a sinusoid with its own wavelength, running geometrically from 2π up to 10000·2π. Low dimensions change fast and high dimensions change slowly, much like the digits of a binary counter.

**Why sin and cos?** For any fixed offset k, PE(pos + k) is a **linear function** of PE(pos), namely a rotation of each (sin, cos) pair:
```
[sin(ω(p+k))]   [ cos ωk   sin ωk] [sin ωp]
[cos(ω(p+k))] = [-sin ωk   cos ωk] [cos ωp]
```
This makes relative offsets easy for the network to learn, and the encoding needs no parameters.

---

## 2. Learned Positional Embeddings (BERT, GPT-2)

Learn one vector per position: `x_pos = embed(token) + P[pos]`, where P is a (max_len × d) parameter matrix.

- **Pro:** flexible, since the model learns whatever position code it needs.
- **Con:** there is no embedding for positions past `max_len`, so it **cannot extrapolate** to longer sequences.

---

## 3. Rotary Position Embedding — RoPE (Su et al., 2021)

Instead of *adding* position, **rotate** the query and key vectors. Split q into pairs (q_2i, q_2i+1) and rotate each pair by the angle θ_i · m, where m is the position:
```
θ_i = base^(-2i/d)          (base = 10000)
[q'_2i  ]   [cos mθ_i  -sin mθ_i] [q_2i  ]
[q'_2i+1] = [sin mθ_i   cos mθ_i] [q_2i+1]
```

### The key property

Rotations compose, and R(a)ᵀR(b) = R(b − a). So for a query at position m and a key at position n:
```
⟨R(mθ) q, R(nθ) k⟩ = qᵀ R(mθ)ᵀ R(nθ) k = qᵀ R((n−m)θ) k
```
**The attention score depends only on the relative offset n − m**, even though each vector was rotated by its absolute position. You get relative position for free, with no extra parameters, and it slots straight into ordinary dot-product attention.

Used by LLaMA, Mistral, PaLM, GPT-NeoX.

---

## 4. ALiBi — Attention with Linear Biases (Press et al., 2022)

Drop positional embeddings entirely. Instead, add a distance penalty straight to the attention scores:
```
score(i, j) = q_i · k_j / √d − m_h · |i − j|
```

Each head h gets a fixed slope from a geometric sequence:
```
m_h = 2^(-8h / H)      for h = 1..H
```

- Heads with **large** slopes attend locally, and heads with **small** slopes see far.
- It adds no parameters.
- It **extrapolates well**: a model trained on 1K tokens can run on 2K+ with little loss, because "farther means less attention" is a rule that holds at any length.

Used by BLOOM and MPT.

---

## 5. T5 Relative Position Bias (Raffel et al., 2020)

Learn a scalar bias per (head, distance bucket) and add it to the attention logits:
```
score(i, j) = q_i · k_j + b_h[bucket(i − j)]
```

Bucketing keeps the table small:
- **Small distances** (< num_buckets/2) each get their own bucket, so exact nearby offsets are known.
- **Large distances** share **logarithmically spaced** buckets up to `max_distance`.

**Intuition:** the difference between offsets 1 and 2 matters, but the difference between 100 and 101 doesn't.

---

## Comparison

| Method | Type | Parameters | Extrapolates? | Where it acts |
|--------|------|-----------|---------------|---------------|
| Sinusoidal | Absolute | 0 | Somewhat | Added to input |
| Learned | Absolute | max_len × d | No | Added to input |
| RoPE | Relative | 0 | Moderately (with scaling tricks) | Rotates Q, K |
| ALiBi | Relative | 0 | Yes | Bias on scores |
| T5 bias | Relative | buckets × heads | Moderately | Bias on scores |

---

## Connection to the Code

`implementation.py` follows the same five parts:
- `sinusoidal_encoding(max_len, d_model)` builds the sin/cos table.
- `LearnedPositionalEncoding` is a random-initialized lookup table.
- `rope_frequencies` computes θ_i = base^(−2i/d). `apply_rope` rotates the even/odd dimension pairs. `rope_dot_product` shows the scores depend only on m − n.
- `alibi_slopes` and `alibi_bias` build the (heads, seq, seq) penalty tensor −m_h|i − j|.
- `t5_relative_position_bucket` maps offsets to exact and log-spaced buckets.

---

## References
- Vaswani et al. (2017) "Attention Is All You Need"
- Shaw et al. (2018) "Self-Attention with Relative Position Representations"
- Raffel et al. (2020) "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" (T5)
- Su et al. (2021) "RoFormer: Enhanced Transformer with Rotary Position Embedding"
- Press et al. (2022) "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"
