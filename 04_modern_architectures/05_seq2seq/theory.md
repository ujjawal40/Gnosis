# Sequence-to-Sequence — Mapping One Sequence to Another

## The Problem

Many tasks map a sequence to a sequence of a **different length**: translation, summarization, speech to text. A plain RNN emits one output per input, which doesn't fit. Seq2seq splits the job in two:
```
Encoder: x_1 ... x_T  →  representations h_1 ... h_T
Decoder: generates y_1 ... y_U one token at a time, conditioned on the encoder
```

---

## 1. The RNN Cell: GRU (Cho et al., 2014)

The GRU is a simpler cousin of the LSTM. It uses two gates and has no separate cell state:
```
z_t = σ(W_z [x_t, h_{t-1}] + b_z)              # update gate
r_t = σ(W_r [x_t, h_{t-1}] + b_r)              # reset gate
h̃_t = tanh(W_h [x_t, r_t ⊙ h_{t-1}] + b_h)     # candidate state
h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
```

**Intuition:**
- The **update gate** z decides how much of the old state to replace.
- The **reset gate** r decides how much of the past to use when building the candidate.

When z ≈ 0 the state is copied unchanged, so gradients can flow across many steps. This is the same trick the LSTM uses to fight vanishing gradients.

---

## 2. The Bottleneck of Vanilla Seq2seq (Sutskever et al., 2014)

The original model passes **only the final encoder state** h_T to the decoder. A whole sentence gets squeezed into one fixed-size vector, so quality drops sharply on long inputs.

---

## 3. Attention (Bahdanau et al., 2015)

At every decoder step, let the decoder look at **all** encoder states:
```
e_{t,j} = score(s_{t-1}, h_j)               # alignment score
α_{t,j} = softmax_j(e_{t,j})                 # attention weights
c_t     = Σ_j α_{t,j} h_j                    # context vector
s_t     = GRU([y_{t-1}, c_t], s_{t-1})
p(y_t)  = softmax(W_o [s_t, c_t])
```

Common score functions:
| Name | score(s, h) |
|------|-------------|
| Additive (Bahdanau) | vᵀ tanh(W_s s + W_h h) |
| Dot (Luong) | sᵀ h |
| Scaled dot | sᵀ h / √d |

The attention weights α form a soft **alignment**. In translation they mostly follow the diagonal, with swaps wherever the two languages order words differently.

> **Note on the code:** `bahdanau_attention` in `implementation.py` uses the **scaled dot-product** score for simplicity. It is not the additive form, though the structure (score → softmax → weighted sum) is identical.

---

## 4. Training: Teacher Forcing

During training, the decoder is fed the **ground-truth** previous token y*_{t-1} instead of its own prediction:
```
L = −Σ_t log p(y*_t | y*_{<t}, x)
```

- **Pro:** training is fast and stable.
- **Con:** it causes **exposure bias**. At inference the model consumes its own outputs, so an early mistake can push it into states it never saw during training. Scheduled sampling is one mitigation.

---

## 5. Decoding: Greedy vs Beam Search

The goal is to find the most probable output, argmax_y p(y | x). Searching all sequences exactly is intractable (|V|^U of them).

**Greedy:** take the argmax token at every step. It's fast but myopic: an early choice that looks good can lead to a worse sequence overall.

**Beam search:** keep the top-K partial hypotheses at each step.
```
for each step:
    expand each of K beams with every next token
    score(y) = Σ log p(y_t | y_<t, x)
    keep the best K
```

### Length normalization

Summing log-probabilities always penalizes longer outputs, because each extra term is ≤ 0. Normalize the score by length:
```
score(Y) = log P(Y) / |Y|^α         (α ≈ 0.6–1.0; Wu et al., 2016)
```
- α = 0 means no normalization, which biases toward short outputs.
- α = 1 is the per-token average.

---

## From Seq2seq to Transformers

The Transformer (Vaswani et al., 2017) keeps the encoder-decoder layout and the cross-attention from Bahdanau, but **replaces recurrence with self-attention**. That removes the sequential bottleneck inside the encoder and decoder too. T5, BART and the original Transformer are all direct descendants of this architecture.

---

## Connection to the Code

`implementation.py`:
- `GRUCell.forward` implements the update/reset gate equations above.
- `bahdanau_attention(query, keys, values)` computes the context vector and attention weights.
- `Encoder` runs the GRU over the source sequence.
- `Decoder.step` takes the previous token, attends over the encoder outputs and returns logits.
- `greedy_decode` takes the argmax at each step.
- `beam_search_decode` keeps `beam_width` hypotheses and ranks them by log P / |Y|^`length_penalty`.

---

## References
- Sutskever, Vinyals & Le (2014) "Sequence to Sequence Learning with Neural Networks"
- Cho et al. (2014) "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"
- Bahdanau, Cho & Bengio (2015) "Neural Machine Translation by Jointly Learning to Align and Translate"
- Luong, Pham & Manning (2015) "Effective Approaches to Attention-based Neural Machine Translation"
- Wu et al. (2016) "Google's Neural Machine Translation System" (length normalization)
- Bengio et al. (2015) "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks"
