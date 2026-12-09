# Efficient Attention — Making Transformers Cheap Enough to Serve

## The Problem

Standard multi-head attention has two costs that dominate at scale:

1. **Compute and memory grow quadratically with length:** O(n²·d) for the score matrix QKᵀ.
2. **Inference is limited by memory bandwidth:** during autoregressive decoding, every new token must read the keys and values of *all* previous tokens.

Most "efficient attention" methods attack one of these two costs.

---

## 1. Standard Multi-Head Attention (Baseline)

```
head_h = softmax(Q_h K_hᵀ / √d_k) V_h
MHA(X) = Concat(head_1..head_H) W_O
```

Each of the H heads has its own Q, K and V projections. During generation the model stores K and V for every head and every past token.

---

## 2. KV-Cache

In autoregressive generation, the K and V of past tokens **never change**. Recomputing them at every step wastes work:
```
Without cache: step t recomputes K, V for all t tokens   → O(t²) total work per sequence
With cache:    step t computes K, V for 1 new token,
               appends to cache, attends over the cache   → O(t) work per step
```

The catch is that the cache itself is large:
```
KV cache bytes = 2 × layers × heads × d_head × seq_len × batch × bytes_per_value
```
For a 7B model (32 layers, 32 heads, d_head = 128) at 4K context in FP16, that's about **2 GB per sequence**. Shrinking this cache is what MQA and GQA are for.

---

## 3. Multi-Query Attention — MQA (Shazeer, 2019)

All query heads **share a single K and V head**:
```
head_h = softmax(Q_h Kᵀ / √d_k) V        (K, V shared across heads)
```

- The KV cache shrinks by a factor of **H**, for example 32× smaller.
- Decoding becomes much faster because far less memory has to be read per token.
- **Cost:** some quality loss, since every head has to use the same keys and values.

---

## 4. Grouped-Query Attention — GQA (Ainslie et al., 2023)

GQA sits between MHA and MQA. The H query heads are split into G groups, and each group shares one K/V head:
```
G = H  → standard MHA
G = 1  → MQA
1 < G < H → GQA       (LLaMA-2 70B uses H = 64, G = 8)
```

- The KV cache shrinks by a factor of **H / G**.
- Quality stays close to MHA, and speed is close to MQA.
- An existing MHA checkpoint can be "uptrained" into GQA by mean-pooling its K/V heads within each group.

---

## 5. Sliding Window Attention (Longformer, Mistral)

Each token attends only to its neighbors within a window of size w:
```
mask(i, j) = 1  if |i − j| ≤ w/2  else 0
cost: O(n · w) instead of O(n²)
```

### Why local attention still sees far

Information hops one window per layer. After L layers the **receptive field is about L · w**. Mistral 7B, with w = 4096 and 32 layers, can in theory carry information about 131K tokens back.

It also bounds the KV cache: you only need to keep the last w tokens (a rolling buffer).

---

## Comparison

| Method | KV cache size | Score compute | Quality vs MHA |
|--------|--------------|---------------|----------------|
| MHA | H × n | O(n²) | Baseline |
| MQA | 1 × n | O(n²) | Slightly lower |
| GQA | G × n | O(n²) | ≈ Same |
| Sliding window | H × w | O(n·w) | Same locally, relies on depth for long range |

These ideas combine. Mistral 7B, for example, uses **GQA + sliding window + KV-cache** together.

---

## Connection to the Code

`implementation.py`:
- `scaled_dot_product_attention` and `multi_head_attention` form the MHA baseline.
- `KVCache` and `attention_with_kv_cache` append the new token's K/V and attend over the cache, giving the same output as full recomputation.
- `multi_query_attention` uses a single shared `W_k`/`W_v` projection.
- `grouped_query_attention` repeats each K/V head across its group of query heads.
- `sliding_window_attention` builds a band mask of width `window_size` and sets out-of-window scores to −1e9 before the softmax.

For the IO-aware approach that removes the O(n²) *memory* cost without approximating anything, see `09_gpu_systems/03_flash_attention`.

---

## References
- Shazeer (2019) "Fast Transformer Decoding: One Write-Head is All You Need"
- Beltagy et al. (2020) "Longformer: The Long-Document Transformer"
- Ainslie et al. (2023) "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
- Jiang et al. (2023) "Mistral 7B"
- Pope et al. (2022) "Efficiently Scaling Transformer Inference"
