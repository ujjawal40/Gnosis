# Tokenization — Choosing the Atoms of Language

## The Problem

A neural network can't read text; it reads integers. Tokenization decides **what each integer means**, and that choice shapes everything downstream: vocabulary size, sequence length, which words the model can represent at all, and how much compute each sentence costs.

There's a fundamental tension:

| Granularity | Vocabulary | Sequence length | Unknown words |
|-------------|-----------|-----------------|---------------|
| Characters | Tiny (~100) | Very long | None |
| Words | Huge (100K–1M+) | Short | Common (`<unk>`) |
| **Subwords** | **Moderate (30K–100K)** | **Moderate** | **Rare to none** |

Subword tokenization is the compromise every modern language model uses.

---

## 1. Character and Word Tokenizers

### Character-Level

Map each distinct character to an ID (`CharTokenizer`). Nothing is ever out of vocabulary, but:

- Sequences become 4–5× longer than with words. Attention costs $O(n^2)$, so that's 16–25× more attention compute.
- Each token carries little meaning, so the model must spend capacity learning spelling.

### Word-Level

Split on whitespace and keep the `max_vocab` most frequent words (`WordTokenizer`). Everything else becomes `<unk>`.

Word frequencies follow **Zipf's law**: the $r$-th most frequent word has frequency

$$f(r) \propto \frac{1}{r^{s}}, \quad s \approx 1$$

The tail is enormous. However large the vocabulary, new text keeps containing unseen words: names, typos, morphological variants ("tokenizers", "retokenized"), code, and other languages. Worse, `run`, `runs`, `running` and `runner` get unrelated IDs, so the model can't share what it learns about them.

---

## 2. Byte Pair Encoding (BPE)

Originally a compression algorithm (Gage, 1994), adapted for NMT by Sennrich et al. (2016) and used by GPT-2/3/4 and RoBERTa.

### Training Algorithm

```
1. Split each word into characters, append end-of-word marker </w>
2. Count every adjacent symbol pair, weighted by word frequency
3. Merge the most frequent pair (a, b) → "ab" everywhere
4. Record the merge; repeat for num_merges iterations
```

Formally, at each step choose

$$(a^*, b^*) = \arg\max_{(a,b)} \sum_{w \in \text{corpus}} \text{count}(w) \cdot \#\{(a,b) \text{ adjacent in } w\}$$

### Worked Example

Corpus: `low ×5, lower ×2, newest ×6, widest ×3`

```
Start:   l o w </w>   l o w e r </w>   n e w e s t </w>   w i d e s t </w>
Merge 1: (e, s)  freq 9   → "es"
Merge 2: (es, t) freq 9   → "est"
Merge 3: (est, </w>) 9    → "est</w>"
Merge 4: (l, o)  freq 7   → "lo"
Merge 5: (lo, w) freq 7   → "low"
```

Common morphemes like "est" and "low" emerge from frequency alone. Nobody told the algorithm about suffixes.

### Encoding

Apply the learned merges **in training order** to each new word (`BPETokenizer._tokenize_word`). A word seen often in training collapses to a single token; a rare word falls back to smaller pieces, down to individual characters, so it never becomes `<unk>` as long as its characters were seen.

The `</w>` marker distinguishes "est" at the end of a word ("newest") from "est" elsewhere ("establish"), and makes decoding unambiguous: `decode` concatenates tokens and replaces `</w>` with a space.

### Complexity

The implementation here rescans every pair after each merge, costing $O(M \cdot N)$ for $M$ merges over $N$ symbol occurrences. Production tokenizers (e.g. `tiktoken`, HuggingFace `tokenizers`) use priority queues and incremental pair counts to make training near-linear.

### Byte-Level BPE

GPT-2 runs BPE over **UTF-8 bytes** instead of Unicode characters. The base vocabulary is exactly 256 symbols, so *any* string (emoji, any script, binary junk) can be encoded with zero unknown tokens.

---

## 3. WordPiece

Used by BERT and DistilBERT (Schuster & Nakajima, 2012; Wu et al., 2016).

### Scoring: Likelihood, Not Raw Frequency

The original WordPiece picks the merge that most increases the training corpus likelihood under a unigram language model. That amounts to scoring a pair by

$$\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$$

This is a pointwise-mutual-information-style ratio. It prefers pairs that occur together **more than chance would predict**, not just pairs that are individually common. BPE would happily merge two very frequent symbols that co-occur only incidentally; WordPiece wouldn't.

> **Note on this implementation:** `WordPieceTokenizer.fit` scores candidate merges by raw frequency (`pair_scores[merged] += freq`), which makes the *training* closer to BPE. It keeps WordPiece's distinctive *representation* and *encoding* (below). Swapping the score for the ratio above is a good exercise.

### The `##` Continuation Prefix

Instead of an end-of-word marker, WordPiece marks **non-initial** pieces:

```
"unbelievable" → ["un", "##believ", "##able"]
```

`un` at the start of a word and `##un` inside a word are different tokens, because they behave differently linguistically.

### Encoding: Greedy Longest Match

`_tokenize_word` scans left to right. At each position it takes the **longest** vocabulary entry that matches (adding `##` if not at the word start), then continues from where it ended. If no prefix matches at all, it emits `<unk>` for that character and moves on. Unlike BPE, encoding doesn't replay merge rules; it only needs the final vocabulary.

---

## 4. Unigram Language Model (SentencePiece)

Used by T5, ALBERT, XLNet and (via SentencePiece) LLaMA. The module docstring lists it, but this file **doesn't implement it yet**. It's summarized here for completeness.

Unigram works **top-down**: start with a large candidate vocabulary and prune it. Each token $t$ has a probability $p(t)$, and a segmentation $\mathbf{x} = (x_1, \ldots, x_k)$ of a string has likelihood

$$P(\mathbf{x}) = \prod_{i=1}^{k} p(x_i)$$

Training alternates two steps:

1. **E-step:** find the most likely segmentation of each word with Viterbi, then re-estimate $p(t)$ (EM).
2. **Prune:** remove the tokens whose removal hurts total corpus likelihood the least (keep ~80% each round) until the target vocabulary size is reached.

Because it's probabilistic, Unigram can **sample** alternative segmentations ("subword regularization", Kudo 2018), a cheap data augmentation that makes models more robust to tokenization noise.

---

## 5. Why Tokenization Matters for Models

- **Compute:** tokens per word ("fertility") directly scales training and inference cost. A tokenizer trained mostly on English can need 2–5× more tokens for other languages, making them both slower and more expensive.
- **Arithmetic and spelling:** if "1234" splits as `["12", "34"]` and "1235" as `["123", "5"]`, digit-level patterns become inconsistent. This is part of why LLMs struggle with arithmetic and with counting letters. Many modern tokenizers split digits individually.
- **Embedding table size:** vocabulary $V$ and model width $d$ give a $V \times d$ embedding matrix (and often a tied output layer). With $V = 50{,}000$ and $d = 4096$, that's ~200M parameters.
- **Glitch tokens:** tokens that were frequent in the tokenizer's training data but rare in the model's training data get poorly trained embeddings and can trigger strange behavior.

---

## Comparison

| | BPE | WordPiece | Unigram |
|---|---|---|---|
| Direction | Bottom-up (merge) | Bottom-up (merge) | Top-down (prune) |
| Merge / keep criterion | Pair frequency | Likelihood gain (PMI-like) | Corpus likelihood loss |
| Word boundary marker | `</w>` suffix (or byte-level space) | `##` on continuations | `▁` on word starts |
| Encoding | Replay merges in order | Greedy longest match | Viterbi (most likely) |
| Deterministic? | Yes | Yes | Optionally sampled |
| Used by | GPT-2/3/4, RoBERTa | BERT, DistilBERT | T5, ALBERT, LLaMA (SentencePiece) |

---

## Code Map

| Concept | Code |
|---------|------|
| Character vocabulary | `CharTokenizer` |
| Top-k word vocabulary with `<unk>` | `WordTokenizer` |
| Pair counting, merging, BPE training | `BPETokenizer._get_pairs`, `_merge_pair`, `fit` |
| Applying merges to new words | `BPETokenizer._tokenize_word`, `encode`, `decode` |
| `##` vocabulary and greedy longest-match | `WordPieceTokenizer.fit`, `_tokenize_word` |
| Side-by-side comparison | `demo()` |

---

## Key Papers

- Gage (1994). *A New Algorithm for Data Compression.* C Users Journal.
- Sennrich, Haddow, Birch (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL.
- Schuster, Nakajima (2012). *Japanese and Korean Voice Search.* ICASSP.
- Wu et al. (2016). *Google's Neural Machine Translation System.* arXiv:1609.08144.
- Kudo (2018). *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates.* ACL.
- Kudo, Richardson (2018). *SentencePiece: A Simple and Language Independent Subword Tokenizer.* EMNLP Demo.
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2, byte-level BPE).
