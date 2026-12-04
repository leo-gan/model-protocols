# Production Reference: Web-Scale Dataset Curation & Decontamination

This document explains how local single-machine curation (heuristic quality filters, MinHash deduplication, and $n$-gram benchmark decontamination) scales to multi-terabyte pretraining and post-training corpora (FineWeb, Dolma, DataTrove).

## Reference Pipeline Scale

| Stage | Local Benchmark (`GSM8K`, `7.5K` rows) | Production Corpus (`FineWeb-Edu` / `Dolma`, `1T–15T` tokens) |
| --- | --- | --- |
| **Execution Engine** | Single-process Python + PyTorch (`~1s`) | Distributed Ray / Spark / `datatrove` across 100–1,000 CPU nodes |
| **Exact Deduplication** | In-memory SHA-256 hash set | External-sort / Bloom filter over normalized URL + document hashes |
| **Near-Deduplication** | MinHash (`64` perms, `5`-word shingles) | MinHashLSH (`128` perms = `14` bands × `8`–`9` rows, Jaccard $\ge 0.80$) |
| **Quality Filtering** | Length, repetition ratio, target schema | Heuristic filters (Gopher/C4 rules) + fastText/DeBERTa educational quality classifiers |
| **Decontamination** | Exact 8-gram overlap against held-out test | 13-gram substring index (Suffix Array / Bloom) against all eval suites (MMLU, GSM8K, HumanEval, MATH) |

## MinHashLSH Banding Math

Exact pairwise Jaccard similarity across $N$ documents costs $O(N^2)$ comparisons (intractable past $N \sim 10^5$). MinHashLSH partitions $B \cdot R$ hash permutations into $B$ bands of $R$ hashes each. Two documents with true Jaccard similarity $J$ collide in at least one band with S-curve probability:

$$P(\text{candidate}) = 1 - \left(1 - J^R\right)^B$$

- Choosing $B = 16, R = 4$ (`64` permutations) puts the steep threshold around $J \approx (1/B)^{1/R} \approx 0.50$; choosing $B = 8, R = 8$ puts it around $J \approx 0.77$ — turning $O(N^2)$ into near-linear $O(N)$ candidate verification!

## Operational Considerations

- **Deduplication improves perplexity *and* prevents memorization:** Removing near-duplicates prevents models from burning capacity memorizing boilerplate headers and reduces PII regurgitation.
- **Always decontaminate BEFORE training, never rationalize after:** Even 1–2% leaked eval questions can artificially inflate benchmark accuracy by 5–10 points while delivering zero real-world capability gain.
- **Audit filter funnels, not just final row counts:** Record exact drop reasons (`too_short`, `bad_format`, `exact_dup`, `near_dup`, `contaminated`) in every run manifest so overly aggressive filters are spotted immediately.
