# Dataset Curation & Filtering

> **Category:** Supporting
> **Dataset:** `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU, < 2 min) · Lab (CPU, < 1 min) · Benchmark (CPU, < 1 min)
> **Est. Download:** ~3 MB (reused across all GSM8K protocols) · **Prerequisites:** None (CPU-only, Track 1)

## 1. Motivation

Model quality is often bounded far more tightly by **data cleanliness** than by architecture tweaks. Duplicate examples cause models to memorize boilerplate, malformed targets poison gradient updates, and test-set contamination silently invalidates every downstream evaluation metric.

Choose a dedicated dataset curation protocol when:

- You want a repeatable, auditable filtering funnel (quality heuristics -> exact dedup -> MinHashLSH near-dedup -> benchmark $n$-gram decontamination) before SFT, LoRA, DPO, or pretraining.
- You want planted-needle verification proving your filters actually catch duplicates and test leaks.

**Tradeoff:** Overly aggressive filters can discard legitimate hard examples; logging per-stage drop counts in every manifest keeps retention transparent.

## 2. Math & Algorithm

**1. MinHash Jaccard Approximation:** Represent each document as its set of word $k$-shingles $S(d)$. Under $m$ independent universal hash functions $h_i(x) = (a_i x + b_i) \bmod p$, the MinHash signature $M_i(d) = \min_{s \in S(d)} h_i(s)$ satisfies:

$$\Pr\!\left[M_i(d_1) = M_i(d_2)\right] = \frac{|S(d_1) \cap S(d_2)|}{|S(d_1) \cup S(d_2)|} = J(d_1, d_2)$$

**2. LSH Banding:** Partition the $m = 64$ signature into $B = 16$ bands of $R = 4$ hashes so only documents sharing a band hash are checked for exact Jaccard $\ge 0.85$, reducing $O(N^2)$ comparisons to near-linear $O(N)$.

**3. Benchmark $n$-gram Decontamination:** Index every normalized 8-gram across the held-out `test` split (`1,319` questions) and reject any training row sharing an 8-gram with `test`.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (GSM8K train + test)"]
    B --> C["run.py (Quality, Exact Dedup, Decontam, MinHashLSH)"]
    C --> D["curated.jsonl + curation_report.json"]
    D --> E["evaluate.py (Invariant Audit + Planted-Needle Test)"]
    E --> F["JSON Manifest (results/dataset-curation)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~65 lines of pure PyTorch/Python) verifies two core primitives on synthetic examples:

1. **Vectorized MinHash accuracy:** Compares exact 3-shingle Jaccard similarity against a 128-permutation MinHash estimator on a near-duplicate paraphrase (`doc_a` vs. `doc_b`) and an unrelated document (`doc_a` vs. `doc_c`).
2. **8-gram contamination index:** Proves that a single-word-edited paraphrase of an eval question is caught while a clean question passes with zero false positives.

```bash
uv run python mechanism.py
```

Expected output:

```text
Near-dup Jaccard (A vs B): exact=0.895 | MinHash(128)=0.805
Unrelated Jaccard (A vs C): exact=0.000 | MinHash(128)=0.000
8-gram contamination check: leaked_paraphrase=True | clean_doc=False
Glass-box dataset curation check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/supporting/dataset-curation/`:

```bash
# 1. Glass-box MinHash & n-gram contamination check
uv run python mechanism.py

# 2. Online asset download to shared cache (reuses pinned GSM8K if cached)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline curation, audit, and planted-needle verification
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

Swap `configs/smoke.yaml` (`500` rows) for `configs/lab.yaml` (`3,000` rows) or `configs/benchmark.yaml` (full `7,473` GSM8K train rows). See [configs/production.md](configs/production.md) for distributed terabyte-scale curation pipelines.

## 6. Expected Results

Verified locally on Ubuntu 22.04 CPU (20 threads):

| Tier | Input Rows | Kept Rows (Retention) | Exact / Near Dups Dropped | Test 8-gram Leaks Dropped | Repetition Dropped | Runtime | Planted-Needle Catch Rate |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| **Smoke** | `500` | `494` (`98.8%`) | `0` / `0` | `6` | `0` | `0.12s` | `100%` |
| **Lab** | `3,000` | `2,964` (`98.8%`) | `0` / `0` | `36` | `0` | `0.54s` | `100%` |
| **Benchmark** | `7,473` | `7,378` (`98.73%`) | `0` / `1` | `94` | `0` | `2.17s` | `100%` |

## 7. Failure Modes

- **Case/punctuation-sensitive deduplication:** Hashing raw text misses duplicates that differ only by whitespace, trailing periods, or capitalization. *Fix:* always normalize to lowercase alphanumeric tokens before hashing or shingling.
- **Over-aggressive $n$-gram length (`n <= 4`) in decontamination:** Short $n$-grams like `"how many apples does"` collide across unrelated math word problems and wipe out valid training data. *Fix:* use `n >= 8` (or `13`-grams on large web corpora) and audit dropped samples manually.
- **Trusting LSH candidates without exact Jaccard verification:** Banding produces false-positive candidate collisions by design. *Fix:* always verify exact shingle Jaccard $\ge \tau$ on candidate pairs before dropping.
- **Shipping unverified filters:** Silent regex or hashing bugs can make a filter drop 0% of leaks. *Fix:* run planted-needle tests (as in `evaluate.py`) on every change.

## 8. Exercises

1. **Inspect real near-duplicates and test-overlap rows:** Print the dropped `near_dup` and `contaminated` rows from `configs/benchmark.yaml` to see whether GSM8K's official train split contains template paraphrases or accidental overlap with its test split.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Log dropped rows inside `curate_rows()` in `run.py` on `configs/benchmark.yaml`. Many of the `94` 8-gram matches are boilerplate math phrasing (e.g., recurring multi-word setup templates), while several are close numeric rewrites of test word problems — illustrating why human spot-auditing of dropped rows is essential.
   </details>

2. **Threshold sensitivity sweep:** Lower `contamination_ngram` from `8` to `5` and `near_dup_jaccard` from `0.85` to `0.60` in `configs/lab.yaml` and inspect how sharply `retention_pct` drops.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   At `n=5`, common English phrases like `"how many total apples did"` collide across hundreds of unrelated word problems, dropping `retention_pct` dramatically (from `98.8%` down toward `< 60%`) with mostly false positives.
   </details>

3. **Train LoRA on raw vs. curated GSM8K:** Point `lora-finetuning` at `curated.jsonl` vs. raw GSM8K and compare held-out evaluation loss via `scripts/compare_results.py`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Because `98.7%` of GSM8K train is retained after curation, perplexity stays nearly identical (or rises by `~0.01` once accidental test 8-gram overlaps are removed), giving you a cleaner, leak-free estimate of true generalization.
   </details>
