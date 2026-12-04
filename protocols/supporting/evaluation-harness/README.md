# Evaluation Harness

> **Category:** Supporting
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~995 MB (reused across all Qwen2.5-0.5B protocols) · **Prerequisites:** [Supervised Training](../../creation/supervised-training/README.md)

## 1. Motivation

Before adding more LLM adaptation protocols (Full SFT, QLoRA, DPO, Distillation, Pruning), we need a **standardized, deterministic evaluation harness** that scores any checkpoint or adapter under identical prompt templates, token masking, decoding settings, and error taxonomy.

Choose a dedicated evaluation harness when:

- You want apples-to-apples perplexity, task exact-match accuracy, confidence intervals, and latency across base, fine-tuned, and compressed models.
- You need per-example prediction traces (`predictions.jsonl`) to distinguish genuine reasoning failures from formatting regressions (`#### <number>`).

**Tradeoff:** Persisting traces and computing confidence intervals adds a small reporting step, but prevents chasing noise on small evaluation slices.

## 2. Math & Algorithm

**1. Token-weighted causal-LM perplexity:** Across $M$ batches with next-token log-probabilities $\log p_\theta(x_{t+1} \mid x_{\le t})$ and non-masked target indicator $\mathbb{I}[y_t \ne -100]$:

$$\mathcal{L}_{\text{tok}} = \frac{\sum_{i, t} \mathbb{I}[y_{i,t} \ne -100] \cdot (-\log p_\theta(y_{i,t} \mid x_{i,<t}))}{\sum_{i, t} \mathbb{I}[y_{i,t} \ne -100]}, \qquad \text{PPL} = \exp(\mathcal{L}_{\text{tok}})$$

Weighting by token count rather than averaging per-batch losses prevents short answers from dominating the score.

**2. Wilson 95% confidence interval for exact-match accuracy:** Given $k$ exact matches out of $n$ questions ($\hat{p} = k / n$, $z = 1.96$):

$$\text{CI}_{95\%} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + GSM8K)"]
    B --> C["run.py (offline deterministic eval)"]
    C --> D["predictions.jsonl + eval_summary.json"]
    D --> E["evaluate.py (audit + error breakdown)"]
    E --> F["JSON Manifest (results/evaluation-harness)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~70 lines of pure PyTorch) proves two critical evaluation invariants:

1. **Exact token-weighted NLL vs. batch-average bias:** Matches `F.cross_entropy(..., ignore_index=-100)` to `< 1e-6`, then constructs one short high-loss sequence and one long low-loss sequence to show how unweighted batch averaging inflates perplexity dramatically.
2. **Wilson 95% CI width shrinkage:** Compares `n=32` vs. `n=256` at `28.1%` accuracy to show how sample size narrows uncertainty bounds before trusting small benchmark deltas.

```bash
uv run python mechanism.py
```

Expected output:

```text
Token-weighted loss=1.1886 (ppl=3.28) vs naive batch-avg=2.9725 (ppl=19.54)
Wilson 95% CI @ 28.1%: n=32 -> [0.156, 0.454] (width=0.298) | n=256 -> [0.230, 0.339] (width=0.110)
Glass-box evaluation harness check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/supporting/evaluation-harness/`:

```bash
# 1. Glass-box evaluation math check
uv run python mechanism.py

# 2. Online asset download to shared cache (reuses Qwen2.5-0.5B + GSM8K if cached)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline evaluation + audit (base model, smoke tier)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml

# Optional: score any saved PEFT LoRA adapter or full checkpoint under the exact same harness
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml \
  --adapter ~/model-protocols-data/artifacts/lora-finetuning/lab
```

See [configs/production.md](configs/production.md) for multi-GPU batched evaluation suites and paired significance testing.

## 6. Expected Results

| Tier | Hardware Measured | PPL Samples / Gen Samples | Eval Loss / PPL | Exact Match (95% CI) | Latency p50 / p95 | Decode tok/s | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | RTX A2000 8GB GPU (`bf16`) | `8 / 2` | `0.9912` / `2.69` | `0.0%` `[0.0%, 65.8%]` | `564 / 628 ms` | `80.6 tok/s` | `1,402 MB` |
| **Lab** | RTX A2000 8GB GPU (`bf16`) | `128 / 32` | `0.7874` / `2.20` | `25.0%` `[13.3%, 42.1%]` | `2,289 / 2,388 ms` | `82.3 tok/s` | `3,579 MB` |
| **Benchmark** | RTX A2000 8GB GPU (`bf16`) | `256 / 100` | `0.7724` / `2.16` | `30.0%` `[21.9%, 39.6%]` | `3,068 / 3,695 ms` | `77.0 tok/s` | `3,595 MB` |

## 7. Failure Modes

- **Averaging batch losses instead of weighting by supervised tokens:** Variable-length sequences with prompt masking (`-100`) have wildly different numbers of answer tokens per batch; naive mean-of-batch-losses silently skews perplexity. *Fix:* accumulate `loss * valid_tokens` and divide by total `valid_tokens`.
- **Evaluating with `do_sample=True` or unpinned seeds:** Non-deterministic sampling adds run-to-run variance that masks real model deltas. *Fix:* default to greedy decoding (`do_sample=False`) for reproducible baselines.
- **Ignoring formatting vs. reasoning errors:** A model that solves the arithmetic correctly but omits `####` can drop 20+ points on strict regex parsers. *Fix:* audit `hash_format_rate`, `wrong_number_count`, and `no_number_count` from `predictions.jsonl`.
- **Comparing checkpoints with mismatched sample counts or prompt templates:** Even a single newline change shifts zero-shot accuracy. *Fix:* run `scripts/compare_results.py` to catch mismatched model/dataset/tier provenance.

## 8. Exercises

1. **Score a LoRA adapter vs. Base:** Run `run.py --config configs/lab.yaml` on the base model and again with `--adapter ~/model-protocols-data/artifacts/lora-finetuning/lab`, then inspect `predictions.jsonl` side by side to count how many questions flipped from wrong to right (and right to wrong!).

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Even when net exact match improves by only +1–3 questions on `n=32`, per-example diffs almost always reveal *both* newly solved problems (often fixed formatting or clearer step-by-step arithmetic) and regressions on questions the base model previously solved.
   </details>

2. **Audit `hash_format_rate`:** Compare `hash_format_rate` on base `Qwen2.5-0.5B` vs. LoRA-adapted `Qwen2.5-0.5B` to separate format learning from arithmetic improvement.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Base `Qwen2.5-0.5B` emits GSM8K's `#### <number>` format on only `~3%` of benchmark test questions (relying on fallback number extraction), whereas LoRA/SFT drives `hash_format_rate` close to `80–100%`.
   </details>

3. **Break token weighting:** In `mechanism.py`, compare token-weighted vs. unweighted batch perplexity as the ratio of sequence lengths varies from `1:1` to `1:20`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   At `1:1` equal lengths, batch-averaged loss and token-weighted loss are identical. As length skew grows to `1:20`, a single short high-loss batch can inflate naive batch-averaged perplexity by >5× while true token-weighted perplexity stays stable.
   </details>
