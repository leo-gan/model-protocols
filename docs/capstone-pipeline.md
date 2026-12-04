# End-to-End Capstone Pipeline

Each protocol in this repository runs standalone so you can study its math and code in isolation. In real ML systems, however, protocols **compose** sequentially — every stage produces an auditable artifact and JSON manifest under `MODEL_PROTOCOLS_HOME` that feeds the next stage.

This capstone walkthrough chains five existing protocols on the shared `Qwen/Qwen2.5-0.5B` + `openai/gsm8k` lineage with **zero custom glue frameworks**:

```mermaid
flowchart TD
    S1["Stage 1: Dataset Curation (P11) — Audit & Decontaminate GSM8K"] --> S2["Stage 2: Evaluation Harness (P4) — Pin Base Model Metrics"]
    S2 --> S3["Stage 3: Adaptation (P2 LoRA / P5 Full SFT / P6 QLoRA)"]
    S3 --> S4["Stage 4: Evaluation Harness (P4) — Score Adapted Artifact (--adapter / --checkpoint)"]
    S4 --> S5["Stage 5: Compression (P3 PTQ / P9 Pruning) + compare_results.py"]
```

## Stage 1 — Audit & Decontaminate the Training Data (Protocol 11)

Before spending GPU time fine-tuning, inspect the full GSM8K training split for exact/near duplicates and test-set 8-gram contamination:

```bash
cd protocols/supporting/dataset-curation
uv run python prepare.py --config configs/benchmark.yaml
HF_HUB_OFFLINE=1 uv run python run.py --config configs/benchmark.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/benchmark.yaml
```

**Checkpoint:** Confirm `post_audit_violations = 0` and `planted_needle_catch_rate = 1.0` (`7,473 -> 7,378` retained rows, removing `1` near-duplicate and `94` test 8-gram overlaps).

## Stage 2 — Pin Your Pre-Training Baseline (Protocol 4)

Record the exact baseline token-weighted perplexity, Wilson 95% exact-match CI, and decode latency of `Qwen/Qwen2.5-0.5B`:

```bash
cd ../../supporting/evaluation-harness
uv run python prepare.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/lab.yaml
```

**Checkpoint:** Inspect `~/model-protocols-data/artifacts/evaluation-harness/lab/predictions.jsonl` to see *why* the base model misses math problems (formatting errors vs. arithmetic errors).

## Stage 3 — Run Adaptation on the Same Pinned Lineage (Protocol 2, 5, or 6)

Pick one adaptation protocol — for example, **LoRA Fine-Tuning** (fast, `~8–34 MB` adapter) or **Full Fine-Tuning** (`100%` params via `Adafactor`):

```bash
# Option A: LoRA adapter (~2.7 GB VRAM)
cd ../../modification/lora-finetuning
uv run python prepare.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/lab.yaml

# Option B: Full SFT checkpoint (~5.4 GB VRAM)
cd ../../modification/full-finetuning
uv run python prepare.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/lab.yaml
```

## Stage 4 — Independently Score Your Adapted Artifact with the Evaluation Harness

Never rely solely on a training script's own evaluation loop. Point the independent **Evaluation Harness** directly at your saved LoRA adapter (or full checkpoint):

```bash
cd ../../supporting/evaluation-harness

# Score the LoRA adapter from Stage 3 (Option A):
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml \
  --adapter "$HOME/model-protocols-data/artifacts/lora-finetuning/lab"
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/lab.yaml

# Or score the Full SFT checkpoint from Stage 3 (Option B):
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml \
  --checkpoint "$HOME/model-protocols-data/artifacts/full-finetuning/lab"
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/lab.yaml
```

## Stage 5 — Measure Compression Tradeoffs & Diff Manifests

Run **Post-Training Quantization** (`INT4`, `1.55×` smaller) or **Structured Weight Pruning** (`-12.7%` params) and diff your local manifests side-by-side — or compare your run directly against the committed RTX A2000 reference manifests:

```bash
cd ../../..  # repo root

# Compare two local protocols on the same lineage:
python3 scripts/compare_results.py \
  ~/model-protocols-data/results/lora-finetuning/lab.json \
  ~/model-protocols-data/results/full-finetuning/lab.json

# Compare your local run against the official reference manifest:
python3 scripts/compare_results.py \
  docs/reference-manifests/lora-finetuning.json \
  ~/model-protocols-data/results/lora-finetuning/lab.json
```

If two manifests ever disagree on `model_revision` or `dataset_revision`, `compare_results.py` prints an explicit warning so apples-to-oranges comparisons never slip into reports.

## Extension Challenges

1. **Curated vs. Raw Training Ablation:** Point `lora-finetuning/run.py` at `~/model-protocols-data/artifacts/dataset-curation/benchmark/curated.jsonl` instead of raw GSM8K train and measure whether removing the `94` test 8-gram overlaps changes held-out perplexity or exact match.
2. **Merge Two Local Specialists:** Train a GSM8K Full SFT checkpoint (Protocol 5) and merge it with `Qwen/Qwen2.5-0.5B-Instruct` using `model-merging` (Protocol 10, SLERP or TIES) to combine math accuracy with general instruction following.
3. **Full Pareto Sweep:** Generate your own comparison matrix and Pareto charts directly from your local results directory:
   ```bash
   python3 scripts/generate_comparison_matrix.py --manifests-dir ~/model-protocols-data/results
   ```
