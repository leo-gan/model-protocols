# Model Protocols

A code-first, locally reproducible engineering course covering model creation, post-training adaptation, and model transformation protocols.

Every protocol is self-contained, uses isolated `uv` dependencies, runs offline after a single pinned asset download, and pairs a minimal pure-PyTorch "glass-box" implementation (`mechanism.py`) with an idiomatic library implementation (`run.py`).

## Core Principles

- **Dual-track pedagogy:** Read the math directly in `mechanism.py` (50–100 lines of pure PyTorch), then run the idiomatic workflow in `run.py`.
- **Unified model lineage:** All LLM modification protocols reuse pinned Apache-2.0 `Qwen/Qwen2.5` checkpoints on the same MIT-licensed benchmark dataset (`openai/gsm8k`) for apples-to-apples comparisons.
- **8GB VRAM baseline:** Every `lab` and `benchmark` run is calibrated for an 8GB GPU; every `smoke` run completes in under 2 minutes on CPU or GPU.
- **Strict isolation & clean Git:** Each protocol manages its own `pyproject.toml` and `uv.lock`. All downloaded weights, datasets, checkpoints, and run manifests live outside the repository under `MODEL_PROTOCOLS_HOME` (default: `~/model-protocols-data`).
- **Offline execution:** `prepare.py` fetches pinned revisions into the shared cache; `run.py` and `evaluate.py` run strictly offline (`HF_HUB_OFFLINE=1`).

## Quickstart

1. Install [`uv`](https://docs.astral.sh/uv/) and run the Day-1 environment preflight check (see [Reference Environment](docs/reference-environment.md)):

   ```bash
   python3 scripts/check_env.py
   ```
2. Optionally set an external data directory (defaults to `~/model-protocols-data`):

   ```bash
   export MODEL_PROTOCOLS_HOME="$HOME/model-protocols-data"
   ```

3. Enter any protocol directory and run the glass-box mechanism followed by the `smoke` tier:

   ```bash
   cd protocols/creation/supervised-training
   uv run python mechanism.py
   uv run python prepare.py --config configs/smoke.yaml
   HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
   HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
   ```

## Execution Tiers

| Tier | Runtime Budget | Hardware Target | Purpose | Persisted Locally? |
| --- | --- | --- | --- | --- |
| **Smoke** | < 2 min | CPU or 8GB GPU | Verify pipeline, tensor shapes, and loss movement (CI) | No (overwritable scratch) |
| **Lab** | 5–10 min | 8GB GPU | Primary learning run with visible metric change | Optional |
| **Benchmark** | 20–30 min | 8GB GPU | Reproducible run on shared lineage for cross-protocol comparison | Yes (artifact + JSON manifest) |
| **Production Ref** | Documented only | Multi-GPU / Cloud | Real-world hyperparameters, memory math, and scaling notes | No |

## Data Directory Convention (`MODEL_PROTOCOLS_HOME`)

Git stores only code, configs, lockfiles, tests, and documentation. External data lives under `${MODEL_PROTOCOLS_HOME:-$HOME/model-protocols-data}`:

```text
~/model-protocols-data/
├── cache/       # Shared Hugging Face models and datasets (downloaded once)
├── artifacts/   # Trained checkpoints, LoRA adapters, quantized weights
└── results/     # Flat JSON run manifests (metrics, VRAM, runtime, versions)
```

## Curriculum Index

### Creation
- [Supervised Training](protocols/creation/supervised-training/README.md) — Raw PyTorch loop vs. structured CNN training on Fashion-MNIST
- [Knowledge Distillation](protocols/creation/knowledge-distillation/README.md) — Pure-PyTorch Hinton KL distillation vs. `Qwen2.5-1.5B -> 0.5B` top-$K$ logit transfer
- [Causal LM Pretraining](protocols/creation/causal-lm-pretraining/README.md) — Pure-PyTorch RoPE + causal mask vs. from-scratch Byte-Level BPE + RMSNorm/RoPE/SwiGLU LM pretraining

### Modification
- [LoRA Fine-Tuning](protocols/modification/lora-finetuning/README.md) — Pure-PyTorch `LoRALinear` vs. PEFT adaptation on `Qwen2.5-0.5B`
- [Post-Training Quantization](protocols/modification/post-training-quantization/README.md) — Pure-PyTorch absmax INT8/INT4 vs. `torchao` PTQ on `Qwen2.5-0.5B`
- [Full Fine-Tuning (SFT)](protocols/modification/full-finetuning/README.md) — Optimizer-state math & `bf16` underflow vs. 100%-parameter `Adafactor` SFT on `Qwen2.5-0.5B`
- [QLoRA Fine-Tuning](protocols/modification/qlora-finetuning/README.md) — Pure-PyTorch NF4 + double quantization vs. `bitsandbytes` 4-bit NF4 PEFT on `Qwen2.5-0.5B`
- [Direct Preference Optimization (DPO)](protocols/modification/dpo-alignment/README.md) — Pure-PyTorch DPO objective vs. LoRA-shared-reference preference alignment on `Qwen2.5-0.5B`
- [Weight Pruning](protocols/modification/weight-pruning/README.md) — Pure-PyTorch Magnitude/Wanda/Structured pruning vs. unstructured Wanda & SwiGLU MLP neuron slicing on `Qwen2.5-0.5B`
- [Model Merging](protocols/modification/model-merging/README.md) — Pure-PyTorch SLERP/TIES/DARE vs. zero-training checkpoint merging across `Qwen2.5-0.5B` specialists

### Supporting
- [Evaluation Harness](protocols/supporting/evaluation-harness/README.md) — Token-weighted perplexity, Wilson 95% CI, exact-match traces, and latency profiling on `Qwen2.5-0.5B`
- [Dataset Curation & Filtering](protocols/supporting/dataset-curation/README.md) — Pure-PyTorch MinHash + $n$-gram index vs. exact/MinHashLSH dedup, decontamination, and planted-needle auditing on GSM8K

## Scripts & Manifest Comparison

```bash
# Run every protocol end-to-end in smoke mode and assert a clean Git tree
./scripts/run_smoke_tests.sh

# Compare two local JSON run manifests (warns if model/dataset revisions differ)
python3 scripts/compare_results.py \
  ~/model-protocols-data/results/lora-finetuning/benchmark.json \
  ~/model-protocols-data/results/post-training-quantization/benchmark.json
```

## Reference Docs & Course Site

- [Learning Path & Protocol Decision Guide](docs/learning-path.md) — 4-track study order and engineering protocol selector
- [Cross-Protocol Comparison Matrix](docs/comparison-matrix.md) — Pareto charts & tables generated from verified 8GB GPU manifests in `docs/reference-manifests/`
- [End-to-End Capstone Pipeline](docs/capstone-pipeline.md) — Composing curation, baseline eval, adaptation, and compression
- [Concepts, Lineage & Reading Guide](docs/reading-guide.md) — Concise engineering genealogy and curated primary papers/docs per protocol
- [Reference Environment](docs/reference-environment.md)
- [Pinned Assets & Model Lineage](docs/assets-and-lineage.md)
- [Standard Protocol README Template](docs/protocol-template.md)

Build or preview the full **MkDocs Material** course site locally:

```bash
python3 scripts/prepare_mkdocs.py
uv run --project docs --frozen mkdocs serve
```
