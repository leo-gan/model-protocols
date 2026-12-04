# Reference Environment

All protocols in this course are designed and calibrated against a single local workstation baseline so learners know what hardware and tooling to expect.

## Hardware Baseline

| Component | Baseline Target | Notes |
| --- | --- | --- |
| **OS** | Ubuntu 22.04+ / Linux x86_64 | macOS / WSL2 work for CPU Smoke runs; CUDA tiers assume Linux NVIDIA drivers |
| **GPU** | 1× NVIDIA GPU with **8GB VRAM** | E.g., RTX A2000 8GB, RTX 3060/3070 8GB, RTX 4060 8GB |
| **CPU** | 8+ cores x86_64 | Sufficient for all `smoke` configs without a GPU |
| **RAM** | 16–32 GB system memory | 16 GB minimum; 32 GB recommended when quantizing or comparing models |
| **Disk** | 25+ GB free outside the repo | Stored under `MODEL_PROTOCOLS_HOME` (default `~/model-protocols-data`) |

## Software Baseline

| Tool | Target Version | Notes |
| --- | --- | --- |
| **Python** | `3.12` | Managed automatically per protocol by `uv` |
| **Package Manager** | `uv` >= 0.6 | Each protocol has its own `pyproject.toml` and `uv.lock` |
| **CUDA Runtime** | CUDA 12.x | Pulled via standard PyTorch Linux wheels; CPU fallback works for `smoke` |
| **Git** | 2.34+ | Tracks code, configs, lockfiles, and docs only |

## External Storage (`MODEL_PROTOCOLS_HOME`)

Never store downloaded weights, datasets, checkpoints, or run outputs inside the Git repository. Every protocol script reads `MODEL_PROTOCOLS_HOME` and falls back to `~/model-protocols-data`:

```text
${MODEL_PROTOCOLS_HOME:-$HOME/model-protocols-data}/
├── cache/
│   └── huggingface/        # HF_HOME shared across all protocols
├── artifacts/
│   └── <protocol>/<tier>/  # Saved checkpoints, adapters, quantized models
└── results/
    └── <protocol>/<tier>.json  # Flat JSON manifest of metrics and environment info
```

## Offline Verification Workflow

To verify that a protocol has zero hidden network calls during training or evaluation:

```bash
# Step 1 (online): populate shared cache with pinned revisions
uv run python prepare.py --config configs/smoke.yaml

# Step 2 (strictly offline): train/transform and evaluate
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml

# Step 3: confirm the repository remains clean
git status
```
