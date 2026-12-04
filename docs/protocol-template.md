# Protocol Session README Template

Every protocol directory under `protocols/<category>/<protocol-name>/README.md` must follow this exact eight-section structure.

```markdown
# <Protocol Name>

> **Category:** Creation | Modification | Supporting
> **Base Model / Dataset:** `<repo>@<short-sha>` (`<License>`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)

## 1. Motivation
What engineering problem this protocol solves, when to choose it over adjacent protocols, and what tradeoff it makes (quality, memory, latency, compute).

## 2. Math & Algorithm
Concise mathematical formulation of the core objective, parameter update, or transformation, plus key hyperparameters and their intuition.

## 3. Workflow
```mermaid
flowchart LR
    A["prepare.py (online)"] --> B["Shared Cache (MODEL_PROTOCOLS_HOME/cache)"]
    B --> C["run.py (offline)"]
    C --> D["Artifacts (MODEL_PROTOCOLS_HOME/artifacts)"]
    D --> E["evaluate.py (offline)"]
    E --> F["Manifest (MODEL_PROTOCOLS_HOME/results)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)
Explain what `mechanism.py` implements in ~50–100 lines of pure PyTorch and what invariant its output proves when executed via `uv run python mechanism.py`.

## 5. Running the Tiers
Exact `uv run` commands for `mechanism.py`, `prepare.py`, offline `run.py`, and offline `evaluate.py` across `smoke`, `lab`, and `benchmark`, plus a link to `configs/production.md`.

## 6. Expected Results
Table of observed reference metrics (loss, task score/perplexity, runtime, peak VRAM/RAM, artifact size) for `smoke`, `lab`, and `benchmark`, explicitly noting the hardware each row was measured on.

## 7. Failure Modes
Concrete ways this protocol breaks in practice (e.g., wrong learning rate, uncalibrated quantization, OOM, data leakage), how to diagnose each symptom, and how to fix it.

## 8. Exercises
Two to three concrete hands-on engineering experiments a learner can run by editing configs or `mechanism.py` and comparing manifests.
```
