# Knowledge Distillation

> **Category:** Creation / Modification
> **Teacher -> Student:** `Qwen/Qwen2.5-1.5B@8faed761d4` -> `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~990 MB (`smoke`) / ~4.1 GB (`lab`/`benchmark`, includes `1.5B` teacher) · **Prerequisites:** [LoRA Fine-Tuning](../../modification/lora-finetuning/README.md)

## 1. Motivation

Hard ground-truth labels tell a small student model only the *single* next token that occurred in the dataset, hiding how plausible alternative reasoning tokens were. **Knowledge Distillation (KD)** transfers a larger teacher's probability distribution ("dark knowledge") from `Qwen2.5-1.5B` into `Qwen2.5-0.5B` so the smaller student learns smoother, richer token distributions at 3× lower inference cost.

Choose Knowledge Distillation when:

- You have a stronger teacher sharing the same tokenizer (`Qwen2.5-1.5B`) and want a faster edge student (`Qwen2.5-0.5B`) that closes the quality gap.
- You want to stay inside an 8GB VRAM budget by caching sparse top-$K$ teacher logits offline before training the student.

**Tradeoff:** Requires a single upfront teacher extraction pass and shared tokenizer for logit KD, but yields better calibrated student distributions than pure hard-label training.

## 2. Math & Algorithm

Given teacher logits $z_T$, student logits $z_S$, ground-truth token $y$, temperature $T > 1$, and blend weight $\alpha \in [0, 1]$, Hinton distillation combines hard cross-entropy with temperature-scaled forward KL divergence:

$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}(z_S, y) + \alpha \, T^2 \, \operatorname{KL}\!\left(\operatorname{softmax}\!\left(\frac{z_T^{(K)}}{T}\right) \;\Big\|\; \operatorname{softmax}\!\left(\frac{z_S^{(K)}}{T}\right)\right)$$

- **Why multiply KL by $T^2$?** Scaling logits by $1/T$ shrinks gradients by $1/T^2$; multiplying back by $T^2$ keeps soft-target and hard-target gradient magnitudes balanced across temperature sweeps.
- **Why top-$K$ sparse caching ($K=64$)?** Full `151,936`-vocab `fp16` logits cost `304 KB/token`, whereas top-64 (`int32` indices + `fp16` logits) cost just `384 B/token` (~790× smaller!) and allow freeing the 1.5B teacher from VRAM completely before loading the 0.5B student.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-1.5B + 0.5B + GSM8K)"]
    B --> C["run.py Stage 1 — Extract Top-K Teacher Logits"]
    C --> D["teacher_topk.pt (~3–6 MB, free teacher VRAM)"]
    D --> E["run.py Stage 2 — Student KL + CE Distillation"]
    E --> F["evaluate.py (Teacher vs. Base vs. Distilled)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~75 lines of pure PyTorch) trains a 3-layer Teacher MLP on a synthetic 12-class nonlinear task, then trains two identical compact 1-layer Student MLPs from the exact same initialization:

1. **CE-only student:** Trained solely on hard labels $y$.
2. **KD student:** Trained with `distillation_loss(..., temperature=3.0, alpha=0.7)`.

It verifies that the distilled student achieves strictly lower validation KL divergence to the teacher distribution while matching or beating hard-label accuracy.

```bash
uv run python mechanism.py
```

Expected output:

```text
Teacher (20,744 params): val_acc=0.867
Student CE-only (800 params): val_acc=0.787 | KL(teacher||student)=1.1920
Student KD      (800 params): val_acc=0.791 | KL(teacher||student)=0.4289
Glass-box knowledge distillation check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/creation/knowledge-distillation/`:

```bash
# 1. Glass-box pure-PyTorch Hinton KD check
uv run python mechanism.py

# 2. Online asset download (smoke reuses 0.5B for fast CI; lab/benchmark fetch Qwen2.5-1.5B teacher)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline two-stage distillation and evaluation
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml

# Run real 1.5B -> 0.5B teacher-student distillation on an 8GB GPU
uv run python prepare.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python run.py --config configs/lab.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/lab.yaml
```

See [configs/production.md](configs/production.md) for frontier-to-edge logit caching math and Forward vs. Reverse KL tradeoffs.

## 6. Expected Results

| Tier | Teacher -> Student | Hardware Measured | Teacher PPL | Student PPL (Base -> KD) | Exact Match (Base -> KD) | Total Wall Time | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | `0.5B -> 0.5B` (self-KD) | RTX A2000 8GB GPU (`bf16`) | `2.69` | `2.69 -> 2.54` (`-0.058` loss) | `0.0% -> 0.0%` (n=1) | `1.40s` | `1,914 MB` |
| **Lab** | `1.5B -> 0.5B` | RTX A2000 8GB GPU (`bf16`) | `2.03` | `2.20 -> 1.76` (`-0.220` loss) | **`25.0% -> 34.4%`** (n=32)* | `140.5s` | `3,226 MB` |
| **Benchmark** | `1.5B -> 0.5B` | RTX A2000 8GB GPU (`bf16`) | `2.00` | `2.16 -> 1.69` (`-0.250` loss) | **`30.0% -> 32.0%`** (n=100) | `779.1s` | `3,253 MB` |

*\*Compare directly with Pilot 2 (`lora-finetuning` `lab`): using the identical `r=16` (`8.28 MB`) adapter, 512 train samples, and 2 epochs, distilling soft top-64 logits from `Qwen2.5-1.5B` lifts GSM8K exact match from `28.1%` (CE-only LoRA) to **`34.4%`** while staying at `3.2 GB` peak VRAM.*

## 7. Failure Modes

- **Loading teacher and student in VRAM simultaneously on 8GB:** `1.5B` (`3.1 GB`) + `0.5B` + activations + `151,936`-vocab `fp32` logits easily exceeds 8GB VRAM. *Fix:* extract sparse top-$K$ teacher logits once, delete the teacher, and clear CUDA cache before Stage 2.
- **Omitting the $T^2$ multiplier on KL loss:** As $T$ increases, soft-target gradients vanish as $1/T^2$, silently turning distillation back into plain hard-label CE. *Fix:* always scale `kl_div` by `temperature ** 2`.
- **Distilling across mismatched tokenizers:** Token-level KL requires identical vocabulary IDs between teacher and student. *Fix:* stay within one model family (`Qwen2.5-1.5B -> 0.5B`) or switch to sequence-level synthetic data generation.
- **Setting `alpha = 1.0` with a flawed teacher:** Pure KL without hard-label supervision copies teacher errors blindly. *Fix:* blend `alpha = 0.5` with ground-truth cross-entropy.

## 8. Exercises

1. **KD vs. pure LoRA SFT comparison:** Run `scripts/compare_results.py` on `lora-finetuning/lab.json` (`alpha=0`) vs. `knowledge-distillation/lab.json` (`alpha=0.5`, `1.5B -> 0.5B`) to measure the exact gain from teacher dark knowledge at identical student rank and compute.

    <details>
    <summary><strong>Hint &amp; Expected Outcome</strong></summary>

    Command from repo root: `python3 scripts/compare_results.py ~/model-protocols-data/results/lora-finetuning/lab.json ~/model-protocols-data/results/knowledge-distillation/lab.json`. Expect similar held-out perplexity (`~1.70–1.76`) with stronger greedy GSM8K exact match from KD (`34.4%` vs. `28.1%` on our reference RTX A2000 runs) because soft teacher probabilities penalize plausible-but-wrong arithmetic steps less harshly than one-hot targets.

    </details>

2. **Temperature sweep ($T \in \{1.0, 2.0, 4.0\}$):** Sweep `kd_temperature` in `configs/lab.yaml` and check how softer teacher distributions affect held-out GSM8K perplexity and exact match.

    <details>
    <summary><strong>Hint &amp; Expected Outcome</strong></summary>

    At $T=1.0$, the teacher's distribution is sharp and behaves almost like hard labels; at $T=2.0$, top-64 runner-up probabilities carry rich dark knowledge; at $T \ge 4.0$, probabilities flatten too uniformly and hard-token accuracy begins to soften.

    </details>

3. **Top-$K$ truncation sensitivity:** Vary `top_k_logits` across `{8, 64, 256}` in `configs/lab.yaml` and compare `teacher_topk_cache_mb` against `adapted_perplexity`.

    <details>
    <summary><strong>Hint &amp; Expected Outcome</strong></summary>

    Cache size scales linearly with $K$ (`~3 MB` at $K=8$, `~24.5 MB` at $K=64$, `~98 MB` at $K=256$), while `adapted_perplexity` typically saturates by $K=64$ because >99% of probability mass in `Qwen2.5-1.5B` sits inside the top 64 tokens.

    </details>
