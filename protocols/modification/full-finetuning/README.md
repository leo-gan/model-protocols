# Full Fine-Tuning (SFT)

> **Category:** Modification
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~995 MB (reused across all Qwen2.5-0.5B protocols) · **Prerequisites:** [LoRA Fine-Tuning](../lora-finetuning/README.md)

## 1. Motivation

Full Supervised Fine-Tuning (**Full SFT**) updates 100% of a pretrained language model's parameters (`494M` on `Qwen2.5-0.5B`) on task demonstrations. It establishes the **upper-bound adaptation capacity and VRAM/storage baseline** against parameter-efficient protocols like LoRA and QLoRA on the exact same model and dataset.

Choose Full SFT when:

- The target domain or reasoning style requires broad representation shifts across embeddings, attention, and MLP blocks that low-rank adapters struggle to match.
- You have sufficient VRAM (via sharding or memory-efficient optimizers like `Adafactor`) and storage for full checkpoints (`~942 MB` per run vs. `~8 MB` for LoRA).

**Tradeoff:** Maximum representational flexibility at the cost of much higher optimizer VRAM, full-weight checkpoint storage, and greater risk of catastrophic forgetting.

## 2. Math & Algorithm

Given prompt tokens $x$ and target answer tokens $y = (y_1, \dots, y_T)$, Full SFT updates every parameter $\theta$ to minimize prompt-masked causal cross-entropy:

$$\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t})$$

To fit `494M` parameters inside an **8GB VRAM** budget without `bf16` update underflow, we keep `fp32` master weights (`1.98 GB`), run forward/backward under `bf16` autocast + activation checkpointing, and replace AdamW's $8P$-byte $(m_t, v_t)$ states (`3.95 GB`) with **Adafactor's** factored rank-1 second moment ($R_t \in \mathbb{R}^{d_{\text{out}}}, C_t \in \mathbb{R}^{d_{\text{in}}}$):

$$\hat{V}_t = \frac{R_t C_t^\top}{\mathbf{1}^\top R_t}, \qquad \alpha_t = \max(\epsilon_2, \operatorname{RMS}(\theta_{t-1})) \min\!\left(\gamma, \frac{1}{\sqrt{t}}\right)$$

This cuts optimizer state memory by >98% while retaining `fp32` weight accumulation.

**Key hyperparameters:**

- `lr`: Effective Adafactor step scales by $\operatorname{RMS}(\theta) \approx 0.03$, so `lr=1e-3` produces a classic `~3e-5` Full-SFT effective step size.
- `gradient_checkpointing`: Recomputes activations on backward so `fp32` weights + gradients + activations stay safely under 8GB VRAM.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + GSM8K)"]
    B --> C["run.py (offline fp32+bf16 Adafactor SFT)"]
    C --> D["Full Checkpoint (artifacts/full-finetuning)"]
    D --> E["evaluate.py (offline Base vs. Full-SFT)"]
    E --> F["JSON Manifest (results/full-finetuning)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~70 lines of pure PyTorch) proves two critical engineering properties of 8GB Full SFT:

1. **Optimizer state compression:** Measures exact allocated state bytes for `AdamW` ($2\times$ param bytes for `m` and `v`) vs. `Adafactor` (<5% of AdamW's state) while matching full-parameter convergence.
2. **Pure `bf16` update underflow vs. `fp32` master weights:** Runs 100 small gradient steps (`1e-5`, below `bf16`'s ULP around `1.0`) to show pure `bf16` weights freeze at `0.000000` movement while `fp32` master weights accumulate smoothly.

```bash
uv run python mechanism.py
```

Expected output:

```text
Param bytes: 1,048,576 | AdamW state: 2,097,160 (2.0x) | Adafactor state: 6,152 (0.29% of AdamW)
Full SFT MSE loss: init=2.6530 -> AdamW=0.2219, Adafactor=0.3295
100 small steps (1e-5): pure bf16 delta=0.000000 (stalled!) vs fp32 master delta=0.001001
Glass-box full SFT check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/full-finetuning/`:

```bash
# 1. Glass-box optimizer memory & bf16 underflow check
uv run python mechanism.py

# 2. Online asset download to shared cache (reuses Qwen2.5-0.5B + GSM8K if cached)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline Full SFT and base-vs-SFT evaluation (smoke tier, < 2 min)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

Compare Full SFT directly against LoRA on the identical `lab` or `benchmark` split using `scripts/compare_results.py`. See [configs/production.md](configs/production.md) for multi-GPU FSDP2/ZeRO-3 scaling notes.

## 6. Expected Results

| Tier | Hardware Measured | Trainable Params / Disk | Base Loss / PPL | Full-SFT Loss / PPL | Exact Match (Base -> SFT) | Train Wall Time | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | RTX A2000 8GB GPU (`fp32+bf16`) | `494M (100%, 942.3 MB)` | `0.9912` / `2.69` | `0.8533` / `2.35` | `0.0% -> 0.0%` (n=2) | `1.64s` | `5,724 MB` |
| **Lab** | RTX A2000 8GB GPU (`fp32+bf16`) | `494M (100%, 942.3 MB)` | `0.7866` / `2.20` | `0.5701` / `1.77` | `25.0% -> 37.5%` (n=32) | `234.5s` | `5,423 MB` |
| **Benchmark** | 8GB GPU (`2,048` samples, 2 epochs) | `494M (100%, 942.3 MB)` | `0.7724` / `2.16` | Run `configs/benchmark.yaml` (~25 min) | TBD | TBD | `~5.4 GB` |

## 7. Failure Modes

- **Using standard `fp32` AdamW on an 8GB GPU:** `494M` params × 16 bytes = `7.9 GB` static state alone, causing instant CUDA OOM before activations. *Fix:* use `Adafactor`, 8-bit AdamW, or switch to LoRA/QLoRA.
- **Training weights purely in `bf16` with tiny SFT learning rates (`1e-5`):** Parameter updates round back to the same `bf16` representable value and training stalls. *Fix:* keep `fp32` master weights with `bf16` autocast (or stochastic rounding).
- **Over-aggressive learning rate or too many epochs:** Moving 100% of weights with LoRA-sized step sizes destroys pretrained fluency and spikes held-out perplexity. *Fix:* keep effective step size near `1e-5..3e-5` with gradient clipping (`1.0`) and 1–2 epochs.
- **Disk exhaustion from saving multiple checkpoints:** Each Full-SFT save writes `~942 MB` (`~110×` larger than a `lab` LoRA adapter). *Fix:* persist only the final/best checkpoint in `bf16` outside Git under `MODEL_PROTOCOLS_HOME`.

## 8. Exercises

1. **Full SFT vs. LoRA apples-to-apples comparison:** Run `python3 scripts/compare_results.py ~/model-protocols-data/results/lora-finetuning/lab.json ~/model-protocols-data/results/full-finetuning/lab.json` and contrast `train_peak_vram_mb`, `adapter_size_mb` vs. `artifact_size_mb`, `loss_delta`, and `adapted_exact_match`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Full SFT uses ~`2.1×` more VRAM (`5,423 MB` vs. `2,587 MB`) and ~`114×` more disk (`942 MB` vs. `8.3 MB`), but on our reference `lab` split lifted greedy GSM8K exact match higher (`37.5%` vs. `28.1%`) by updating all `494M` parameters.
   </details>

2. **Trigger `bf16` underflow:** In `mechanism.py`, sweep `tiny_lr` across `{1e-2, 1e-3, 1e-4}` to find the exact precision cliff where pure `bf16` stops updating.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   `bfloat16` has only 7 mantissa bits ($\text{ULP} \approx 2^{-7} = 0.0078125$ near `1.0`). Half-ULP rounding freezes updates once $|\eta \cdot g| < 0.0039$, so `1e-2` moves weights cleanly while `1e-3` and `1e-4` stall at `0.000000` without `fp32` master weights.
   </details>

3. **Inspect catastrophic forgetting:** Score the saved Full-SFT checkpoint with `protocols/supporting/evaluation-harness/run.py --checkpoint ~/model-protocols-data/artifacts/full-finetuning/lab` and inspect `predictions.jsonl` for format vs. arithmetic errors.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Compare `hash_format_rate` and `wrong_number_count` against the base model's `evaluation-harness` run: Full SFT drives `hash_format_rate` sharply upward (learning GSM8K's `#### <answer>` template), while remaining misses are mostly multi-step arithmetic carry errors.
   </details>
