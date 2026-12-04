# QLoRA Fine-Tuning

> **Category:** Modification
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~995 MB (reused across all Qwen2.5-0.5B protocols) · **Prerequisites:** [LoRA Fine-Tuning](../lora-finetuning/README.md), [PTQ](../post-training-quantization/README.md)

## 1. Motivation

**QLoRA** (Quantized Low-Rank Adaptation) directly bridges Pilot 2 (`lora-finetuning`) and Pilot 3 (`post-training-quantization`). Instead of keeping frozen base weights in 16-bit floating point ($2P$ bytes), QLoRA stores frozen weights in **4-bit NormalFloat (`NF4`)** with double-quantized scales ($\approx 0.52P$ bytes), dequantizes blocks to `bf16` on-the-fly during matmuls, and trains only high-precision LoRA adapters ($A, B$) with a paged 8-bit optimizer.

Choose QLoRA when:

- The base model in `bf16` barely fits (or does not fit at all) inside your GPU's VRAM budget (e.g., fine-tuning a 7B model on 8GB VRAM, or comparing 4-bit vs. 16-bit adaptation quality on `Qwen2.5-0.5B`).
- You want nearly identical adapter quality and identical tiny disk artifacts (`~8–34 MB`) as `bf16` LoRA at substantially lower base-weight VRAM.

**Tradeoff:** Cuts base weight VRAM dramatically at the cost of ~20–40% slower training steps due to on-the-fly 4-bit -> `bf16` dequantization.

## 2. Math & Algorithm

For each frozen linear projection $W_0$, QLoRA applies **4-bit NormalFloat (NF4)** quantization per block of $B = 64$ weights, mapping normalized weights $w / s_1$ to the 16 information-theoretically optimal quantiles $q_i$ of $\mathcal{N}(0, 1)$:

$$W_{\text{NF4}} = \operatorname{quant}_{\text{NF4}}\!\left(\frac{W_0}{s_1}\right), \qquad s_{1, q} = \operatorname{quant}_{\text{8bit}}\!\left(\frac{s_1}{s_2}\right)$$

During the forward pass, QLoRA dequantizes $W_{\text{NF4}}$ back to `bf16` and adds the trainable low-rank LoRA branch:

$$h = \operatorname{dequant}_{\text{bf16}}(W_{\text{NF4}}, s_{1, q}, s_2)\, x + \frac{\alpha}{r} B A x$$

Gradients flow only through $(A, B)$ — the 4-bit NF4 base weights remain strictly frozen.

**Key hyperparameters:**

- `bnb_4bit_quant_type`: `nf4` (optimal for Gaussian pretrained weights) vs. `fp4`.
- `bnb_4bit_use_double_quant`: Quantizes the `fp32` block scales themselves to 8-bit, saving ~0.37 bits/param.
- `lora_r`, `lora_alpha`, `target_modules`: Same adapter controls as standard `bf16` LoRA.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + GSM8K)"]
    B --> C["run.py (offline 4-bit NF4 + PEFT QLoRA)"]
    C --> D["Adapter (artifacts/qlora-finetuning)"]
    D --> E["evaluate.py (offline NF4 Base vs. QLoRA)"]
    E --> F["JSON Manifest (results/qlora-finetuning)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~100 lines of pure PyTorch) builds NF4 + double quantization + `QLoRALinear` from scratch using the exact 16 Gaussian quantile levels from Dettmers et al. (2023) and proves three properties:

1. **NF4 beats uniform INT4 on Gaussian weights:** Achieves measurably lower reconstruction MSE on $\mathcal{N}(0, 0.05^2)$ weights at the exact same 4-bit budget.
2. **Double quantization compression:** Bit-packs 2 NF4 indices per byte and compresses `fp32` block scales to `uint8` + 1 super-scale, achieving ~3.8× storage reduction vs. `fp16`.
3. **Frozen NF4 + trainable LoRA convergence:** Trains only $(A, B)$ while asserting the packed NF4 buffer is unchanged bit-for-bit and MSE drops >95%.

```bash
uv run python mechanism.py
```

Expected output:

```text
Gaussian weight MSE: uniform_int4=2.92e-05 vs NF4=2.13e-05 (1.37x lower error)
Base storage: fp16=131,072 B -> NF4+double_quant=33,796 B (3.88x smaller)
QLoRA training MSE: 4.072705 -> 0.005524
Glass-box NF4 + QLoRALinear check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/qlora-finetuning/`:

```bash
# 1. Glass-box pure-PyTorch NF4 + QLoRALinear verification
uv run python mechanism.py

# 2. Online asset download to shared cache (reuses Qwen2.5-0.5B + GSM8K if cached)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline QLoRA fine-tuning and evaluation (smoke tier, < 2 min)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

Compare QLoRA directly against `bf16` LoRA and Full SFT on the identical `lab` or `benchmark` split using `scripts/compare_results.py`. See [configs/production.md](configs/production.md) for 7B-on-8GB and 70B-on-48GB memory math.

## 6. Expected Results

| Tier | Hardware Measured | Trainable Params / Adapter | NF4 Base Loss / PPL | QLoRA Loss / PPL | Exact Match (Base -> QLoRA) | Train Wall Time | Peak VRAM (Train / Eval) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | RTX A2000 8GB GPU (`nf4+bf16`) | `540,672` (`2.08 MB`) | `1.0879` / `2.97` | `1.0440` / `2.84` | `0.0% -> 0.0%` (n=1) | `0.98s` | `1,826 / 890 MB` |
| **Lab** | RTX A2000 8GB GPU (`nf4+bf16`) | `2,162,688` (`8.28 MB`) | `0.8285` / `2.29` | `0.5537` / `1.74` | `21.9% -> 25.0%` (n=32) | `185.0s` | `2,569 / 1,706 MB` |
| **Benchmark** | 8GB GPU (`2,048` samples, 2 epochs) | `8,798,208` (`33.6 MB`) | `~0.83` / `~2.29` | Run `configs/benchmark.yaml` (~22 min) | TBD | TBD | `~2.6 GB` |

## 7. Failure Modes

- **Leaving `bnb_4bit_compute_dtype` at `fp32` default:** Forces every matmul to dequantize to `fp32`, slowing training by 2–3× and inflating activation VRAM. *Fix:* set `bnb_4bit_compute_dtype=torch.bfloat16` on Ampere+ GPUs (`fp16` on older GPUs).
- **Skipping `prepare_model_for_kbit_training()`:** LayerNorms and input embeddings can produce NaN gradients or detach activation-checkpointed graphs when base layers are 4-bit frozen. *Fix:* always call `prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=...)` before `get_peft_model()`.
- **Calling `merge_and_unload()` directly on a 4-bit quantized model:** Dequantizing, adding LoRA, and re-quantizing into 4-bit accumulates extra rounding error. *Fix:* reload the original `bf16` base model, load the QLoRA adapter, and merge in `bf16`.
- **Comparing only against the NF4 base loss without checking `bf16` base:** Always compare the QLoRA manifest against `lora-finetuning` and `full-finetuning` manifests on the exact same `eval_samples` via `scripts/compare_results.py`.

## 8. Exercises

1. **Three-way modification frontier (Full SFT vs. LoRA vs. QLoRA):** Run `scripts/compare_results.py` across `full-finetuning/lab.json`, `lora-finetuning/lab.json`, and `qlora-finetuning/lab.json` to plot `train_peak_vram_mb` vs. `adapted_eval_loss` and `train_wall_seconds`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Expect QLoRA to record the lowest `eval_peak_vram_mb` (`~1.7 GB` vs. `~2.3 GB` for `bf16` LoRA) and comparable `adapted_perplexity` (`1.74` vs. `1.70`), while running ~1.7× slower per step than `bf16` LoRA due to on-the-fly 4-bit dequantization. On 7B+ models, the VRAM advantage becomes dramatic (4 GB vs. 14 GB base weights).
   </details>

2. **NF4 vs. FP4 ablation:** Change `bnb_4bit_quant_type: fp4` and `bnb_4bit_use_double_quant: false` in `configs/lab.yaml` and compare `train_peak_vram_mb` and `adapted_perplexity`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Disabling double quantization increases base weight VRAM by ~`20–25 MB` on `0.5B` (~`0.37 bits/param`), and `fp4` typically shows slightly higher base NF4 perplexity (`+0.03..0.08`) than `nf4` before adaptation closes most of the gap.
   </details>

3. **Inspect NF4 codebook optimality:** In `mechanism.py`, replace Gaussian weights `torch.randn(...)` with uniform weights `torch.rand(...) * 2 - 1` and verify that uniform INT4 now beats NF4 — illustrating why NF4's advantage relies on pretrained weights being approximately normal.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Because NF4 packs denser bins near zero and sparser bins near $\pm 1$, uniform weights suffer larger quantization error in the tails — flipping the error ratio so `uniform_int4` achieves ~1.5–2× *lower* MSE than `NF4`.
   </details>
