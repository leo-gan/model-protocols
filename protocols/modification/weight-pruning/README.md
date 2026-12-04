# Structured & Unstructured Weight Pruning

> **Category:** Modification
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~995 MB (reused across all Qwen2.5-0.5B protocols) · **Prerequisites:** [Post-Training Quantization](../post-training-quantization/README.md)

## 1. Motivation

Post-Training Quantization compresses a model by reducing **bits per weight** while keeping every parameter active. **Weight Pruning** takes the orthogonal compression axis: removing **redundant weights or entire neurons** directly.

Choose pruning when:

- You want to contrast sparsity-based compression against bitwidth reduction (`post-training-quantization`) on the exact same `Qwen2.5-0.5B` checkpoint and `GSM8K` benchmark.
- You want a physically smaller dense architecture (`structured_mlp` slicing SwiGLU neurons) that reduces parameters, disk size, and FLOPs natively on standard dense hardware.

**Tradeoff:** Unstructured sparsity (`wanda_unstructured`) preserves perplexity well up to ~30–50% sparsity but requires sparse kernels for speedup; structured pruning (`structured_mlp`) delivers immediate dense parameter & memory savings but degrades perplexity faster without post-pruning distillation healing.

## 2. Math & Algorithm

**1. Unstructured Wanda Pruning (Weights AND Activations — Sun et al., 2023):** Rather than pruning by weight magnitude $|W_{ij}|$ alone, Wanda weights each entry by the calibration input channel $L_2$ norm $\|X_j\|_2$ and zeroes the lowest $s\%$ entries per output row:

$$S_{ij} = |W_{ij}| \cdot \|X_j\|_2$$

**2. Structured SwiGLU MLP Neuron Pruning:** For each Qwen2 MLP block ($h \mapsto W_{\text{down}} (\operatorname{SiLU}(W_{\text{gate}} h) \odot W_{\text{up}} h)$), each intermediate neuron $j \in \{0, \dots, m-1\}$ is scored by:

$$s_j = \|W_{\text{down}}[:, j]\|_2 \cdot \|X_j^{\text{mid}}\|_2$$

Keeping the top $(1 - \rho)m$ neurons and slicing rows of `gate_proj`/`up_proj` and columns of `down_proj` physically shrinks `model.config.intermediate_size` with zero custom kernels required.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + GSM8K)"]
    B --> C["run.py (offline calibration hooks + pruning)"]
    C --> D["Pruned Model (artifacts/weight-pruning)"]
    D --> E["evaluate.py (offline Base vs. Pruned)"]
    E --> F["JSON Manifest (results/weight-pruning)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~75 lines of pure PyTorch) proves two core pruning principles:

1. **Why Wanda beats naive magnitude pruning:** On inputs with realistic transformer outlier channels (`25×` scale) paired with small weights, 50% magnitude pruning destroys outputs while 50% Wanda pruning achieves >5× lower output MSE.
2. **Structured neuron deletion:** Physically slices `w_up` and `w_down` to cut total parameter count exactly in half while preserving active subspace outputs (`MSE < 1e-3`).

```bash
uv run python mechanism.py
```

Expected output:

```text
50% Unstructured MSE: magnitude=0.4044 vs Wanda=0.0247 (16.4x better)
50% Structured MLP:   params 65,536 -> 32,768 (shape (128, 128)), rel_MSE=1.31e-03
Glass-box weight pruning check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/weight-pruning/`:

```bash
# 1. Glass-box Magnitude vs. Wanda vs. Structured MLP check
uv run python mechanism.py

# 2. Online asset download to shared cache (reuses Qwen2.5-0.5B + GSM8K if cached)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline pruning and base-vs-pruned evaluation
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

Switch to `configs/lab.yaml` (`30%` Wanda unstructured) or `configs/benchmark.yaml` (`20%` structured SwiGLU MLP neuron deletion). See [configs/production.md](configs/production.md) for 2:4 Tensor Core sparsity and Minitron prune-then-distill workflows.

## 6. Expected Results

| Tier | Mode & Sparsity | Hardware Measured | Params / Disk (Base -> Pruned) | Base PPL -> Pruned PPL | Decode tok/s (Base -> Pruned) | Peak VRAM (Base -> Pruned) |
| --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | `wanda_unstructured` (`20%`) | RTX A2000 8GB GPU (`bf16`) | `494.0M` (`20.0%` zeros) / `942.3 MB` | `2.69 -> 2.73` (`+0.0311`) | `59.3 -> 83.4 tok/s` | `1,402 -> 1,402 MB` |
| **Lab** | `wanda_unstructured` (`30%`) | RTX A2000 8GB GPU (`bf16`) | `494.0M` (`29.9%` zeros) / `942.3 MB` | `2.27 -> 2.35` (`+0.0749`) | `76.4 -> 84.8 tok/s` | `2,758 -> 2,758 MB` |
| **Benchmark** | `structured_mlp` (`20%`) | RTX A2000 8GB GPU (`bf16`) | `494.0M -> 431.1M` (`-12.7%`) / `942.3 -> 822.2 MB` | `2.16 -> 2.33` (`+0.1662`) | `79.5 -> 62.2 tok/s` | `3,595 -> 3,475 MB` |

## 7. Failure Modes

- **Pruning by weight magnitude alone (`|W|`) on transformers:** Emergent activation outliers make tiny weights carry huge output variance; magnitude pruning silently collapses perplexity. *Fix:* always collect calibration activation norms (`wanda_unstructured` or `structured_mlp`).
- **Expecting dense speedups or smaller safetensors from unstructured zeros:** Storing `0.0` inside dense `bf16` tensors occupies the exact same RAM/disk and executes the same dense GEMMs. *Fix:* use `structured_mlp` for immediate dense shrinking or hardware `2:4` sparse kernels.
- **Pruning `embed_tokens` or `lm_head`:** Removing vocabulary projection capacity harms token likelihoods uniformly across every step. *Fix:* skip `embed_tokens` and `lm_head`.
- **Pushing structured pruning past 25–30% without healing:** Deleting too many MLP channels without recovery fine-tuning or distillation causes steep perplexity degradation. *Fix:* pair structured pruning with a short distillation pass (`Protocol 8`).

## 8. Exercises

1. **Wanda vs. Magnitude ablation:** Change `pruning_mode: wanda_unstructured` to `magnitude_unstructured` in `configs/lab.yaml` (`sparsity_ratio: 0.30`) and compare `perplexity_delta` via `scripts/compare_results.py`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   At `30%` sparsity, `wanda_unstructured` only bumps GSM8K perplexity by `+0.075` (`2.27 -> 2.35`), whereas `magnitude_unstructured` ignores emergent activation outliers and incurs a noticeably larger perplexity penalty (`+0.25..0.60+`).
   </details>

2. **Pruning vs. PTQ frontier:** Compare `post-training-quantization/benchmark.json` (INT4) against `weight-pruning/benchmark.json` (`structured_mlp` 20%) using `scripts/compare_results.py` on the exact same `256` GSM8K test samples.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Command: `python3 scripts/compare_results.py docs/reference-manifests/post-training-quantization.json docs/reference-manifests/weight-pruning.json`. On our RTX A2000 baseline, `20%` structured MLP pruning has lower perplexity degradation (`+0.17` vs. `+0.35`) but less disk reduction (`822 MB` vs. `609 MB`) than weight-only INT4 PTQ.
   </details>

3. **Sparsity cliff sweep:** Sweep `sparsity_ratio` across `{0.10, 0.25, 0.40, 0.50}` on `configs/lab.yaml` to locate where `Qwen2.5-0.5B`'s GSM8K perplexity sharply degrades.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Expect flat perplexity up to `~25–30%` Wanda sparsity, a noticeable knee around `40%`, and rapid degradation past `50%` on a compact `0.5B` model (larger 7B–70B models tolerate `50%` Wanda much better due to higher parameter redundancy).
   </details>
