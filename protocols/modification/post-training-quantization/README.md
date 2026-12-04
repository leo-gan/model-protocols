# Post-Training Quantization

> **Category:** Modification
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~995 MB (reused across all Qwen2.5-0.5B protocols) · **Prerequisites:** [Evaluation Harness](../../supporting/evaluation-harness/README.md)

## 1. Motivation

Pretrained language models store weights in 16-bit (`bf16`/`fp16`) or 32-bit floating point, making single-batch inference memory-bandwidth bound and pushing larger models past an 8GB VRAM budget. **Post-Training Quantization (PTQ)** maps already-trained weights to lower-bit integers (INT8 or INT4) without gradient-based retraining.

Choose weight-only PTQ when:

- You want to cut model memory footprint and disk size by 2× (INT8) to ~3.8× (grouped INT4) with minimal accuracy loss.
- You need faster autoregressive decoding on memory-bandwidth-limited local GPUs or CPUs.

**Tradeoff:** Zero retraining compute and major memory savings, at the cost of small quantization noise that grows sharper below 4 bits or in the presence of ungrouped weight outliers.

## 2. Math & Algorithm

For a weight block $w$ (per output channel for INT8, or per group of $g$ weights for INT4), **symmetric absmax $b$-bit quantization** maps floats onto the integer grid $[-q_{\max}, q_{\max}]$ where $q_{\max} = 2^{b-1} - 1$ (`127` for INT8, `7` for INT4):

$$s = \frac{\max |w|}{q_{\max}}, \qquad w_q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right), -q_{\max}, q_{\max}\right), \qquad \hat{w} = s \cdot w_q$$

- **Why per-group scaling matters for INT4:** With only 15 discrete integer levels (`-7..+7`), a single outlier weight inflates $s$ across an entire tensor or row, collapsing normal weights to zero. Grouping weights into blocks of $g \in \{32, 64, 128\}$ isolates outliers to one small block at a tiny metadata cost of $\frac{16}{g}$ extra bits per weight (for `fp16` scales).
- **Bit packing:** Two signed 4-bit integers are shifted into $[0, 14]$ and packed into a single `uint8` byte, cutting raw weight storage by ~4× relative to `fp16`.

**Key hyperparameters:**

- `quant_method`: `int8_weight_only` (near-lossless ~2× compression) vs. `int4_weight_only` (~3.8× compression).
- `group_size`: Block size $g$ for INT4 scales (smaller $g$ reduces quantization error at slightly higher scale overhead).

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + GSM8K)"]
    B --> C["run.py (offline PTQ via torchao)"]
    C --> D["Quantized Artifact (artifacts/post-training-quantization)"]
    D --> E["evaluate.py (offline Base vs. Quantized)"]
    E --> F["JSON Manifest (results/post-training-quantization)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~85 lines of pure PyTorch) implements per-channel INT8 and bit-packed grouped INT4 quantization from scratch and verifies three core properties:

1. **Near-lossless INT8:** Per-channel symmetric INT8 achieves tiny linear-layer output MSE (`< 1e-4`) at ~2× smaller storage than `fp16`.
2. **Outlier resilience via grouping:** With an injected transformer-style outlier weight (`2.0` among `N(0, 0.05^2)` weights), grouped INT4 (`group_size=32`) beats naive per-tensor INT4 output MSE by more than 10×.
3. **True bit-packed memory savings:** Packing pairs of 4-bit integers into `uint8` achieves >3.4× compression vs. `fp16` (accounting for `fp16` group scales) and unpacks bit-exact.

```bash
uv run python mechanism.py
```

Expected output:

```text
Storage (bytes): fp16=131,072 | int8=66,048 (1.98x) | int4_g32=36,864 (3.56x)
Output MSE:      int8=4.64e-05 | int4_per_tensor=6.34e-01 | int4_grouped=6.44e-03
Glass-box INT8/INT4 absmax PTQ check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/post-training-quantization/`:

```bash
# 1. Glass-box pure-PyTorch INT8/INT4 verification
uv run python mechanism.py

# 2. Online asset download to shared cache (reuses Qwen2.5-0.5B + GSM8K if already cached)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline quantization and base-vs-quantized evaluation (smoke tier, < 2 min)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

For full 8GB GPU evaluation runs, switch to `configs/lab.yaml` (`int8_weight_only`) or `configs/benchmark.yaml` (`int4_weight_only`). See [configs/production.md](configs/production.md) for AWQ/GPTQ/FP8 serving notes and memory-bandwidth math.

## 6. Expected Results

| Tier | Method | Hardware Measured | Base PPL -> Quant PPL | Artifact Size (Base -> Quant) | Decode tok/s (Base -> Quant) | Peak VRAM (Base -> Quant) |
| --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | `int8_weight_only` | CPU (x86_64, 20 threads) | `2.69 -> 2.68` (`-0.0048`) | `942.3 MB -> 602.7 MB` (`1.56x`) | `18.17 -> 13.35 tok/s` (eager CPU) | `0 MB (CPU)` |
| **Lab** | `int8_weight_only` | RTX A2000 8GB GPU (`bf16`) | `2.27 -> 2.28` (`+0.0027`) | `942.3 MB -> 602.7 MB` (`1.56x`) | `60.99 -> 45.07 tok/s` (eager) | `2,758 -> 2,411 MB` |
| **Benchmark** | `int4_weight_only` (`g=128`) | RTX A2000 8GB GPU (`bf16`) | `2.16 -> 2.51` (`+0.3487`) | `942.3 MB -> 609.3 MB` (`1.55x`*) | `74.75 -> 22.95 tok/s` (eager) | `3,595 -> 3,255 MB` |

*\*Note: `torchao`'s portable `IntxWeightOnlyConfig` defaults to `unpacked_to_int8` storage (one `int8` byte per 4-bit weight + `bf16` group scales) so the same checkpoint loads identically on CPU and CUDA without fused external kernels. See `mechanism.py` for true nibble-packed INT4 (`3.56x` vs `fp16`) and `configs/production.md` for fused Marlin/AWQ serving engines that turn memory reduction into decode speedups.*

## 7. Failure Modes

- **Quantizing embeddings or `lm_head` aggressively:** Token embeddings and the final vocabulary projection carry high sensitivity to coarse quantization and distort logits across all tokens. *Fix:* leave `embed_tokens`, `lm_head`, and norm layers in `fp16`/`bf16` and quantize transformer `nn.Linear` projections.
- **Per-tensor scaling on layers with outlier weights:** A single large channel value blows up `scale = max(|W|) / qmax`, zeroing out most weights in that tensor. *Fix:* always use per-channel (INT8) or per-group (INT4) scaling.
- **Measuring only perplexity, never generation throughput or sanity:** Bugs in dequantization or padding masks can look reasonable in one metric while producing garbage generations or slower-than-fp16 fallback kernels. *Fix:* always evaluate perplexity delta, disk footprint, and live token generation side-by-side.
- **Mixing device dtypes across save/load:** Saving quantized tensor subclasses with incompatible serializers or loading CUDA-packed layouts onto CPU can fail. *Fix:* match the save/load protocol documented in `run.py` and `evaluate.py` and test reload explicitly offline.

## 8. Exercises

1. **Outlier stress test:** In `mechanism.py`, increase the injected outlier from `2.0` to `20.0` and sweep `group_size` across `{16, 32, 64, 128}` to observe how group granularity trades scale overhead for error containment.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   With a `20.0` outlier, `int4_per_tensor` collapses almost every normal weight to `0` (`MSE >> 1.0`), whereas `group_size=16` confines the distortion to just 16 weights at a cost of `16/16 = 1.0` extra bit/weight in `fp16` scale metadata.
   </details>

2. **INT8 vs. INT4 frontier:** Run both `configs/lab.yaml` (`int8_weight_only`) and `configs/benchmark.yaml` (`int4_weight_only`) on the exact same `eval_samples` and compare perplexity delta, artifact size ratio, and decode throughput in the JSON manifests.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   INT8 is nearly lossless (`+0.0027` PPL delta on `lab`), whereas naive weight-only INT4 (`g=128`) pays `+0.35` PPL without activation-aware scaling (AWQ) — illustrating why calibration-aware methods matter at 4 bits and below.
   </details>

3. **Skip-layer sensitivity:** Modify the layer filter in `run.py` to also quantize `lm_head` and measure how much perplexity degrades relative to keeping `lm_head` in full precision.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   On Qwen2.5-0.5B (`tie_word_embeddings=True`), quantizing `lm_head` either breaks embedding weight tying (duplicating `~260 MB`) or injects quantization noise directly into all `151,936` output logits, noticeably increasing `perplexity_delta`.
   </details>
