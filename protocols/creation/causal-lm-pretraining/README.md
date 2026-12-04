# Causal LM Pretraining from Scratch

> **Category:** Creation
> **Architecture:** Modern Decoder-Only Transformer (`RMSNorm + RoPE + SwiGLU + Weight Tying`)
> **Corpus:** `Intel/orca_dpo_pairs@624952e3f4` (`Apache-2.0`, `question + chosen` prose)
> **Hardware Target:** Smoke (CPU, < 30s) · Lab (8GB GPU, < 1 min) · Benchmark (8GB GPU, ~3.5 min)
> **Est. Download:** ~36 MB (reuses DPO corpus cache) · **Prerequisites:** [Supervised Training](../supervised-training/README.md)

## 1. Motivation

Every post-training protocol in this course — Full SFT, LoRA, QLoRA, DPO, Distillation, Pruning, PTQ, and Model Merging — starts from a pretrained checkpoint like `Qwen2.5-0.5B`. **Causal LM pretraining** is how that foundation checkpoint is created from random initialization using only raw text and next-token prediction.

Build a pretraining protocol from scratch when:

- You want complete, end-to-end ownership over tokenization (Byte-Level BPE), sequence packing, Transformer internals (`RMSNorm`, `RoPE`, `SwiGLU`, causal SDPA), warmup-cosine scheduling, and tokenizer-invariant evaluation (**bits-per-byte**).
- You are training domain-specific small language models (code, telemetry, biological sequences, specialized markup) where existing vocabularies or pretraining distributions are a poor match.

**Tradeoff:** Pretraining from scratch requires orders of magnitude more tokens and compute than adapting an existing foundation model; on small corpora, a freshly trained 15–30M LM cannot match a trillion-token pretrained model on general knowledge, but cleanly exposes every scaling and optimization mechanic.

## 2. Math & Algorithm

**1. Autoregressive Next-Token Objective:** Factorize the joint probability of a packed token sequence $x = (x_1, \dots, x_T)$ via the chain rule and minimize average negative log-likelihood:

$$\mathcal{L}_{\text{CLM}}(\theta) = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log P_\theta\!\left(x_{t+1} \mid x_{\le t}\right)$$

**2. Modern Decoder Block:** Each layer applies pre-norm residual connections with **RMSNorm**, **Rotary Position Embeddings (RoPE)** rotating query/key pairs by position-dependent angles $\theta_i = 10000^{-2i/d}$, Flash/SDPA causal attention with upper-triangular mask $M_{ij} = -\infty$ for $j > i$, and a gated **SwiGLU** feed-forward block:

$$\operatorname{SwiGLU}(x) = W_{\text{down}}\bigl(\operatorname{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x\bigr)$$

**3. Tokenizer-Invariant Evaluation (`bits_per_byte`):** Because per-token perplexity shrinks artificially when `vocab_size` is smaller, compare models across different tokenizers using exact bits per UTF-8 byte:

$$\text{BPB} = \frac{\sum_{t} -\ln P_\theta(x_t \mid x_{<t})}{N_{\text{bytes}} \cdot \ln 2}$$

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Intel/orca_dpo_pairs)"]
    B --> C["run.py (Train BPE, Pack Tokens, Train MiniCausalLM)"]
    C --> D["model.safetensors + tokenizer.json + model_config.json"]
    D --> E["evaluate.py (Val Loss, PPL, BPB, Greedy Sample)"]
    E --> F["JSON Manifest (results/causal-lm-pretraining)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~80 lines of pure PyTorch) builds a single-block `TinyCausalLM` (`RMSNorm + RoPE + causal mask + weight tying`) and proves two foundational invariants:

1. **Strict causality check:** Mutating future token `t = 9` produces **exactly `0.0`** max difference in output logits at all positions `< 9`, while positions `>= 9` change immediately.
2. **Next-token learning check:** Optimizes shifted cross-entropy over a periodic token sequence and verifies loss drops from random baseline `~ln(32) = 3.47` to `< 0.05`.

```bash
uv run python mechanism.py
```

Expected output:

```text
Causality check: max past diff = 0.0e+00 (exact 0), future diff = 29.9989
Next-token CE loss: 31.9926 -> 0.0007 (random baseline ln(32)=3.466)
Glass-box causal LM (RoPE + causal mask + shifted CE) check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/creation/causal-lm-pretraining/`:

```bash
# 1. Glass-box causality & RoPE verification
uv run python mechanism.py

# 2. Online download of pinned Apache-2.0 text corpus (reuses DPO cache if present)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline BPE training, causal LM pretraining, and BPB evaluation
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

Swap `configs/smoke.yaml` (`~0.6M` params, `25` steps on CPU) for `configs/lab.yaml` (`~13.5M` params, `300` steps on 8GB GPU) or `configs/benchmark.yaml` (`~28.5M` params, `800` steps on 8GB GPU). See [configs/production.md](configs/production.md) for Chinchilla/overtraining scaling laws, FSDP2/3D parallelism, and fused kernels.

## 6. Expected Results

Verified locally on NVIDIA RTX A2000 8GB Laptop GPU (`bf16` autocast; `smoke` also verified on CPU in `0.87s` train / `4.5s` wall):

| Tier | Params | Vocab | Tokens Seen | Train Loss (Init -> Final) | Val Loss / PPL | Val BPB (vs. Random) | Throughput | Train Time / Peak VRAM |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| **Smoke** | `0.56M` | `1,024` | `25,600` | `6.9561 -> 6.0885` | `6.0723` / `433.70` | `3.432` (vs. `3.918`) | `56,414 tok/s` | `0.45s` / `36 MB` |
| **Lab** | `12.19M` | `4,096` | `2,457,600` | `8.3677 -> 4.9709` | `4.9896` / `146.88` | `2.093` (vs. `3.489`) | `61,782 tok/s` | `39.8s` / `948 MB` |
| **Benchmark** | `27.80M` | `4,096` | `6,553,600` | `8.4118 -> 3.6843` | `3.9387` / `51.35` | `1.652` (vs. `3.489`) | `32,461 tok/s` | `201.9s` / `1,672 MB` |

## 7. Failure Modes

- **Comparing raw perplexity across different `vocab_size` runs:** A 1,024-token vocabulary always yields lower per-token perplexity than a 4,096-token vocabulary on the exact same text because each token carries less information. *Fix:* always compare **bits-per-byte (`val_bits_per_byte`)**.
- **Training the tokenizer on validation documents:** Fitting BPE merges on the full corpus leaks held-out vocabulary frequencies and compresses validation bytes artificially. *Fix:* slice `train_docs` and `val_docs` disjointly before calling `train_bpe_tokenizer(train_docs)`.
- **Unscaled residual projections in deep pre-norm Transformers:** Without `1 / sqrt(2 * n_layers)` initialization scaling on `out_proj` and `w_down`, residual stream variance grows linearly with depth and destabilizes early steps. *Fix:* scale residual output layers at init and clip global gradient norm to `1.0`.
- **Weight-tying duplication in `safetensors`:** Saving `model.state_dict()` directly via `save_file` errors or duplicates `embed_tokens`/`lm_head` storage. *Fix:* use `safetensors.torch.save_model` / `load_model` so tied storage is preserved cleanly.

## 8. Exercises

1. **Tokenizer granularity ablation:** Change `vocab_size` from `4096` to `1024` and `8192` in `configs/lab.yaml`, keep `max_steps` fixed, and observe how `val_perplexity` moves opposite to `val_bits_per_byte`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Smaller `vocab_size=1024` dramatically lowers `val_perplexity` (fewer choices per token) even while compressing text *worse* in UTF-8 bytes (higher `val_bits_per_byte`). This proves why raw perplexity cannot compare models with different tokenizers.
   </details>

2. **RoPE vs. no positional encoding:** Replace `apply_rotary` with an identity pass-through in `run.py` on `configs/lab.yaml` and measure how much validation BPB degrades when token order comes solely from the causal mask.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Return `x` directly inside `apply_rotary`. Even without RoPE, causal masking leaks weak implicit position order (NoPE), so loss still drops — but expect `val_bits_per_byte` to worsen by `~0.08–0.18` BPB compared to RoPE (`2.093`).
   </details>

3. **Scaling curve (`N` vs. `D`):** Hold total compute (`params * tokens_seen`) constant across two widths (`d_model=256` for 2× steps vs. `d_model=512` for 0.5× steps) and verify which point lies closer to the Chinchilla compute-optimal frontier.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   At `lab`'s modest token budget (`~2.5M` tokens), the `27.8M` model is severely data-starved ($D/N < 0.25$ vs. Chinchilla's $D/N \approx 20$), so a narrower model trained for more steps generally achieves lower `val_bits_per_byte` per FLOP.
   </details>
