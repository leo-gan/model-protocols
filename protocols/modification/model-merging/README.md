# Model Merging (SLERP / TIES / DARE-TIES)

> **Category:** Modification
> **Base Model:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`)
> **Specialist Parents:** `Qwen/Qwen2.5-0.5B-Instruct@7ae557604a` & `dphn/Dolphin3.0-Qwen2.5-0.5B@f41a6b451e` (`Apache-2.0`)
> **Dataset:** `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU, < 30s) · Lab (8GB GPU / CPU, < 1 min) · Benchmark (8GB GPU, < 1 min)
> **Est. Download:** ~2.0 GB (`smoke`) / ~3.0 GB (`lab`/`benchmark`, 3 pinned `0.5B` checkpoints) · **Prerequisites:** [Evaluation Harness](../../supporting/evaluation-harness/README.md)

## 1. Motivation

Fine-tuning a multi-skill model from scratch requires pooling every domain's datasets, carefully balancing sampling ratios, and paying full training compute. **Model merging** combines multiple specialist checkpoints that share a common pretrained ancestor directly in weight space — using **zero gradient steps** and **zero training data**.

Choose model merging when:

- You have two or more specialist models fine-tuned from the same base architecture (e.g., general instruction + coding) and want a single combined checkpoint at inference time.
- You want to interpolate smoothly between base capabilities and post-trained behavior (SLERP) without catastrophic forgetting.

**Tradeoff:** Merging requires identical architecture and shared ancestry (linear mode connectivity); merging models with conflicting task vectors degrades accuracy unless interference is resolved (TIES / DARE).

## 2. Math & Algorithm

**1. Spherical Linear Interpolation (SLERP):** Linear averaging $(1-t)w_0 + t w_1$ shrinks vector norms by $\cos(\theta/2)$ whenever weights diverge at angle $\theta$. SLERP interpolates unit directions along the hypersphere geodesic and blends norms linearly:

$$\text{SLERP}(w_0, w_1; t) = \left[\frac{\sin((1-t)\theta)}{\sin\theta}\frac{w_0}{\|w_0\|} + \frac{\sin(t\theta)}{\sin\theta}\frac{w_1}{\|w_1\|}\right]\bigl((1-t)\|w_0\| + t\|w_1\|\bigr)$$

where $\theta = \arccos\!\left(\frac{w_0 \cdot w_1}{\|w_0\|\|w_1\|}\right)$.

**2. Task Vectors & TIES-Merging:** Define each specialist's task vector relative to the shared base $\theta_0$ as $\tau_i = \theta_i - \theta_0$. TIES resolves parameter interference in three steps:

1. **Trim:** Zero out the smallest $(1 - d)$ fraction of entries by magnitude in each $\tau_i$, keeping top density $d$.
2. **Elect Sign:** For each parameter index $p$, elect the sign of the aggregate mass $\gamma_p = \operatorname{sign}\!\left(\sum_i \hat{\tau}_{i,p}\right)$.
3. **Disjoint Merge:** Average only the nonzero entries whose sign matches $\gamma_p$, then apply scaling $\lambda$:

$$\theta_{\text{merged}} = \theta_0 + \lambda \cdot \frac{\sum_{i \in \mathcal{A}_p} \hat{\tau}_{i,p}}{|\mathcal{A}_p|}, \quad \mathcal{A}_p = \{i : \hat{\tau}_{i,p} \neq 0 \text{ and } \operatorname{sign}(\hat{\tau}_{i,p}) = \gamma_p\}$$

**3. DARE-TIES:** Replaces magnitude trimming with unbiased stochastic pruning — dropping fraction $p$ of each task vector's deltas independently and rescaling survivors by $\frac{1}{1-p}$ so $\mathbb{E}[\operatorname{DARE}(\tau)] = \tau$ before TIES sign election.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Base + Parent A + Parent B + GSM8K)"]
    B --> C["run.py (Tensor-by-Tensor SLERP / TIES / DARE-TIES)"]
    C --> D["Merged Checkpoint (model.safetensors + summary)"]
    D --> E["evaluate.py (Parent A vs. Parent B vs. Merged NLL)"]
    E --> F["JSON Manifest (results/model-merging)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~85 lines of pure PyTorch) verifies all three weight-space operators analytically on synthetic vectors before touching real weights:

1. **SLERP vs. LERP norm preservation:** On orthogonal vectors of norm `10.0`, proves LERP shrinks norm to `7.071` while SLERP maintains exact norm `10.000`.
2. **TIES interference resolution:** Constructs two conflicting task vectors and verifies low-magnitude noise is trimmed and opposite-sign cancellation is prevented.
3. **DARE unbiasedness:** Averages `400` independent `DARE(p=0.7)` draws and verifies the empirical mean matches the original task vector.

```bash
uv run python mechanism.py
```

Expected output:

```text
SLERP norm=10.000 (exact 10.0) vs LERP norm=7.071
TIES merge: [0.8999999761581421, 0.0, -0.8999999761581421, 0.699999988079071, 0.0] (resolved interference on idx 2 & 3)
DARE(p=0.7) unbiased check over 400 draws: mean abs error=0.0484
Glass-box model merging (SLERP / TIES / DARE) check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/model-merging/`:

```bash
# 1. Glass-box SLERP / TIES / DARE math check
uv run python mechanism.py

# 2. Online download of pinned Base + Parent checkpoints and GSM8K
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline weight-space merge and Parent-vs-Merged evaluation
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

- `configs/smoke.yaml`: **SLERP (`t=0.5`)** between `Qwen2.5-0.5B` and `Qwen2.5-0.5B-Instruct` (`8` GSM8K eval samples).
- `configs/lab.yaml`: **TIES (`density=0.5, scaling=0.8`)** merging `Qwen2.5-0.5B-Instruct` + `dphn/Dolphin3.0-Qwen2.5-0.5B` relative to `Qwen2.5-0.5B` (`128` GSM8K eval samples).
- `configs/benchmark.yaml`: **DARE-TIES (`drop_rate=0.5, scaling=0.5`)** across the same two specialists (`256` GSM8K eval samples).

See [configs/production.md](configs/production.md) for `mergekit` layer-wise Frankenstein merges, evolutionary merging, and multi-benchmark gating.

## 6. Expected Results

Verified locally (`smoke` on Ubuntu 22.04 CPU; `lab` and `benchmark` on NVIDIA RTX A2000 8GB Laptop GPU; merge runs on CPU in `float32` and saves `bfloat16` `942.3 MB` safetensors):

| Tier | Method & Parents | Merge Time | Parent A / Parent B PPL | Merged PPL (Delta vs. Best / Mean) | Parent Cosine | Sign Conflict | Peak Eval VRAM |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| **Smoke** | SLERP (`Base` + `Instruct`, `n=8`) | `4.96s` | `2.6776` / `3.1001` | `2.7486` (`+0.0710` / `-0.1402`) | `0.99850` | `0.0%` | CPU (`0 MB`) |
| **Lab** | TIES (`Instruct` + `Dolphin3.0`, `n=128`) | `20.59s` | `2.5353` / `2.4475` | **`2.3852`** (`-0.0622` / `-0.1062`) | `0.99717` | `53.4%` | `3,511 MB` |
| **Benchmark** | DARE-TIES (`Instruct` + `Dolphin3.0`, `n=256`) | `16.76s` | `2.5417` / `2.4871` | **`2.4045`** (`-0.0826` / `-0.1099`) | `0.99717` | `53.4%` | `3,623 MB` |

## 7. Failure Modes

- **Merging checkpoints that drifted out of the shared loss basin (even within the same model family):** For example, `Qwen2.5-Coder-0.5B-Instruct` underwent 5.5T tokens of continued pretraining relative to `Qwen2.5-0.5B` (dropping mean cosine to `0.688` and attention cosine to `0.160`); merging it with `Qwen2.5-0.5B-Instruct` spikes perplexity to `20.8` (TIES) or `>10^7` (DARE-TIES). *Fix:* inspect `mean_parent_cosine` (healthy SFT siblings typically sit at `> 0.99`) and verify shared direct ancestry before merging.
- **Forgetting DARE's $\frac{1}{1-p}$ rescaling when setting `scaling` ($\lambda$):** Because DARE multiplies surviving deltas by `2.0x` at `drop_rate=0.5`, using `scaling=0.8` overshoots the basin (`ppl = 2.6340`), whereas compensating with `scaling=0.5` beats both parents (`ppl = 2.4045`). *Fix:* sweep `scaling` in `[0.3, 0.8]` on a validation split whenever changing `drop_rate`.
- **Evaluating with mismatched tokenizers across parents:** Base and Instruct models sometimes differ in default `eos_token` or chat templates, making raw NLL non-comparable. *Fix:* pin a single tokenizer across Parent A, Parent B, and Merged evaluation runs.
- **Loading all three models into RAM in fp32 simultaneously:** Triples host memory usage unnecessarily (6 GB+ even for 0.5B). *Fix:* stream tensor-by-tensor from `safetensors.safe_open`, merge in `float32`, and cast back to `bfloat16`.

## 8. Exercises

1. **Sweep SLERP interpolation `t`:** Run `configs/smoke.yaml` with `slerp_t` in `{0.0, 0.25, 0.5, 0.75, 1.0}` and plot GSM8K perplexity along the geodesic between `Qwen2.5-0.5B` and `Qwen2.5-0.5B-Instruct`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Because `Qwen2.5-0.5B` and `Qwen2.5-0.5B-Instruct` sit in the same basin (`mean_parent_cosine = 0.9985`), perplexity forms a smooth, convex curve between `2.68` (`t=0.0`) and `3.10` (`t=1.0`), dipping below the linear parent average across interior values (`t=0.25..0.5`).
   </details>

2. **Compare TIES vs. DARE-TIES vs. naive Task Arithmetic:** Set `density: 1.0` and skip sign election in `run.py` on `configs/lab.yaml` to measure how much interference resolution improves merged perplexity.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   With `53.4%` opposite-sign parameter conflicts between `Instruct` and `Dolphin3.0`, naive task-vector averaging cancels conflicting updates and yields slightly higher perplexity than TIES (`2.3852`) or DARE-TIES (`2.4045`).
   </details>

3. **Multi-domain evaluation:** Add a function-calling or code-completion perplexity slice alongside GSM8K in `evaluate.py` to observe whether the merged `Instruct + Dolphin3.0` checkpoint improves across multiple domains simultaneously.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Reuse cached `Intel/orca_dpo_pairs` (`chosen` responses) as a general-instruction eval slice alongside `openai/gsm8k` math: a successful merge should stay close to or beat the stronger parent on *both* slices rather than collapsing one domain.
   </details>
