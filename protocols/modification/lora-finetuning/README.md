# LoRA Fine-Tuning

> **Category:** Modification
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `openai/gsm8k@740312add8` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~995 MB (reused across all Qwen2.5-0.5B protocols) · **Prerequisites:** [Evaluation Harness](../../supporting/evaluation-harness/README.md)

## 1. Motivation

Full fine-tuning of a pretrained language model updates every weight matrix and requires storing gradients and AdamW optimizer states for all $P$ parameters ($\approx 16\text{–}18P$ bytes). **Low-Rank Adaptation (LoRA)** freezes the pretrained base weights $W_0$ and learns only tiny rank-$r$ adapter matrices injected into selected linear projections.

Choose LoRA when:

- You want to specialize a strong base checkpoint (`Qwen2.5-0.5B`) to a new task or output format inside an 8GB VRAM budget.
- You want tiny, portable adapter artifacts (a few megabytes instead of duplicating the full ~1 GB base weights per task).

**Tradeoff:** Uses far less optimizer VRAM and disk space than full SFT and preserves base knowledge well, though very low rank ($r$) or too few target modules can underfit tasks requiring large behavioral shifts.

## 2. Math & Algorithm

For a frozen pretrained linear projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA parameterizes the weight update $\Delta W$ as a low-rank product of two trainable matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ with $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$h = W_0 x + \frac{\alpha}{r} B A x = \left( W_0 + \frac{\alpha}{r} B A \right) x$$

- **Initialization:** $A$ is drawn from Kaiming uniform and $B = 0$, guaranteeing $\Delta W = 0$ at step 0 so training begins from the exact pretrained function.
- **Trainable parameter count:** Drops from $d_{\text{out}} d_{\text{in}}$ to $r(d_{\text{in}} + d_{\text{out}})$.
- **Loss masking:** In supervised instruction/math fine-tuning, prompt tokens receive label `-100` so cross-entropy loss is computed strictly over the assistant/answer tokens.
- **Zero-overhead inference merge:** After training, $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ folds the adapter back into $W_0$ with zero added latency.

**Key hyperparameters:**

- `lora_r` ($r$): Adapter rank (capacity vs. parameter/VRAM budget).
- `lora_alpha` ($\alpha$): Scaling numerator; fixing $\alpha / r = 2$ keeps effective update magnitude stable when sweeping $r$.
- `target_modules`: Which projections receive adapters (attention `q/k/v/o_proj` alone vs. attention + MLP `gate/up/down_proj`).

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + GSM8K)"]
    B --> C["run.py (offline PEFT LoRA)"]
    C --> D["Adapter (artifacts/lora-finetuning)"]
    D --> E["evaluate.py (offline Base vs. Adapted)"]
    E --> F["JSON Manifest (results/lora-finetuning)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~85 lines of pure PyTorch) implements `LoRALinear` directly on top of a frozen `nn.Linear` and proves three invariants:

1. **Exact step-0 identity:** With $B = 0$, `lora(x)` matches `base(x)` to `< 1e-6`.
2. **Frozen base weights:** Only `lora_a` and `lora_b` have `requires_grad=True`; after 150 AdamW steps fitting a synthetic low-rank shift, `base.weight` is bit-for-bit identical to its initial tensor.
3. **Exact merge equivalence:** Folding `W + (alpha / r) * (B @ A)` into a single `F.linear` call matches the unmerged LoRA forward pass to `< 1e-5`.

```bash
uv run python mechanism.py
```

Expected output:

```text
Trainable params: 1,024 / 17,536 (5.84%)
Init max diff vs base: 0.00e+00 | Merge max diff: 4.77e-06
MSE loss: 4.097530 -> 0.000004
Glass-box LoRALinear check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/lora-finetuning/`:

```bash
# 1. Glass-box pure-PyTorch LoRALinear verification
uv run python mechanism.py

# 2. Online asset download to shared cache (Qwen2.5-0.5B + GSM8K)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline LoRA fine-tuning and base-vs-adapted evaluation (smoke tier, < 2 min)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

For 8GB GPU learning and comparison runs, switch to `configs/lab.yaml` or `configs/benchmark.yaml`. See [configs/production.md](configs/production.md) for 7B–14B memory math and multi-GPU scaling notes.

## 6. Expected Results

| Tier | Hardware Measured | Trainable Params | Base Loss / PPL | Adapted Loss / PPL | Exact Match (Base -> Adapted) | Train Wall Time | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | CPU (x86_64, 20 threads) | `540,672` (`0.109%`, `2.08 MB`) | `0.9873` / `2.68` | `0.9259` / `2.52` | `0.00 -> 0.00` (n=2) | `6.18s` | `0 MB (CPU)` |
| **Lab** | RTX A2000 8GB GPU (`bf16`) | `2,162,688` (`0.436%`, `8.28 MB`) | `0.7869` / `2.20` | `0.5278` / `1.70` | `25.0% -> 28.1%` (n=32) | `104.4s` | `2,587 MB` |
| **Benchmark** | RTX A2000 8GB GPU (`bf16`) | `8,798,208` (`1.750%`, `33.61 MB`) | `0.7721` / `2.16` | `0.5446` / `1.72` | `30.0% -> 29.0%` (n=100)* | `934.9s` | `2,689 MB` |

*\*Note: By epoch 3 on 2,048 examples with all-linear adapters (`8.80M` trainable params), training loss drops to `~0.22` while held-out answer loss plateaus (`0.5446` vs. `0.5278` in 2-epoch `lab`) and greedy exact match slips slightly (`30% -> 29%`). This illustrates a real SFT/LoRA failure mode: over-training a 0.5B base model on a narrow subset memorizes formatting/solutions without lifting multi-step arithmetic accuracy unless epochs/LR are regularized.*

## 7. Failure Modes

- **Unmasked prompt tokens:** Computing loss over the full `question + answer` sequence wastes adapter capacity memorizing question phrasing and degrades reasoning accuracy. *Fix:* mask all prompt tokens with `-100` in `labels`.
- **Using a full-SFT learning rate (`1e-5`):** LoRA adapters have far fewer parameters and zero-initialized $B$, so `1e-5` barely moves the loss. *Fix:* start around `2e-4` (roughly 10× a full-SFT learning rate).
- **Forgetting `enable_input_require_grads()` with gradient checkpointing:** When base weights are frozen and gradient checkpointing is enabled, PyTorch detaches checkpointed activations and backward raises a grad error or zeroes adapter grads. *Fix:* call `base_model.enable_input_require_grads()` and disable `use_cache` during training.
- **Wrong `target_modules` names:** Architecture-specific names (e.g., `c_attn` from GPT-2 vs. `q_proj`/`v_proj` in Qwen2) silently fail or raise PEFT errors. *Fix:* inspect module names on the base model before configuring `LoraConfig`.

## 8. Exercises

1. **Rank sweep ($r \in \{4, 16, 64\}$):** Keep `lora_alpha = 2 * r` fixed across three `lab.yaml` runs and compare `trainable_pct`, `adapter_size_mb`, `train_peak_vram_mb`, and `loss_delta` across manifests.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   `adapter_size_mb` scales linearly with $r$ (`~2.1 MB` at $r=4$, `~8.3 MB` at $r=16$, `~33 MB` at $r=64$), while `train_peak_vram_mb` barely moves (`~2.5–2.8 GB`) because frozen base weights + activations dominate over tiny LoRA optimizer states. Expect diminishing perplexity returns above $r=16$ on 512 samples.
   </details>

2. **Attention-only vs. Attention + MLP:** Compare `target_modules: [q_proj, v_proj]` against adding `gate_proj`, `up_proj`, and `down_proj` on `lab.yaml` to measure the quality gain vs. adapter size tradeoff.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Adding all 7 linear projections roughly quadruples `trainable_params` (`2.16M -> 8.80M`, `8.3 MB -> 33.6 MB`) and typically drops training loss faster, though on small sample slices you may need 1–2 fewer epochs (or lower `lr`) to avoid overfitting held-out exact match.
   </details>

3. **Break step-0 identity:** In `mechanism.py`, initialize `lora_b` with `torch.randn` instead of zeros and observe how the adapter perturbs the pretrained function before a single gradient step is taken.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   The `Init max diff vs base` assertion immediately fails (jumping from `0.00e+00` to `O(1–10)`), demonstrating why zero-initializing $B$ is essential so fine-tuning starts cleanly on the pretrained manifold.
   </details>
