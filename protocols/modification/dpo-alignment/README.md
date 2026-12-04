# Direct Preference Optimization (DPO)

> **Category:** Modification
> **Base Model / Dataset:** `Qwen/Qwen2.5-0.5B@060db6499f` (`Apache-2.0`) · `Intel/orca_dpo_pairs@624952e3f4` (`Apache-2.0`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~1.02 GB (reuses `Qwen2.5-0.5B` cache; `+36 MB` dataset) · **Prerequisites:** [LoRA Fine-Tuning](../lora-finetuning/README.md)

## 1. Motivation

Supervised fine-tuning teaches a model what *good* answers look like, but cannot explicitly penalize subtle failure patterns (hallucinations, verbosity, unsafe or unhelpful completions) relative to preferred alternatives. **Direct Preference Optimization (DPO)** aligns a policy directly from `(prompt, chosen, rejected)` preference pairs without training a separate reward model or running unstable PPO rollouts.

Choose DPO when:

- You have offline preference pairs and want to shift model style, helpfulness, or faithfulness cleanly on a single 8GB GPU.
- You want the mathematical clarity of KL-regularized RLHF reduced to a single binary cross-entropy loss over log-probability ratios.

**Tradeoff:** Far simpler and lower VRAM than PPO (especially with a LoRA-shared frozen reference), though offline pairs can suffer from likelihood displacement if over-trained.

## 2. Math & Algorithm

Given a preference tuple $(x, y_w, y_l)$ where $y_w$ is preferred over $y_l$, a frozen reference policy $\pi_{\text{ref}}$, and KL regularization strength $\beta > 0$, DPO defines the **implicit reward** and maximizes the Bradley–Terry preference likelihood:

$$r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( r_\theta(x, y_w) - r_\theta(x, y_l) \right) \right]$$

- At step 0 ($\pi_\theta = \pi_{\text{ref}}$), $r_\theta(x, y_w) - r_\theta(x, y_l) = 0$ and $\mathcal{L}_{\text{DPO}} = \ln(2) \approx 0.6931$.
- **8GB VRAM LoRA-shared reference:** Because LoRA freezes the base weights $W_0$, $\log \pi_{\text{ref}}(y \mid x)$ is evaluated inside `with model.disable_adapter():` — zero second model copy in VRAM!

**Key hyperparameters:**

- `beta`: Controls KL tether strength (`0.1` is standard; too small causes policy drift, too large blocks alignment).
- `lr`: Typically 2–4× smaller than SFT LoRA (`5e-5` to `1e-4`) because contrastive gradients push chosen and rejected logits in opposite directions simultaneously.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online)"] --> B["Shared Cache (Qwen2.5-0.5B + orca_dpo_pairs)"]
    B --> C["run.py (offline LoRA-shared-ref DPO)"]
    C --> D["DPO Adapter (artifacts/dpo-alignment)"]
    D --> E["evaluate.py (offline reward accuracy & margin)"]
    E --> F["JSON Manifest (results/dpo-alignment)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~85 lines of pure PyTorch) implements `dpo_loss` directly from `sequence_logprob` and verifies two invariants:

1. **Exact step-0 analytical baseline:** When $\pi_\theta = \pi_{\text{ref}}$, initial DPO loss equals $\ln(2) = 0.693147$ within `1e-6` and mean reward margin is `0.0000`.
2. **Preference separation with frozen reference:** Training a tiny policy against a frozen reference drives DPO loss below `0.05` and preference accuracy above `98%` while asserting reference parameters remain unchanged bit-for-bit.

```bash
uv run python mechanism.py
```

Expected output:

```text
Init:  dpo_loss=0.693147 (ln2=0.693147) margin=+0.0000
Final: dpo_loss=0.000259 margin=+8.3886 pref_acc=1.000
Glass-box DPO alignment check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/modification/dpo-alignment/`:

```bash
# 1. Glass-box pure-PyTorch DPO check
uv run python mechanism.py

# 2. Online asset download to shared cache (Qwen2.5-0.5B + Apache-2.0 orca_dpo_pairs)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline DPO training and preference evaluation (smoke tier, < 2 min)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

See [configs/production.md](configs/production.md) for multi-GPU scaling, precomputed reference log-probs, and online GRPO tradeoffs.

## 6. Expected Results

| Tier | Hardware Measured | Train / Eval Pairs | DPO Loss (Base -> Adapted) | Implicit Reward Acc | Mean Margin (`chosen / rejected`) | Train Wall Time | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | RTX A2000 8GB GPU (`bf16`) | `8 / 8` | `0.6931 -> 0.6463` | `75.0%` | `+0.10` (`+0.08 / -0.02`) | `1.28s` | `2,184 MB` |
| **Lab** | RTX A2000 8GB GPU (`bf16`) | `256 / 64` | `0.6931 -> 0.1097` | `98.4%` (`raw 62.5 -> 68.8%`) | `+5.13` (`-1.27 / -6.40`)* | `184.5s` | `2,838 MB` |
| **Benchmark** | RTX A2000 8GB GPU (`bf16`) | `1,024 / 128` | `0.6931 -> 0.0163` | `99.2%` (`raw 64.8 -> 83.6%`) | `+12.96` (`-3.86 / -16.82`) | `1,042.5s` | `2,940 MB` |

*\*Note: In the 2-epoch `lab` run, `mean_chosen_reward` turns negative (`-1.27`) while `mean_rejected_reward` drops much steeper (`-6.40`) — a textbook real-world observation of DPO likelihood displacement (see Failure Modes below).*

## 7. Failure Modes

- **Likelihood displacement (both rewards turn negative):** DPO can satisfy $r(y_w) > r(y_l)$ by pushing *both* $\log \pi_\theta(y_w)$ and $\log \pi_\theta(y_l)$ downward (e.g., chosen `-2.0`, rejected `-6.0`), hurting generation fluency. *Fix:* always inspect `mean_chosen_reward` and `mean_rejected_reward` separately, lower `lr`, or add a small SFT NLL anchor term.
- **Forgetting prompt masking in `compute_response_logps`:** Including prompt tokens adds identical noise to chosen and rejected sequences (canceling imperfectly under truncation). *Fix:* mask all prompt tokens with `-100`.
- **Over-training DPO beyond 1–2 epochs:** Contrastive margin loss pushes probabilities toward extremes quickly, collapsing generation diversity. *Fix:* stop at 1–2 epochs with cosine decay and watch held-out reward accuracy vs. margin.
- **Loading two full model copies on 8GB VRAM:** Running separate policy and reference checkpoints doubles weight memory. *Fix:* share the frozen base weights via `with model.disable_adapter():`.

## 8. Exercises

1. **KL temperature sweep ($\beta \in \{0.05, 0.1, 0.5\}$):** Run `configs/lab.yaml` across three values of `beta` and inspect how `mean_chosen_reward`, `mean_rejected_reward`, and `implicit_reward_accuracy` respond.

    <details>
    <summary><strong>Hint &amp; Expected Outcome</strong></summary>

    Larger $\beta$ (`0.5`) penalizes divergence from $\pi_{\text{ref}}$ more aggressively, shrinking `mean_reward_margin` and keeping `mean_chosen_reward` closer to `0`, whereas smaller $\beta$ (`0.05`) allows much larger margins at higher risk of likelihood displacement.

    </details>

2. **Detect likelihood displacement:** Increase `epochs: 5` and `lr: 0.0005` on `configs/lab.yaml` and observe whether `mean_chosen_reward` drops negative even while `mean_reward_margin` climbs.

    <details>
    <summary><strong>Hint &amp; Expected Outcome</strong></summary>

    Even though `implicit_reward_accuracy` stays near `98–100%` and `mean_reward_margin` grows larger, `mean_chosen_reward` sinks deeper negative (e.g., `<-3.0`), confirming the model is reducing likelihood on *both* responses rather than boosting the chosen answer.

    </details>

3. **Evaluate downstream math preservation:** Score the DPO adapter on GSM8K using `protocols/supporting/evaluation-harness/run.py --config configs/lab.yaml --adapter ~/model-protocols-data/artifacts/dpo-alignment/lab` to check whether general-chat DPO helped or slightly shifted math reasoning.

    <details>
    <summary><strong>Hint &amp; Expected Outcome</strong></summary>

    Compare the resulting manifest against `docs/reference-manifests/evaluation-harness.json` via `scripts/compare_results.py`. Expect a small GSM8K perplexity shift (alignment tax) because `orca_dpo_pairs` optimizes general instruction preferences rather than terse GSM8K `####` formatting.

    </details>
