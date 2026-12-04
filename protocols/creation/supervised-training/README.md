# Supervised Training

> **Category:** Creation
> **Dataset:** `zalando-datasets/fashion_mnist@531be5e2cc` (`MIT`)
> **Hardware Target:** Smoke (CPU / 8GB GPU, < 2 min) · Lab (8GB GPU, 5–10 min) · Benchmark (8GB GPU, 20–30 min)
> **Est. Download:** ~36 MB · **Prerequisites:** None (Track 1 entry point)

## 1. Motivation

Supervised training from random initialization is the foundational model-creation protocol: given labeled pairs $(x_i, y_i)$, optimize all network parameters $\theta$ to minimize empirical risk on a task-specific loss.

Choose supervised training from scratch when:

- No pretrained backbone matches your input modality, domain, or latency/size budget.
- You need a compact, fast, deterministic baseline (here, a ~421K-parameter CNN on 28×28 grayscale images) before reaching for heavier transfer-learning pipelines.

**Tradeoff:** Complete architectural freedom and tiny footprint at the cost of requiring labeled data proportional to model capacity.

## 2. Math & Algorithm

For a batch of $B$ inputs with raw class logits $z_i = f_\theta(x_i) \in \mathbb{R}^C$ and ground-truth labels $y_i \in \{0, \dots, C-1\}$, multi-class cross-entropy minimizes the mean negative log-likelihood:

$$\mathcal{L}(\theta) = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(z_{i, y_i})}{\sum_{c=1}^{C} \exp(z_{i, c})} = -\frac{1}{B} \sum_{i=1}^{B} \left( z_{i, y_i} - \operatorname{logsumexp}(z_i) \right)$$

Parameters are updated with decoupled weight decay (**AdamW**):

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)$$

where $\eta_t$ follows a cosine annealing schedule from `lr` down to $0$ over `epochs`, and $\lambda$ is `weight_decay`.

**Key hyperparameters:**

- `lr`: Controls step size; too high causes divergence, too low stalls convergence within the epoch budget.
- `batch_size`: Balances gradient noise (regularization) against hardware utilization.
- `weight_decay`: Decoupled $L_2$ shrinkage preventing weight blow-up without interacting with Adam's adaptive denominator.

## 3. Workflow

```mermaid
flowchart TD
    A["prepare.py (online) — Fashion-MNIST"] --> B["Shared Cache (cache/)"]
    B --> C["run.py (offline FashionCNN)"]
    C --> D["Checkpoint (artifacts/supervised-training)"]
    D --> E["evaluate.py (offline test accuracy & F1)"]
    E --> F["JSON Manifest (results/supervised-training)"]
```

## 4. Glass-Box Walkthrough (`mechanism.py`)

`mechanism.py` (~75 lines of pure PyTorch) strips away datasets, data loaders, and `nn.Linear` wrappers to expose the exact training mechanics:

1. Synthesizes a 10-class Gaussian cluster problem (`64`-dim inputs).
2. Allocates explicit `nn.Parameter` matrices (`w1, b1, w2, b2`) with Kaiming-style scaling.
3. Implements `manual_cross_entropy` directly via `logits - torch.logsumexp(logits, dim=-1, keepdim=True)` and asserts it agrees with `F.cross_entropy` within `1e-6`.
4. Runs the raw 4-line update loop (`zero_grad` -> forward -> `backward` -> `step`) with `AdamW` and verifies that validation loss drops sharply while accuracy rises.

```bash
uv run python mechanism.py
```

Expected output:

```text
Initial val_loss=3.9386 val_acc=0.203
Final   val_loss=0.0000 val_acc=1.000 (F.cross_entropy=0.0000)
Glass-box supervised training check PASSED.
```

## 5. Running the Tiers

Run all commands from `protocols/creation/supervised-training/`:

```bash
# 1. Glass-box pure-PyTorch verification (no downloads required)
uv run python mechanism.py

# 2. Online asset download to shared cache (pinned MIT Fashion-MNIST)
uv run python prepare.py --config configs/smoke.yaml

# 3. Strictly offline training and evaluation (smoke tier, < 2 min on CPU)
HF_HUB_OFFLINE=1 uv run python run.py --config configs/smoke.yaml
HF_HUB_OFFLINE=1 uv run python evaluate.py --config configs/smoke.yaml
```

For longer runs on an 8GB GPU, swap `--config configs/smoke.yaml` for `configs/lab.yaml` or `configs/benchmark.yaml`. See [configs/production.md](configs/production.md) for multi-GPU scaling notes and memory math.

## 6. Expected Results

| Tier | Hardware Measured | Train Samples | Epochs | Test Loss | Test Accuracy | Test Macro-F1 | Train Wall Time | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Smoke** | CPU (x86_64, 20 threads) | 512 | 3 | `0.7829` | `70.31%` | `0.6974` | `0.42s` | `0 MB (CPU)` |
| **Lab** | RTX A2000 8GB GPU | 12,000 | 8 | `0.3101` | `89.75%` | `0.8983` | `4.86s` | `67.7 MB` |
| **Benchmark** | RTX A2000 8GB GPU | 54,000 | 15 | `0.2195` | `92.63%` | `0.9259` | `36.45s` | `67.7 MB` |

## 7. Failure Modes

- **Forgetting `model.eval()` during validation/test:** `BatchNorm2d` keeps updating running statistics and `Dropout` stays active, producing noisy and degraded test metrics. *Fix:* always call `model.eval()` under `@torch.no_grad()`.
- **Missing input normalization:** Passing raw `[0, 255]` pixel values into unscaled layers saturates activations and destabilizes initial gradients. *Fix:* scale to `[0, 1]` and standardize with dataset mean/std (`0.2860` / `0.3530`).
- **Forgetting `optimizer.zero_grad()`:** PyTorch accumulates `.grad` across steps by default, causing exploding effective step sizes. *Fix:* zero gradients cleanly at the start of every optimizer step.
- **Train/test leakage:** Computing normalization stats or selecting checkpoints on the held-out test split inflates reported accuracy. *Fix:* select checkpoints strictly on the validation split (`val_loss`) and touch `test` only inside `evaluate.py`.

## 8. Exercises

1. **Optimizer & decay ablation:** Edit `configs/lab.yaml` to set `weight_decay: 0.0` vs `weight_decay: 0.1` and compare `best_val_loss`, `test_accuracy`, and `test_macro_f1` in the generated JSON manifests.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Run `python3 scripts/compare_results.py` on the two manifests (save the first copy before overwriting `lab.json`). On Fashion-MNIST's 12k-sample `lab` slice, moderate weight decay (`0.01`) slightly narrows the train–val gap compared to `0.0`, while overly aggressive `0.1` can underfit within 8 epochs and drop `test_accuracy` by ~0.5–1.5 points.
   </details>

2. **Break `manual_cross_entropy`:** In `mechanism.py`, replace the numerically stable `logsumexp` formula with naive `torch.log(torch.exp(logits).sum(dim=-1))` and multiply `logits` by `100.0` to observe `NaN`/`Inf` overflow firsthand.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   In `float32`, $\exp(x)$ overflows to `inf` as soon as $x > 88.72$. Multiplying `logits` by `100.0` turns naive softmax into `inf / inf = nan`, whereas subtracting $\max(z)$ inside `torch.logsumexp` stays finite at any scale.
   </details>

3. **Architecture capacity sweep:** Halve and double the convolutional channel widths (`32/64` -> `16/32` and `64/128`) in `FashionCNN` and record the tradeoff between parameter count, `artifact_size_mb`, and `test_macro_f1`.

   <details markdown="1">
   <summary><strong>Hint &amp; Expected Outcome</strong></summary>

   Doubling channel widths multiplies conv parameters by ~4× (`artifact_size_mb` jumps from `~1.6 MB` to `~5–6 MB`), yields a modest `test_macro_f1` bump (~`+0.005–0.01`), and roughly doubles per-epoch wall time.
   </details>
