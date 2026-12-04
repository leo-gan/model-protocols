# Production Reference: Preference Alignment (DPO / GRPO)

This document summarizes how single-GPU LoRA-shared-reference DPO scales to production post-training alignment pipelines.

## Reference Hyperparameters (7B–70B Scale)

| Setting | Local Benchmark (`Qwen2.5-0.5B`) | Production Reference (`Qwen2.5-7B` / `72B`) |
| --- | --- | --- |
| **Starting Checkpoint** | Base or SFT checkpoint | Always start from an SFT-warmed model so $\pi_{\text{ref}}$ sits in-distribution |
| **Reference Model Strategy** | LoRA `disable_adapter()` (0 extra weight copies) | Precomputed offline reference log-probs OR sharded frozen $\pi_{\text{ref}}$ |
| **$\beta$ (KL Temperature)** | `0.1` | `0.05–0.1` (higher $\beta$ = tighter tether to $\pi_{\text{ref}}$) |
| **Learning Rate** | `5e-5` (LoRA) | `5e-7` to `5e-6` (Full DPO) or `1e-5` to `5e-5` (LoRA DPO) |
| **Effective Batch Size** | 16 pairs (`32` sequences) | 64–256 pairs (`128–512` sequences) |
| **Epochs** | 2 | **1 epoch** (DPO overfits rapidly; reward margins explode if over-trained) |

## Memory Math (Why LoRA-Shared Reference Saves 50% Model VRAM)

Naive full-parameter DPO keeps **both** $\pi_\theta$ and frozen $\pi_{\text{ref}}$ in VRAM simultaneously, doubling static weight footprint and running **4 forward passes per step** (`policy_chosen`, `policy_rejected`, `ref_chosen`, `ref_rejected`).

- **With PEFT LoRA:** Base weights are frozen ($W_0$), so $\pi_{\text{ref}}(y|x)$ is literally the forward pass with `model.disable_adapter()` — zero second copy of $W_0$!
- **With precomputed reference log-probs (large-scale production):** Compute $(\log \pi_{\text{ref}}(y_w|x), \log \pi_{\text{ref}}(y_l|x))$ once offline across the preference dataset and drop $\pi_{\text{ref}}$ completely during training.

## Operational Considerations

- **Monitor BOTH chosen and rejected log-probs separately:** A notorious DPO failure mode is *likelihood displacement*, where **both** $\log \pi_\theta(y_w|x)$ and $\log \pi_\theta(y_l|x)$ drop simultaneously — reward margin rises while actual generation quality collapses!
- **When to move to Online RL (GRPO / PPO):** Offline DPO learns from a static dataset of pairs; for verifiable domains (math/code), on-policy methods like GRPO sample fresh completions from the current policy and reinforce verified reasoning chains.
