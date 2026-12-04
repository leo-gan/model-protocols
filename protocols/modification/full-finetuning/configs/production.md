# Production Reference: Multi-GPU Full Fine-Tuning (SFT)

This document records how full-parameter SFT scales from a single-GPU `Qwen2.5-0.5B` run (using memory-efficient `Adafactor` to fit inside 8GB VRAM) to production multi-GPU clusters running 7B–70B checkpoints.

## Reference Hyperparameters (7B–70B Scale)

| Setting | Local Benchmark (`Qwen2.5-0.5B`) | Production Reference (`Qwen2.5-7B` / `72B`) |
| --- | --- | --- |
| **Trainable Parameters** | 100% (`494M`) | 100% (`7.6B–72.7B`) |
| **Hardware** | 1× 8GB GPU | 8× H100 80GB (`7B`, FSDP2) or 64× H100 (`72B`, FSDP2 + TP) |
| **Precision** | `fp32` master weights + `bf16` autocast | `bf16` forward/backward + `fp32` master weights (FSDP mixed precision) |
| **Optimizer** | `Adafactor` (factored 2nd moment, ~20 MB state) | `AdamW` ($\beta_1=0.9, \beta_2=0.95$, sharded across GPUs via ZeRO-3 / FSDP) |
| **Effective Batch Size** | 16 (`seq_len=384`) | 128–512 (`seq_len=4,096–16,384` with sequence packing) |
| **Learning Rate** | `5e-4` (Adafactor RMS-scaled $\approx 1.5\times 10^{-5}$) | `5e-6` to `2e-5` (5% linear warmup + cosine decay to 0) |
| **Epochs** | 2 | 1–3 (monitor validation loss closely to avoid catastrophic forgetting) |

## Memory Math: Why Optimizer Choice Dominates Full SFT

For $P$ trainable parameters:

- **Mixed-precision `AdamW` (`fp32` master weights + `fp32` grads + `fp32` $m_t, v_t$):**
  $$4P + 4P + 8P = 16P\text{ bytes} \quad (+2P\text{ `bf16` param copy if materialized} = 18P\text{ bytes})$$
  - On `Qwen2.5-0.5B` ($P = 494\text{M}$): $16P \approx 7.9\text{ GB}$ — already exceeds an 8GB GPU (`7.66 GiB` usable) before activations!
  - On `Qwen2.5-7B` ($P = 7.6\text{B}$): $16P \approx 122\text{ GB}$ — requires sharding across multiple 80GB GPUs.
- **Mixed-precision `Adafactor` (`fp32` weights + `fp32` grads + factored row/col 2nd moment):**
  $$4P + 4P + O(\sqrt{P}) \approx 8P\text{ bytes}$$
  - On `Qwen2.5-0.5B`: $\approx 3.96\text{ GB}$ static state, leaving >3.5 GB headroom for activations with activation checkpointing on an 8GB GPU!

## Operational Considerations

- **Full-checkpoint storage cost:** Every saved checkpoint duplicates the full model weights (`~942 MB` for 0.5B; `~15 GB` for 7B in `bf16`), versus `8–34 MB` for a LoRA adapter.
- **Catastrophic forgetting:** Updating 100% of weights shifts general capabilities much faster than LoRA; production SFT mixes 10–30% general instruction replay data alongside domain-specific targets.
- **Gradient clipping & warmup:** Full SFT is far more sensitive to early gradient spikes than LoRA; keep `max_grad_norm=1.0` and warm up learning rate for 5–10% of steps.
