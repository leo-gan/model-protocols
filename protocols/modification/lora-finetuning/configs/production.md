# Production Reference: Multi-GPU LoRA Fine-Tuning

This document summarizes how the local `Qwen2.5-0.5B` LoRA protocol scales to 7B–70B models in production.

## Reference Hyperparameters (7B–14B Scale)

| Setting | Local Benchmark (`Qwen2.5-0.5B`) | Production Reference (`Qwen2.5-7B` / `14B`) |
| --- | --- | --- |
| **Base Parameters** | 494M | 7.6B–14.8B |
| **Hardware** | 1× 8GB GPU | 4–8× A100/H100 80GB (`FSDP` or `DeepSpeed ZeRO-2`) |
| **Precision** | `bf16` / `fp16` | `bf16` + FlashAttention-2 |
| **Target Modules** | Attention + MLP (`q,k,v,o,gate,up,down`) | All linear layers (`all-linear`) |
| **LoRA Rank / Alpha** | `r=16`, `alpha=32` | `r=16` to `r=64`, `alpha = 2 * r` |
| **Effective Batch Size** | 16 (seq len 384) | 64–256 (seq len 2,048–8,192 with sequence packing) |
| **Learning Rate** | `2e-4` (cosine) | `1e-4` to `2e-4` (5% warmup + cosine decay; ~10× higher than full SFT) |

## Memory Math (LoRA vs. Full SFT)

For a base model with $P$ frozen parameters and $P_{\text{LoRA}}$ trainable adapter parameters (typically $0.2\%\text{–}2\%$ of $P$):

- **Frozen base weights (`bf16`):** $2P$ bytes (no gradients, no optimizer states!)
- **LoRA weights + gradients + `fp32` AdamW states:** $\approx 16 P_{\text{LoRA}}$ bytes (negligible compared to $2P$)
- **Example (`Qwen2.5-7B`, $P = 7.6\text{B}$, $P_{\text{LoRA}} \approx 40\text{M}$):**
  - Full SFT static states: $\approx 18 \times 7.6\text{B} \approx 137\text{ GB}$ (requires multi-GPU sharding)
  - LoRA static states: $2 \times 7.6\text{B} + 16 \times 40\text{M} \approx 15.8\text{ GB}$ (fits on a single 24–40GB GPU before activations!)
- **Activations:** Still scales with `batch_size * seq_len * num_layers * hidden_dim`; enable gradient checkpointing to trade ~30% extra compute for massive activation savings.

## Operational Considerations

- **Merge for zero-latency serving:** Before deployment, call `model.merge_and_unload()` to fold $\frac{\alpha}{r}BA$ directly into $W$, incurring zero extra inference FLOPs.
- **Multi-tenant serving:** Keep adapters unmerged when serving dozens of task-specific adapters on top of one shared frozen base model (e.g., S-LoRA / vLLM dynamic LoRA).
- **Target module selection:** Adapting MLP projections (`gate_proj`, `up_proj`, `down_proj`) alongside attention projections noticeably closes the gap with full SFT on reasoning tasks like GSM8K.
