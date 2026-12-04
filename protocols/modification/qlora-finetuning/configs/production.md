# Production Reference: Single-GPU & Multi-GPU QLoRA

This document explains how QLoRA enables fine-tuning 7B–70B models on consumer/workstation GPUs by combining 4-bit NormalFloat (`NF4`) frozen weights, double quantization, and `bf16` LoRA adapters.

## Reference Hyperparameters (7B–70B Scale)

| Setting | Local Benchmark (`Qwen2.5-0.5B`) | Production Reference (`Qwen2.5-7B` / `72B`) |
| --- | --- | --- |
| **Base Weight Storage** | 4-bit NF4 + double quant (`~0.52 B/param`) | 4-bit NF4 + double quant |
| **Compute Dtype** | `bf16` | `bf16` (Ampere+) or `fp16` (Turing/Volta) |
| **Hardware** | 1× 8GB GPU | 1× 8–12GB GPU (`7B`!), 1× 48GB GPU (`72B`!) |
| **LoRA Rank / Target Modules** | `r=16`, `alpha=32`, all-linear | `r=16..64`, `alpha=2*r`, all-linear (`q,k,v,o,gate,up,down`) |
| **Optimizer** | `PagedAdamW8bit` / `AdamW` | `PagedAdamW8bit` (offloads optimizer page spikes to CPU RAM) |
| **Effective Batch Size** | 16 (`seq_len=384`) | 32–128 (`seq_len=2,048–4,096`) |
| **Learning Rate** | `2e-4` (cosine) | `1e-4` to `2e-4` (`7B`), `5e-5` to `1e-4` (`70B`) |

## Memory Math (Why QLoRA Unlocks 7B on 8GB and 70B on 48GB)

For a model with $P$ parameters and NF4 block size $B = 64$:

- **4-bit NF4 weights:** $0.5P$ bytes
- **Without double quantization (`fp32` scale per 64 weights):** $\frac{32}{64} = 0.50\text{ bits/param}$
- **With double quantization (`fp8`/`int8` scales + second-level `fp32` scale per 256 blocks):** $\frac{8}{64} + \frac{32}{64 \times 256} \approx 0.127\text{ bits/param}$ (saves **0.373 bits/param**, i.e., **~3.3 GB** on a 70B model!)
- **Example (`Qwen2.5-7B`, $P = 7.6\text{B}$):**
  - Full SFT (`fp32` AdamW): `~122 GB`
  - `bf16` LoRA: `~15.8 GB` (does not fit on an 8GB GPU!)
  - **QLoRA (NF4 + double quant):** `~4.3 GB` static + `~1.8 GB` checkpointed activations $\approx$ **`~6.1 GB` peak VRAM** — fits on a single 8GB GPU!

## Operational Considerations

- **De-quantization compute overhead:** QLoRA trades ~25–40% slower step times (dequantizing 4-bit weights to `bf16` on every forward/backward matmul) for a ~3× reduction in base weight VRAM.
- **Merging after QLoRA:** Do **not** merge adapters directly into the 4-bit quantized weights (`merge_and_unload()` on a 4-bit model introduces double-rounding error). Instead, reload the original `bf16` base checkpoint, attach the trained LoRA adapter, and merge in `bf16` (then optionally re-quantize with PTQ).
