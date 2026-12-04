# Production Reference: LLM Post-Training Quantization

This document records how weight-only PTQ scales from `Qwen2.5-0.5B` to 7B–70B production serving stacks (vLLM, TensorRT-LLM, llama.cpp).

## Reference Configurations (7B–70B Scale)

| Setting | Local Benchmark (`Qwen2.5-0.5B`) | Production Reference (`Qwen2.5-7B` / `72B`) |
| --- | --- | --- |
| **Method** | `torchao` INT8 / INT4 weight-only | AWQ (W4A16), GPTQ (W4A16), FP8 (W8A8 on H100/Ada), or GGUF (`Q4_K_M`) |
| **Calibration Data** | Weight-only (zero calibration) | 128–512 domain-representative sequences (2,048 tokens) for AWQ/GPTQ/SmoothQuant |
| **Group Size** | `128` (INT4) / per-channel (INT8) | `128` (default accuracy/speed sweet spot) or `64` (higher fidelity) |
| **Serving Engine** | PyTorch / `torchao` | vLLM (Marlin INT4 kernel / FP8 Tensor Cores), TensorRT-LLM, or llama.cpp |
| **Target Hardware** | 1× 8GB GPU | 1× 24GB GPU (7B W4A16) or 2× 40–80GB GPU (72B W4A16) |

## Memory Math (Weight Footprint & Bandwidth)

Single-batch autoregressive decoding is **memory-bandwidth bound**: every generated token reads all model weights from VRAM once.

For a model with $P$ parameters and group size $g$ (with `fp16` scales = 2 bytes per group):

- **FP16 / BF16 baseline:** $2P$ bytes (`Qwen2.5-7B` $\approx 15.2\text{ GB}$; `Qwen2.5-72B` $\approx 145\text{ GB}$)
- **INT8 per-channel:** $1P + \text{negligible scales} \approx 1.01P$ bytes ($\approx 2\times$ reduction)
- **INT4 per-group ($g=128$):** $0.5P + \frac{2}{128}P = 0.516P$ bytes ($\approx 3.88\times$ reduction; `Qwen2.5-7B` drops from ~15.2 GB to ~4.0 GB excluding embeddings/LM head!)
- **Theoretical decode speedup:** Up to $2\times\text{–}3.5\times$ on small-batch decode when fused dequant-GEMV kernels (e.g., Marlin, TinyGEMM) eliminate memory-bandwidth stalls.

## Operational Considerations

- **Keep sensitive layers in high precision:** Embedding tables (`embed_tokens`), final projection (`lm_head`), and RMSNorm weights are typically left in `bf16`/`fp16` because they represent a small fraction of compute but high quantization sensitivity.
- **Calibration distribution matters for W4A16 / W8A8:** When using activation-aware methods (AWQ, GPTQ, SmoothQuant), calibrating on mismatched data (e.g., prose for a code model) can cause sharp task-accuracy drops even when WikiText perplexity looks flat.
- **Always measure task accuracy alongside perplexity:** Perplexity is smooth and fast, while downstream reasoning (e.g., GSM8K exact match) catches subtle degradation in long multi-step chains.
