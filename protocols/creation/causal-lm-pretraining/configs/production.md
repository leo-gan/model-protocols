# Production Scaling Notes: Causal LM Pretraining

This protocol trains a modern decoder-only Transformer (RMSNorm + RoPE + SwiGLU + weight tying) from random initialization on a single GPU. At frontier production scale (1B–70B+ parameters, 1T–15T+ tokens), the same next-token cross-entropy objective runs with substantial systems and data engineering upgrades:

## 1. Compute-Optimal & Overtrained Scaling Laws
- **Chinchilla compute-optimal ratio:** ~20 tokens per parameter ($D \approx 20 N$) minimizes training loss for a fixed FLOP budget.
- **Inference-optimal overtraining:** Production open-weights models (Llama-3 8B on 15T tokens, Qwen2.5 0.5B–72B on 18T tokens) train 100×–1,000× past Chinchilla-optimal so smaller models absorb more knowledge and run cheaply at inference time.
- **Warmup-Stable-Decay (WSD) schedule:** Replace a single fixed-horizon cosine schedule with constant LR followed by a fast decay cooldown over the final 10–15% of tokens, allowing training to resume or extend cleanly without re-warming.

## 2. Distributed Parallelism (3D Parallelism)
- **Data / ZeRO / FSDP2:** Shard optimizer states, gradients, and parameters across GPUs (`torch.distributed.fsdp` or DeepSpeed ZeRO-3) with overlapped all-gather and reduce-scatter.
- **Tensor & Sequence Parallelism (TP/SP):** Split attention heads and SwiGLU projections across NVLink-connected GPUs within a node (Megatron-LM / TorchTitan) when a single layer's activations exceed VRAM.
- **Pipeline & Context Parallelism (PP/CP):** Partition layers across nodes and split long sequences (32k–128k context) via Ring Attention during long-context mid-training.

## 3. Kernel, Precision & Stability Engineering
- **Mixed precision:** `bf16` or `fp8` (Hopper/Blackwell TransformerEngine) forward/backward with `fp32` master weights and gradient accumulation.
- **Fused kernels:** FlashAttention-2/3, fused RMSNorm, fused RoPE, and chunked cross-entropy (`liger-kernel`) to avoid materializing the huge `[B, T, V]` fp32 logit tensor.
- **Stability guardrails:** QK-Norm or z-loss regularization ($\alpha \log^2 Z$), monitoring global gradient norm spikes, and automated checkpoint rollback on NaN/divergence.

## 4. Production Data Pipeline
- Run multi-stage curation (Protocol 11: language ID, MinHashLSH global dedup, classifier quality filtering, benchmark decontamination) into memory-mapped binary token shards (`uint16`/`uint32`) with deterministic document-boundary attention masks (`varlen` FlashAttention) so cross-document tokens never leak attention.
