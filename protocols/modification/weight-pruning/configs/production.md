# Production Reference: Structured, Semi-Structured (2:4), and Unstructured Pruning

This document compares how weight pruning scales to production LLM compression workflows (NVIDIA Minitron, SparseGPT, Wanda, 2:4 Tensor Core sparsity) alongside Post-Training Quantization.

## Pruning Paradigms at a Glance

| Paradigm | What Gets Removed | Real Dense Speedup? | Typical Sparsity Without Healing | Post-Pruning Recovery |
| --- | --- | --- | --- | --- |
| **Unstructured (Magnitude / Wanda)** | Arbitrary individual weights (`0.0`) | No (needs sparse storage/kernels) | `30–50%` | Optional light LoRA/SFT recovery |
| **Semi-Structured (`2:4` N:M)** | Exactly 2 of every 4 adjacent weights | **Yes** (`~1.5–1.8×` on Ampere+ Sparse Tensor Cores) | `50%` fixed | Light recovery SFT/KD recommended |
| **Structured (MLP width / Depth / Heads)** | Entire neurons, attention heads, or layers | **Yes** (smaller dense matrices everywhere!) | `15–25%` before sharp PPL climb | **Required** at >20% (Minitron: prune + distill!) |

## Memory & FLOP Math (Structured SwiGLU Pruning)

In a Qwen2 transformer block with hidden size $d$ (`896` for 0.5B) and MLP intermediate width $m$ (`4,864` for 0.5B), the SwiGLU MLP holds $3 d m$ parameters per layer (`3 * 896 * 4864 * 24 = 313.8M` params = **63.5%** of the entire model!).

- Pruning `20%` of MLP intermediate neurons (`4,864 -> 3,892`) physically deletes **`62.7M` parameters (`~125 MB` in `bf16`)** and cuts MLP GEMM FLOPs by `20%` across every serving engine with zero custom kernels.
- Contrast with **PTQ (`post-training-quantization`)**: PTQ preserves `100%` of weights at lower bitwidth (`~1.56×–3.8×` smaller with tiny PPL loss at INT8), while structured pruning shrinks the compute graph directly and composes cleanly *with* quantization + distillation (the **Minitron** recipe: prune -> distill -> quantize).

## Operational Considerations

- **Always prune with activation-aware importance (`|W| * ||X||_2`):** Transformers carry emergent outlier activation channels; naive magnitude pruning (`|W|`) zeroes small weights sitting on massive activation channels and destroys outputs.
- **Pair structured pruning with brief distillation healing:** Even 500–2,000 steps of teacher-student distillation (`Protocol 8`) after structured pruning recovers most of the perplexity jump while keeping the smaller, faster architecture permanently.
