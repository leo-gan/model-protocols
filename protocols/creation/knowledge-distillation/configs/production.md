# Production Reference: LLM Knowledge Distillation

This document outlines how offline top-$K$ logit distillation (`Qwen2.5-1.5B -> 0.5B`) scales to production frontier-to-edge distillation pipelines (e.g., `72B -> 7B` or `405B -> 8B`, Gemma 2, Llama 3.2).

## Reference Configurations (Large Scale)

| Setting | Local Benchmark (`1.5B -> 0.5B`) | Production Reference (`72B -> 7B` / `3B`) |
| --- | --- | --- |
| **Teacher Serving** | Single offline pass on 8GB GPU (`~3.1 GB` VRAM) | vLLM / SGLang multi-GPU cluster precomputing top-$K$ log-probs (`K=64..128`) |
| **Student Update** | LoRA adapter (`r=16`) | Full-parameter student training (often during continued pretraining + SFT) |
| **Loss Formulation** | Forward KL on top-$K$ teacher support + hard CE | Forward KL, Reverse KL (mode-seeking), or Jensen–Shannon Divergence |
| **Temperature ($T$)** | `2.0` | `1.0` to `2.0` (higher $T$ softens peaked teacher distributions) |
| **Vocabulary Alignment** | Shared `Qwen2.5` tokenizer (`151,936`) | Shared tokenizer required for logit KD; otherwise sequence-level (synthetic data) KD |

## Memory & Storage Math (Why Top-$K$ Caching Works)

For a `151,936`-token vocabulary, storing dense `fp16` teacher logits costs `304 KB` **per token** (`~300 GB` for 1M tokens!).

- **Top-$K$ sparse caching ($K = 64$, `int32` indices + `fp16` logits):**
  $$(4 + 2) \times 64 = 384\text{ bytes/token} \quad (\approx 790\times\text{ smaller than dense logits!})$$
  Because >99.5% of probability mass in a converged LLM lies inside the top 64 tokens, top-$K$ caching captures nearly all teacher dark knowledge while allowing teacher and student to run in completely separate VRAM phases.

## Operational Considerations

- **Forward KL vs. Reverse KL:** Forward KL ($\text{KL}(p_T \| p_S)$) is *mean-seeking* (encourages student to cover all modes of the teacher); Reverse KL ($\text{KL}(p_S \| p_T)$) is *mode-seeking* (prevents student from spreading mass onto unlikely tokens when capacity is much smaller than the teacher).
- **On-policy (GKD) distillation:** Sampling trajectories from the *student* and scoring them with the teacher closes the train–inference exposure bias gap on multi-step reasoning tasks.
