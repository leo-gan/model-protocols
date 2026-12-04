# Learning Path & Protocol Decision Guide

This course contains 12 self-contained protocols. While every protocol can be executed independently, studying them in **four progressive tracks** builds intuition smoothly from raw PyTorch training loops to post-training adaptation, compression, alignment, and from-scratch pretraining.

## 1. Recommended Study Sequence

```mermaid
flowchart TD
    T1["Track 1: Foundations — Supervised Training (P1) -> Eval Harness (P4) -> Dataset Curation (P11)"] --> T2["Track 2: Adaptation & Alignment — LoRA (P2) -> Full SFT (P5) -> QLoRA (P6) -> DPO (P7)"]
    T2 --> T3["Track 3: Compression & Merging — PTQ (P3) -> Weight Pruning (P9) -> Distillation (P8) -> Model Merging (P10)"]
    T3 --> T4["Track 4: From-Scratch Foundation — Causal LM Pretraining (P12)"]
```

| Track | Protocols | Core Skills Unlocked | Est. Hands-On Time (Lab Tier) |
| --- | --- | --- | ---: |
| **1. Foundations** | [1. Supervised Training](../protocols/creation/supervised-training/README.md) → [4. Evaluation Harness](../protocols/supporting/evaluation-harness/README.md) → [11. Dataset Curation](../protocols/supporting/dataset-curation/README.md) | Raw backprop vs. structured loops, token-weighted NLL, Wilson 95% CIs, MinHashLSH dedup, $n$-gram decontamination | ~45 min |
| **2. Adaptation & Alignment** | [2. LoRA](../protocols/modification/lora-finetuning/README.md) → [5. Full SFT](../protocols/modification/full-finetuning/README.md) → [6. QLoRA](../protocols/modification/qlora-finetuning/README.md) → [7. DPO](../protocols/modification/dpo-alignment/README.md) | Low-rank adapters, `fp32` master weights + `Adafactor` VRAM math, 4-bit NF4 double quantization, reward-model-free preference optimization | ~90 min |
| **3. Compression & Synthesis** | [3. PTQ](../protocols/modification/post-training-quantization/README.md) → [9. Weight Pruning](../protocols/modification/weight-pruning/README.md) → [8. Distillation](../protocols/creation/knowledge-distillation/README.md) → [10. Model Merging](../protocols/modification/model-merging/README.md) | Grouped INT8/INT4 quantization, Wanda activation-aware & structured MLP pruning, top-$K$ teacher logit transfer, SLERP/TIES/DARE-TIES merging | ~75 min |
| **4. Foundation Creation** | [12. Causal LM Pretraining](../protocols/creation/causal-lm-pretraining/README.md) | Byte-Level BPE training, causal masking invariants, `RMSNorm + RoPE + SwiGLU`, tokenizer-invariant bits-per-byte (`BPB`) | ~45 min |

## 2. Engineering Decision Guide: Which Protocol Should I Pick?

Before training anything, match your **bottleneck** (data, VRAM, latency, or licensing) to the right protocol:

```mermaid
flowchart TD
    Q1{"Starting from an existing base model?"} -->|No: custom tokenizer or domain| P12["Causal LM Pretraining (P12) or Supervised Training (P1)"]
    Q1 -->|Yes| Q2{"Have training data for target behavior?"}
    Q2 -->|No, but have 2+ same-base specialists| P10["Model Merging: SLERP / TIES / DARE-TIES (P10)"]
    Q2 -->|No, need smaller or faster deployment| Q3{"Primary bottleneck?"}
    Q3 -->|Disk size & memory bandwidth| P3["Post-Training Quantization: INT8 / INT4 (P3)"]
    Q3 -->|Actual parameter count & MLP width| P9["Structured / Wanda Weight Pruning (P9)"]
    Q2 -->|Yes: preference pairs chosen vs rejected| P7["DPO Alignment (P7)"]
    Q2 -->|Yes: have a stronger teacher model| P8["Knowledge Distillation (P8)"]
    Q2 -->|Yes: supervised task pairs| Q4{"VRAM & artifact budget?"}
    Q4 -->|Tightest VRAM, tiny adapter| P6["QLoRA 4-bit NF4 (P6)"]
    Q4 -->|Balanced VRAM, multi-tenant adapters| P2["LoRA Fine-Tuning (P2)"]
    Q4 -->|Max adaptation capacity, single specialist| P5["Full Fine-Tuning with Adafactor (P5)"]
```

### Quick Constraint Matrix

| If your primary goal is... | Start with | Why | Watch out for |
| --- | --- | --- | --- |
| **Verify data hygiene before training** | [Dataset Curation](../protocols/supporting/dataset-curation/README.md) | Catches duplicates and test-set $n$-gram leaks before they corrupt eval metrics | Over-aggressive short $n$-grams (`n <= 4`) dropping valid rows |
| **Establish trustworthy before/after metrics** | [Evaluation Harness](../protocols/supporting/evaluation-harness/README.md) | Token-weighted NLL + Wilson 95% CI + per-example failure traces | Judging small `n=32` exact-match shifts inside CI noise |
| **Fast, low-risk domain adaptation** | [LoRA Fine-Tuning](../protocols/modification/lora-finetuning/README.md) | ~`8–34 MB` adapter, `~2.7 GB` VRAM, zero base-weight drift | Under-scaling `alpha/r` or targeting too few projections |
| **Maximum adaptation quality on 8GB VRAM** | [Full Fine-Tuning](../protocols/modification/full-finetuning/README.md) | Updates 100% of parameters (`fp32` master + `bf16` + `Adafactor`) | Pure `bf16` weight underflow or `fp32` AdamW OOM |
| **Adapt larger models on tight VRAM** | [QLoRA Fine-Tuning](../protocols/modification/qlora-finetuning/README.md) | 4-bit NF4 base + double quantization cuts base weights ~3.9× | Slower dequantize-per-step throughput vs. `bf16` LoRA |
| **Transfer larger-model capability to 0.5B** | [Knowledge Distillation](../protocols/creation/knowledge-distillation/README.md) | Offline top-64 teacher logit cache fits `1.5B -> 0.5B` inside `~3.2 GB` VRAM | Missing $T^2$ gradient scaling on soft-target KL loss |
| **Steer tone/safety from preference pairs** | [DPO Alignment](../protocols/modification/dpo-alignment/README.md) | LoRA-toggle reference trick removes the 2nd reference model copy | Over-large `lr` causing reward margin explosion / collapse |
| **Shrink checkpoint without retraining** | [PTQ](../protocols/modification/post-training-quantization/README.md) or [Weight Pruning](../protocols/modification/weight-pruning/README.md) | PTQ cuts size `1.55×` in seconds; structured MLP pruning removes real FLOPs | Unstructured zeros don't speed up dense kernels; per-tensor INT4 spikes PPL |
| **Combine 2+ same-base specialists for free** | [Model Merging](../protocols/modification/model-merging/README.md) | TIES / DARE-TIES can beat both parents in `~20s` on CPU | Merging checkpoints that drifted out of the shared basin (`cos < 0.95`) |

## 3. Day-1 Environment Check

Before starting Track 1, run the zero-dependency preflight script from the repository root:

```bash
python3 scripts/check_env.py
```

See [Reference Environment](reference-environment.md) for installation details and [Capstone Pipeline](capstone-pipeline.md) to see how these standalone protocols compose into a production workflow.
