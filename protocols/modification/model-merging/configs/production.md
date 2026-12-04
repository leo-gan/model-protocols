# Production Reference: Multi-Expert Model Merging (MergeKit Scale)

This document summarizes how CPU-streaming weight merging (`SLERP`, `TIES`, `DARE-TIES`) scales to 7B–70B multi-domain model soups (e.g., `mergekit`, Llama-3/Qwen2.5 model soups, reward-soup checkpoints).

## Method Comparison

| Method | Requires Base Anchor? | Max Parents | Core Idea | Best Use Case |
| --- | --- | --- | --- | --- |
| **Linear / Model Soup** | No | $N$ | Weighted average $\sum w_k \theta_k$ | Checkpoints along the same training trajectory (EMA / checkpoint averaging) |
| **SLERP** | No | `2` | Spherical interpolation preserving tensor $L_2$ norms | Blending two complementary peers (e.g., general chat + reasoning) |
| **TIES-Merging** | Yes ($\theta_{\text{base}}$) | $N$ | Trim small task-vector deltas, elect dominant sign, disjoint merge | Combining 2–8 fine-tunes from a shared base without sign cancellation |
| **DARE-TIES** | Yes ($\theta_{\text{base}}$) | $N$ | Random drop ($p \in [0.5, 0.9]$) + $\frac{1}{1-p}$ rescale before TIES | Reducing parameter interference across heavily fine-tuned specialists |

## Memory Math (Tensor-by-Tensor Streaming Merge)

Merging runs **purely on CPU with zero backward passes**:

- Loading two 70B `bf16` models naively into RAM requires `2 × 145 GB = 290 GB` RAM.
- Production tools (`mergekit`) stream **one tensor key at a time** from memory-mapped `safetensors` shards (`safe_open`), holding only a single layer matrix (`~100 MB`) in RAM at once — allowing a 70B merge on a 16 GB RAM CPU machine!

## Operational Considerations

- **Shared initialization is mandatory:** SLERP, TIES, and DARE assume all parent checkpoints descend from the exact same pretrained ancestor (linear mode connectivity); merging unrelated initializations collapses weights to noise.
- **Keep layerwise SLERP schedules flexible:** Production SLERP often varies $t$ across transformer depth (e.g., favoring Model A in early attention layers and Model B in late MLP layers).
- **Zero-cost multi-objective iteration:** Because a merge takes seconds on CPU with zero GPU training hours, teams routinely sweep `density`, `drop_rate`, and `scaling` across 10–20 candidates against a fast evaluation harness (`Protocol 4`).
