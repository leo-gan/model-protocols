# Production Reference: Large-Scale Supervised Training

This document records how the local `FashionCNN` supervised protocol scales to production multi-GPU training (e.g., ImageNet-scale classification with ResNet-50 / ConvNeXt / ViT).

## Reference Hyperparameters (ImageNet-1K Scale)

| Setting | Local Benchmark (`FashionCNN`) | Production Reference (ConvNeXt-Small / ResNet-50) |
| --- | --- | --- |
| **Parameters** | ~421K | 25M–50M |
| **Input Resolution** | 28×28×1 | 224×224×3 |
| **Hardware** | 1× 8GB GPU | 8× A100/H100 80GB (`torchrun` DDP) |
| **Precision** | `fp32` | Mixed precision `bf16` (`torch.amp.autocast`) |
| **Global Batch Size** | 128 | 1,024–4,096 (128–512 per GPU) |
| **Optimizer** | AdamW (`lr=2e-3`, `wd=1e-2`) | AdamW (`lr=4e-3`, `wd=5e-2`) + linear warmup + cosine decay |
| **Regularization** | Dropout (`0.25`) | RandAugment, Mixup, CutMix, Label Smoothing (`0.1`), EMA weights |
| **Epochs** | 15 | 90–300 |

## Memory Math (AdamW in Mixed Precision)

For a model with $P$ parameters trained with `bf16` activations and `fp32` master weights + AdamW states:

- **Model weights (`fp32` master + `bf16` copy):** $4P + 2P = 6P$ bytes
- **Gradients (`bf16` or `fp32`):** $2P$ to $4P$ bytes
- **AdamW moments ($m_t, v_t$ in `fp32`):** $8P$ bytes
- **Static state total:** $\approx 16P\text{–}18P$ bytes (e.g., ~0.9 GB for a 50M-param model before activations)
- **Activations:** Scales linearly with micro-batch size, spatial resolution, and depth; dominates VRAM on high-resolution images and is bounded via micro-batching or activation checkpointing.

## Operational Considerations

- **Data pipeline bottleneck:** Use sharded WebDataset / Parquet storage, pinned host memory (`pin_memory=True`), and `num_workers >= 4` per GPU so GPUs do not starve waiting on JPEG decode.
- **Reproducibility vs. throughput:** Production runs usually disable `torch.use_deterministic_algorithms(True)` for cuDNN autotuning (`cudnn.benchmark = True`) and track dataset/code versions via immutable run manifests.
- **Checkpointing:** Save optimizer + scheduler + RNG state alongside model weights every $N$ epochs to survive spot/preemptible node interruptions.
