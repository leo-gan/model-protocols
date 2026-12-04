"""Offline post-training quantization (INT8/INT4 weight-only via torchao) on pinned Qwen2.5-0.5B."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

_DATA_HOME = Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()
os.environ["HF_HOME"] = str(_DATA_HOME / "cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
import yaml
from huggingface_hub import snapshot_download
from torchao.quantization import Int8WeightOnlyConfig, IntxWeightOnlyConfig, quantize_
from torchao.quantization.granularity import PerGroup
from transformers import AutoModelForCausalLM


def resolve_data_home() -> Path:
    return Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(device: torch.device) -> torch.dtype:
    # Keep native bfloat16 on CPU and Ampere+ CUDA so non-quantized embeddings stay compact on disk
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_transformer_linear(module: nn.Module, fqn: str) -> bool:
    """Quantize transformer nn.Linear projections while keeping lm_head in full precision."""
    return isinstance(module, nn.Linear) and fqn != "lm_head"


def build_quant_config(method: str, group_size: int):
    if method == "int8_weight_only":
        return Int8WeightOnlyConfig()
    if method == "int4_weight_only":
        return IntxWeightOnlyConfig(
            weight_dtype=torch.int4,
            granularity=PerGroup(group_size),
        )
    raise ValueError(f"Unsupported quant_method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize pinned Qwen2.5-0.5B offline via torchao.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    data_home = resolve_data_home()
    hf_cache = data_home / "cache" / "huggingface"
    artifact_dir = data_home / "artifacts" / "post-training-quantization" / cfg["tier"]
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    base_weights_file = model_dir / "model.safetensors"
    base_disk_mb = base_weights_file.stat().st_size / (1024**2)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()

    quantized_layers = sum(
        1 for name, mod in model.named_modules() if is_transformer_linear(mod, name)
    )
    qconfig = build_quant_config(cfg["quant_method"], int(cfg["group_size"]))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    quantize_(model, qconfig, filter_fn=is_transformer_linear)
    quant_wall_seconds = time.perf_counter() - start_time

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    out_path = artifact_dir / "quantized_state.pt"
    # Save state dict on CPU for portable offline reload
    cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, out_path)
    quant_disk_mb = out_path.stat().st_size / (1024**2)

    summary = {
        "tier": cfg["tier"],
        "device": str(device),
        "dtype": str(dtype),
        "quant_method": cfg["quant_method"],
        "group_size": int(cfg["group_size"]),
        "quantized_linear_layers": quantized_layers,
        "quant_wall_seconds": round(quant_wall_seconds, 3),
        "quant_peak_vram_mb": round(peak_vram_mb, 2),
        "base_disk_mb": round(base_disk_mb, 2),
        "quant_disk_mb": round(quant_disk_mb, 2),
        "disk_compression_ratio": round(base_disk_mb / max(quant_disk_mb, 1e-6), 3),
    }
    (artifact_dir / "quant_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"Quantized {quantized_layers} Linear layers ({cfg['quant_method']}) in {quant_wall_seconds:.2f}s"
    )
    print(
        f"Disk size: {base_disk_mb:.1f} MB -> {quant_disk_mb:.1f} MB "
        f"({summary['disk_compression_ratio']:.2f}x compression)"
    )
    print(f"Saved quantized state to {out_path}")


if __name__ == "__main__":
    main()
