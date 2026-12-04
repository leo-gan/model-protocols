"""Offline evaluation of trained FashionCNN checkpoint with JSON manifest output."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

_DATA_HOME = Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()
os.environ["HF_HOME"] = str(_DATA_HOME / "cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import datasets
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from run import FashionCNN, load_fashion_tensors, resolve_data_home, resolve_device, seed_everything


def git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def macro_f1_score(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 10) -> float:
    f1s: list[float] = []
    for cls in range(num_classes):
        tp = ((preds == cls) & (targets == cls)).sum().item()
        fp = ((preds == cls) & (targets != cls)).sum().item()
        fn = ((preds != cls) & (targets == cls)).sum().item()
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FashionCNN offline on held-out test split.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])

    data_home = resolve_data_home()
    hf_cache = data_home / "cache" / "huggingface"
    artifact_dir = data_home / "artifacts" / "supervised-training" / cfg["tier"]
    result_path = data_home / "results" / "supervised-training" / f"{cfg['tier']}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_path = artifact_dir / "model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run run.py first.")

    train_summary = {}
    summary_path = artifact_dir / "train_summary.json"
    if summary_path.exists():
        train_summary = json.loads(summary_path.read_text())

    x_test, y_test = load_fashion_tensors(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "test", int(cfg["test_samples"]), int(cfg["seed"])
    )
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=int(cfg["batch_size"]), shuffle=False)

    model = FashionCNN().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    criterion = nn.CrossEntropyLoss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    total_loss = 0.0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for bx, by in test_loader:
        bx, by = bx.to(device), by.to(device)
        logits = model(bx)
        total_loss += criterion(logits, by).item() * by.size(0)
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_targets.append(by.cpu())

    eval_wall_seconds = time.perf_counter() - start_time
    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)

    test_loss = total_loss / len(targets)
    test_acc = (preds == targets).float().mean().item()
    test_macro_f1 = macro_f1_score(preds, targets, num_classes=10)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    manifest = {
        "protocol": "supervised-training",
        "category": "creation",
        "tier": cfg["tier"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_sha(),
        "seed": int(cfg["seed"]),
        "device": str(device),
        "dataset_id": cfg["dataset_id"],
        "dataset_revision": cfg["dataset_revision"],
        "dataset_license": cfg["dataset_license"],
        "library_versions": {
            "torch": torch.__version__,
            "datasets": datasets.__version__,
            "numpy": np.__version__,
        },
        "artifact_size_mb": round(ckpt_path.stat().st_size / (1024**2), 3),
        "train_wall_seconds": train_summary.get("train_wall_seconds"),
        "train_peak_vram_mb": train_summary.get("train_peak_vram_mb"),
        "eval_wall_seconds": round(eval_wall_seconds, 3),
        "eval_peak_vram_mb": round(peak_vram_mb, 2),
        "metrics": {
            "best_val_loss": train_summary.get("best_val_loss"),
            "best_val_acc": train_summary.get("best_val_acc"),
            "test_loss": round(test_loss, 6),
            "test_accuracy": round(test_acc, 6),
            "test_macro_f1": round(test_macro_f1, 6),
            "test_samples": len(targets),
        },
    }
    result_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"test_loss={test_loss:.4f} test_accuracy={test_acc:.4f} test_macro_f1={test_macro_f1:.4f}")
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
