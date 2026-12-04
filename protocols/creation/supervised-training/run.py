"""Offline structured supervised CNN training on pinned Fashion-MNIST."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

# Enforce strictly offline execution and route all HF caches into MODEL_PROTOCOLS_HOME
_DATA_HOME = Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()
os.environ["HF_HOME"] = str(_DATA_HOME / "cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, TensorDataset

FASHION_MEAN = 0.2860
FASHION_STD = 0.3530


def resolve_data_home() -> Path:
    return Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FashionCNN(nn.Module):
    """Compact 2-block CNN (~421K params) calibrated for fast CPU smoke and 8GB GPU runs."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_fashion_tensors(
    dataset_id: str, revision: str, hf_cache: Path, split: str, max_samples: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    snapshot_dir = Path(
        snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    pq_file = snapshot_dir / "fashion_mnist" / f"{split}-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files={split: str(pq_file)}, split=split)
    if max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    images = np.stack([np.asarray(img, dtype=np.float32) / 255.0 for img in ds["image"]])
    images = (images - FASHION_MEAN) / FASHION_STD
    x = torch.from_numpy(images).unsqueeze(1)  # (N, 1, 28, 28)
    y = torch.tensor(ds["label"], dtype=torch.long)
    return x, y


@torch.no_grad()
def evaluate_split(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        logits = model(bx)
        total_loss += criterion(logits, by).item() * by.size(0)
        total_correct += (logits.argmax(dim=-1) == by).sum().item()
        total_count += by.size(0)
    return total_loss / total_count, total_correct / total_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FashionCNN offline on pinned Fashion-MNIST.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])

    data_home = resolve_data_home()
    hf_cache = data_home / "cache" / "huggingface"
    artifact_dir = data_home / "artifacts" / "supervised-training" / cfg["tier"]
    artifact_dir.mkdir(parents=True, exist_ok=True)

    total_train_needed = int(cfg["train_samples"]) + int(cfg["val_samples"])
    x_all, y_all = load_fashion_tensors(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "train", total_train_needed, int(cfg["seed"])
    )
    n_train = int(cfg["train_samples"])
    train_ds = TensorDataset(x_all[:n_train], y_all[:n_train])
    val_ds = TensorDataset(x_all[n_train : n_train + int(cfg["val_samples"])], y_all[n_train : n_train + int(cfg["val_samples"])])

    g = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False)

    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs"]))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    best_val_loss = float("inf")
    best_val_acc = 0.0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * by.size(0)
            seen += by.size(0)
        scheduler.step()

        train_loss = running_loss / seen
        val_loss, val_acc = evaluate_split(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch={epoch:02d}/{cfg['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            torch.save(model.state_dict(), artifact_dir / "model.pt")

    wall_seconds = time.perf_counter() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    param_count = sum(p.numel() for p in model.parameters())

    summary = {
        "tier": cfg["tier"],
        "device": str(device),
        "param_count": param_count,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 6),
        "train_wall_seconds": round(wall_seconds, 3),
        "train_peak_vram_mb": round(peak_vram_mb, 2),
        "history": history,
    }
    (artifact_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved best checkpoint to {artifact_dir / 'model.pt'} ({wall_seconds:.2f}s, params={param_count:,})")


if __name__ == "__main__":
    main()
