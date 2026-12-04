"""Download and verify pinned Qwen2.5-0.5B base model and GSM8K dataset into MODEL_PROTOCOLS_HOME."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def resolve_data_home() -> Path:
    return Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pinned Qwen2.5 and GSM8K assets.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = resolve_data_home() / "cache" / "huggingface"
    hf_cache.mkdir(parents=True, exist_ok=True)

    model_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            token=False,
        )
    )
    dataset_dir = Path(
        snapshot_download(
            repo_id=cfg["dataset_id"],
            repo_type="dataset",
            revision=cfg["dataset_revision"],
            cache_dir=str(hf_cache),
            allow_patterns=["main/*.parquet", "README.md"],
            token=False,
        )
    )

    weights = model_dir / "model.safetensors"
    train_pq = dataset_dir / "main" / "train-00000-of-00001.parquet"
    test_pq = dataset_dir / "main" / "test-00000-of-00001.parquet"
    if not weights.exists() or not train_pq.exists() or not test_pq.exists():
        raise FileNotFoundError("One or more expected cached files are missing after snapshot_download.")

    print(f"Model:    {cfg['model_id']} @ {cfg['model_revision'][:10]} ({cfg['model_license']})")
    print(f"  Cached: {model_dir} ({weights.stat().st_size / 1e6:.1f} MB safetensors)")
    print(f"Dataset:  {cfg['dataset_id']} @ {cfg['dataset_revision'][:10]} ({cfg['dataset_license']})")
    print(f"  Cached: {dataset_dir} (train {train_pq.stat().st_size / 1e6:.2f} MB, test {test_pq.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
