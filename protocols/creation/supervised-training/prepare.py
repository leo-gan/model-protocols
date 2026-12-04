"""Download and verify pinned Fashion-MNIST dataset into MODEL_PROTOCOLS_HOME."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def resolve_data_home() -> Path:
    return Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pinned Fashion-MNIST assets.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = resolve_data_home() / "cache" / "huggingface"
    hf_cache.mkdir(parents=True, exist_ok=True)

    snapshot_dir = Path(
        snapshot_download(
            repo_id=cfg["dataset_id"],
            repo_type="dataset",
            revision=cfg["dataset_revision"],
            cache_dir=str(hf_cache),
            token=False,
        )
    )

    train_pq = snapshot_dir / "fashion_mnist" / "train-00000-of-00001.parquet"
    test_pq = snapshot_dir / "fashion_mnist" / "test-00000-of-00001.parquet"
    if not train_pq.exists() or not test_pq.exists():
        raise FileNotFoundError(f"Expected parquet files missing in {snapshot_dir}")

    print(f"Dataset:  {cfg['dataset_id']} ({cfg['dataset_license']})")
    print(f"Revision: {cfg['dataset_revision']}")
    print(f"Cached:   {snapshot_dir}")
    print(f"Train PQ: {train_pq.stat().st_size / 1e6:.2f} MB")
    print(f"Test PQ:  {test_pq.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
