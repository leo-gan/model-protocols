"""Download and verify pinned GSM8K dataset into MODEL_PROTOCOLS_HOME for offline curation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paths import hf_cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pinned GSM8K dataset for curation.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = hf_cache_dir()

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

    train_pq = dataset_dir / "main" / "train-00000-of-00001.parquet"
    test_pq = dataset_dir / "main" / "test-00000-of-00001.parquet"
    if not train_pq.exists() or not test_pq.exists():
        raise FileNotFoundError("Expected cached GSM8K train/test parquet files missing.")

    print(f"Dataset:  {cfg['dataset_id']} @ {cfg['dataset_revision'][:10]} ({cfg['dataset_license']})")
    print(f"  Cached: {dataset_dir} (train {train_pq.stat().st_size / 1e6:.2f} MB, test {test_pq.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
