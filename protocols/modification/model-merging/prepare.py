"""Download and verify pinned Qwen2.5-0.5B specialist models and GSM8K into MODEL_PROTOCOLS_HOME."""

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
    parser = argparse.ArgumentParser(description="Prepare pinned Qwen2.5 specialist models for merging.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = hf_cache_dir()

    repos = [
        ("Base", cfg["model_id"], cfg["model_revision"]),
        ("Parent A", cfg["model_a_id"], cfg["model_a_revision"]),
        ("Parent B", cfg["model_b_id"], cfg["model_b_revision"]),
    ]
    seen: set[tuple[str, str]] = set()
    for label, repo_id, rev in repos:
        if (repo_id, rev) in seen:
            continue
        seen.add((repo_id, rev))
        path = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                revision=rev,
                cache_dir=str(hf_cache),
                token=False,
            )
        )
        weights = path / "model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(f"Expected model.safetensors missing in {path}")
        print(f"{label:9s} {repo_id} @ {rev[:10]} ({weights.stat().st_size / 1e6:.1f} MB)")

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
    test_pq = dataset_dir / "main" / "test-00000-of-00001.parquet"
    if not test_pq.exists():
        raise FileNotFoundError("Expected cached GSM8K test parquet missing.")
    print(f"Dataset:  {cfg['dataset_id']} @ {cfg['dataset_revision'][:10]} ({cfg['dataset_license']})")


if __name__ == "__main__":
    main()
