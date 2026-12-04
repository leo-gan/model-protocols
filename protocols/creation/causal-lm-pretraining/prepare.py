"""Download and verify pinned Intel/orca_dpo_pairs corpus for from-scratch causal LM pretraining."""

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
    parser = argparse.ArgumentParser(description="Prepare pinned Apache-2.0 text corpus for causal LM pretraining.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dataset_dir = Path(
        snapshot_download(
            repo_id=cfg["dataset_id"],
            repo_type="dataset",
            revision=cfg["dataset_revision"],
            cache_dir=str(hf_cache_dir()),
            allow_patterns=["orca_rlhf.jsonl", "README.md"],
            token=False,
        )
    )
    jsonl_path = dataset_dir / "orca_rlhf.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Expected cached corpus missing: {jsonl_path}")

    print(
        f"Dataset: {cfg['dataset_id']} @ {cfg['dataset_revision'][:10]} ({cfg['dataset_license']}) | "
        f"{jsonl_path.name} ({jsonl_path.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
