"""Download and verify pinned teacher + student Qwen2.5 models and GSM8K into MODEL_PROTOCOLS_HOME."""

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
    parser = argparse.ArgumentParser(description="Prepare pinned teacher/student Qwen2.5 and GSM8K assets.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = hf_cache_dir()

    student_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            token=False,
        )
    )
    teacher_dir = Path(
        snapshot_download(
            repo_id=cfg["teacher_model_id"],
            repo_type="model",
            revision=cfg["teacher_model_revision"],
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

    s_weights = student_dir / "model.safetensors"
    t_weights = teacher_dir / "model.safetensors"
    train_pq = dataset_dir / "main" / "train-00000-of-00001.parquet"
    test_pq = dataset_dir / "main" / "test-00000-of-00001.parquet"
    if not (s_weights.exists() and t_weights.exists() and train_pq.exists() and test_pq.exists()):
        raise FileNotFoundError("Expected cached teacher/student weights or GSM8K parquet files missing.")

    print(f"Teacher:  {cfg['teacher_model_id']} @ {cfg['teacher_model_revision'][:10]} ({t_weights.stat().st_size / 1e6:.1f} MB)")
    print(f"Student:  {cfg['model_id']} @ {cfg['model_revision'][:10]} ({s_weights.stat().st_size / 1e6:.1f} MB)")
    print(f"Dataset:  {cfg['dataset_id']} @ {cfg['dataset_revision'][:10]} ({cfg['dataset_license']})")


if __name__ == "__main__":
    main()
