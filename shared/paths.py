"""External data-directory resolution under MODEL_PROTOCOLS_HOME."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_data_home() -> Path:
    """Return external storage root (default: ~/model-protocols-data)."""
    return Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()


def hf_cache_dir() -> Path:
    """Return shared Hugging Face cache directory outside Git."""
    path = resolve_data_home() / "cache" / "huggingface"
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_dir(protocol: str, tier: str) -> Path:
    """Return output directory for checkpoints, adapters, or quantized artifacts."""
    path = resolve_data_home() / "artifacts" / protocol / tier
    path.mkdir(parents=True, exist_ok=True)
    return path


def result_path(protocol: str, tier: str) -> Path:
    """Return JSON manifest output path for a protocol tier."""
    path = resolve_data_home() / "results" / protocol / f"{tier}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def configure_offline_hf_env() -> Path:
    """Route Hugging Face caches to MODEL_PROTOCOLS_HOME and enforce offline mode."""
    cache = resolve_data_home() / "cache" / "huggingface"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return cache
