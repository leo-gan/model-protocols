"""Lightweight flat JSON run-manifest writer."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def git_commit_sha(repo_root: Path | None = None) -> str:
    """Return short Git HEAD SHA, or 'unknown' if unavailable."""
    cmd = ["git"]
    if repo_root is not None:
        cmd.extend(["-C", str(repo_root)])
    cmd.extend(["rev-parse", "--short", "HEAD"])
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def write_manifest(path: Path, payload: dict[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    """Enrich a run record with timestamp/git/python metadata and write formatted JSON."""
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_sha(repo_root),
        "python_version": platform.python_version(),
        **payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record
