#!/usr/bin/env python3
"""Audit pinned Hugging Face revisions (anonymous reachability, ungated, permissive license) and uv.lock files."""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_LICENSES = {"apache-2.0", "mit", "bsd", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc-by-3.0"}


def collect_pinned_assets(repo_root: Path = REPO_ROOT) -> list[tuple[str, str, str, str]]:
    """Return sorted unique tuples of (repo_type, repo_id, revision, declared_license)."""
    assets: set[tuple[str, str, str, str]] = set()
    for cfg_path in sorted((repo_root / "protocols").glob("*/*/configs/*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        model_lic = str(cfg.get("model_license", ""))
        for id_k, rev_k in (
            ("model_id", "model_revision"),
            ("model_a_id", "model_a_revision"),
            ("model_b_id", "model_b_revision"),
            ("teacher_model_id", "teacher_model_revision"),
        ):
            if id_k in cfg and rev_k in cfg:
                assets.add(("model", str(cfg[id_k]), str(cfg[rev_k]), model_lic))
        if "dataset_id" in cfg and "dataset_revision" in cfg:
            assets.add(("dataset", str(cfg["dataset_id"]), str(cfg["dataset_revision"]), str(cfg.get("dataset_license", ""))))
    return sorted(assets)


def check_hf_asset(repo_type: str, repo_id: str, revision: str, timeout: int = 15) -> dict[str, Any]:
    """Query HF Hub API anonymously (no auth headers) to verify ungated status and commit availability."""
    endpoint = "models" if repo_type == "model" else "datasets"
    url = f"https://huggingface.co/api/{endpoint}/{repo_id}/revision/{revision}"
    req = urllib.request.Request(url, headers={"User-Agent": "model-protocols-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_reading_guide_links(repo_root: Path = REPO_ROOT, timeout: int = 15) -> list[str]:
    """Verify external HTTPS links in docs/reading-guide.md return HTTP 2xx."""
    guide = repo_root / "docs" / "reading-guide.md"
    if not guide.is_file():
        return []
    urls = sorted(set(re.findall(r"https://[^\s)>\"]+", guide.read_text(encoding="utf-8"))))
    errs: list[str] = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 model-protocols-audit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status >= 400:
                    errs.append(f"Broken reading-guide link ({resp.status}): {url}")
        except urllib.error.URLError as exc:
            errs.append(f"Unreachable reading-guide link: {url} ({exc})")
    print(f"Checked {len(urls)} external links in docs/reading-guide.md ({len(errs)} error(s)).")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit pinned HF assets and uv.lock files.")
    parser.add_argument("--offline", action="store_true", help="Skip live HF Hub API network checks.")
    parser.add_argument("--check-links", action="store_true", help="Also verify external links in docs/reading-guide.md.")
    args = parser.parse_args()

    errors: list[str] = []
    assets = collect_pinned_assets(REPO_ROOT)
    print(f"Discovered {len(assets)} unique pinned Hugging Face assets across protocols:")

    for repo_type, repo_id, rev, declared_lic in assets:
        if declared_lic and declared_lic.lower() not in ALLOWED_LICENSES:
            errors.append(f"{repo_type}:{repo_id}@{rev[:10]}: disallowed license {declared_lic!r}")
        if args.offline:
            print(f"  [offline] {repo_type:7s} {repo_id:38s} @ {rev[:10]} ({declared_lic})")
            continue
        try:
            info = check_hf_asset(repo_type, repo_id, rev)
            gated = bool(info.get("gated", False))
            tags = [t.lower() for t in info.get("tags", [])]
            lic_tags = [t.split(":", 1)[1] for t in tags if t.startswith("license:")]
            status = "OK"
            if gated:
                errors.append(f"{repo_type}:{repo_id}@{rev[:10]} became GATED")
                status = "GATED"
            if lic_tags and not any(lt in ALLOWED_LICENSES for lt in lic_tags):
                errors.append(f"{repo_type}:{repo_id}@{rev[:10]} upstream license {lic_tags} not permissive")
                status = "LICENSE_ERR"
            print(f"  [{status:11s}] {repo_type:7s} {repo_id:38s} @ {rev[:10]} | gated={gated} | upstream={lic_tags}")
        except urllib.error.URLError as exc:
            errors.append(f"{repo_type}:{repo_id}@{rev[:10]} unreachable anonymously: {exc}")

    # Verify every protocol + docs pyproject.toml has a committed uv.lock
    pyprojects = sorted(list((REPO_ROOT / "protocols").glob("*/*/pyproject.toml")) + [REPO_ROOT / "docs" / "pyproject.toml"])
    for pp in pyprojects:
        if not pp.exists():
            continue
        lock = pp.parent / "uv.lock"
        if not lock.is_file():
            errors.append(f"Missing uv.lock alongside {pp.relative_to(REPO_ROOT)}")

    if args.check_links and not args.offline:
        errors.extend(check_reading_guide_links(REPO_ROOT))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

    print(f"Asset & lockfile audit PASSED ({len(assets)} pinned assets, {len(pyprojects)} uv environments).")


if __name__ == "__main__":
    main()
