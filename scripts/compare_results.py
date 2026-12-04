#!/usr/bin/env python3
"""Compare two local JSON run manifests and print a Markdown delta table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

IDENTITY_FIELDS = [
    ("model_id", "Base model"),
    ("model_revision", "Model revision"),
    ("dataset_id", "Dataset"),
    ("dataset_revision", "Dataset revision"),
]

TOP_LEVEL_NUMERIC_FIELDS = [
    "train_wall_seconds",
    "quant_wall_seconds",
    "eval_wall_seconds",
    "train_peak_vram_mb",
    "eval_peak_vram_mb",
    "artifact_size_mb",
    "adapter_size_mb",
    "base_disk_mb",
    "quant_disk_mb",
    "disk_compression_ratio",
    "trainable_params",
    "trainable_pct",
]


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _fmt_val(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.4f}" if abs(val) < 100 else f"{val:.2f}"
    return str(val)


def _fmt_delta(a: Any, b: Any) -> str:
    if not (_is_number(a) and _is_number(b)):
        return "—"
    diff = b - a
    if isinstance(a, int) and isinstance(b, int):
        return f"{diff:+,}"
    return f"{diff:+.4f}" if abs(diff) < 100 else f"{diff:+.2f}"


def check_compatibility(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    for key, label in IDENTITY_FIELDS:
        lv = left.get(key)
        rv = right.get(key)
        if lv != rv:
            warnings.append(f"{label} differs (`{key}`): `{lv}` vs `{rv}`")
    if left.get("tier") != right.get("tier"):
        warnings.append(f"Execution tier differs (`tier`): `{left.get('tier')}` vs `{right.get('tier')}`")
    return warnings


def format_comparison(left: dict[str, Any], right: dict[str, Any], left_label: str, right_label: str) -> str:
    lines: list[str] = []
    warnings = check_compatibility(left, right)
    if warnings:
        lines.append("> **Warning:** Comparing manifests with mismatched provenance:")
        for w in warnings:
            lines.append(f"> - {w}")
        lines.append("")

    lines.append(f"| Field | {left_label} | {right_label} | Delta (B - A) |")
    lines.append("| --- | ---: | ---: | ---: |")

    for key in ("protocol", "tier", "device", "dtype", "model_id", "dataset_id", "git_commit"):
        if key in left or key in right:
            lines.append(f"| `{key}` | {_fmt_val(left.get(key))} | {_fmt_val(right.get(key))} | — |")

    for key in TOP_LEVEL_NUMERIC_FIELDS:
        if key in left or key in right:
            lv, rv = left.get(key), right.get(key)
            lines.append(f"| `{key}` | {_fmt_val(lv)} | {_fmt_val(rv)} | {_fmt_delta(lv, rv)} |")

    left_metrics = left.get("metrics") or {}
    right_metrics = right.get("metrics") or {}
    all_metric_keys = list(dict.fromkeys([*left_metrics.keys(), *right_metrics.keys()]))
    for key in all_metric_keys:
        lv, rv = left_metrics.get(key), right_metrics.get(key)
        lines.append(f"| `metrics.{key}` | {_fmt_val(lv)} | {_fmt_val(rv)} | {_fmt_delta(lv, rv)} |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two local Model Protocols JSON manifests.")
    parser.add_argument("manifest_a", type=Path, help="Baseline JSON manifest (A)")
    parser.add_argument("manifest_b", type=Path, help="Candidate JSON manifest (B)")
    args = parser.parse_args()

    left = json.loads(args.manifest_a.read_text())
    right = json.loads(args.manifest_b.read_text())

    warnings = check_compatibility(left, right)
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    left_label = f"{left.get('protocol', args.manifest_a.stem)} ({left.get('tier', 'A')})"
    right_label = f"{right.get('protocol', args.manifest_b.stem)} ({right.get('tier', 'B')})"
    if left_label == right_label:
        left_label = f"{left_label} [A]"
        right_label = f"{right_label} [B]"

    print(format_comparison(left, right, left_label, right_label))


if __name__ == "__main__":
    main()
