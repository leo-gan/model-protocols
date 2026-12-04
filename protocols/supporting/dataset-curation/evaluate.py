"""Offline audit of curated dataset + planted-needle stress test with JSON manifest output."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.manifest import write_manifest
from shared.paths import (
    artifact_dir as resolve_artifact_dir,
    configure_offline_hf_env,
    hf_cache_dir,
    result_path as resolve_result_path,
)

configure_offline_hf_env()

import datasets
import torch
import yaml

from run import (
    curate_rows,
    has_valid_gsm8k_answer,
    load_local_gsm8k_split,
    normalize_text,
    word_ngrams,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit curated dataset invariants and write manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("dataset-curation", cfg["tier"])
    result_path = resolve_result_path("dataset-curation", cfg["tier"])

    curated_path = artifact_dir / "curated.jsonl"
    report_path = artifact_dir / "curation_report.json"
    if not curated_path.exists() or not report_path.exists():
        raise FileNotFoundError(f"Curated outputs not found in {artifact_dir}. Run run.py first.")

    report = json.loads(report_path.read_text())
    curated_rows = [json.loads(line) for line in curated_path.read_text().splitlines() if line.strip()]
    test_rows = load_local_gsm8k_split(cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "test")

    t0 = time.perf_counter()

    # 1. Post-curation invariants: 0 exact duplicates, 0 test n-gram leaks, 100% valid target format
    contam_n = int(cfg["contamination_ngram"])
    test_index = set()
    for r in test_rows:
        test_index.update(word_ngrams(r["question"], contam_n))

    seen_hashes: set[str] = set()
    exact_dup_violations = 0
    leak_violations = 0
    format_violations = 0
    total_chars = 0

    for row in curated_rows:
        h = hashlib.sha256(normalize_text(row["question"]).encode()).hexdigest()
        if h in seen_hashes:
            exact_dup_violations += 1
        seen_hashes.add(h)
        if word_ngrams(row["question"], contam_n) & test_index:
            leak_violations += 1
        if not has_valid_gsm8k_answer(row["answer"]):
            format_violations += 1
        total_chars += len(row["question"]) + len(row["answer"])

    assert exact_dup_violations == 0, f"Found {exact_dup_violations} exact duplicate leaks!"
    assert leak_violations == 0, f"Found {leak_violations} test contamination leaks!"
    assert format_violations == 0, f"Found {format_violations} malformed target answers!"

    # 2. Planted-needle stress test: inject 5 exact dups, 5 test leaks, 5 junk rows and verify 100% catch rate
    sample_clean = curated_rows[:20]
    planted_exact_dups = sample_clean[:5]
    planted_leaks = test_rows[:5]
    planted_junk = [{"question": "hi", "answer": "bad"}] * 5
    stress_input = sample_clean + planted_exact_dups + planted_leaks + planted_junk
    _, stress_counts = curate_rows(stress_input, test_rows, cfg)
    assert stress_counts["dropped_exact_dup"] == 5, f"Expected 5 caught exact dups, got {stress_counts}"
    assert stress_counts["dropped_contaminated"] == 5, f"Expected 5 caught test leaks, got {stress_counts}"
    assert stress_counts["dropped_quality_length"] == 5, f"Expected 5 caught junk rows, got {stress_counts}"

    eval_wall_seconds = time.perf_counter() - t0
    counts = report["counts"]

    manifest = {
        "protocol": "dataset-curation",
        "category": "supporting",
        "tier": cfg["tier"],
        "seed": int(cfg["seed"]),
        "device": "cpu",
        "dataset_id": cfg["dataset_id"],
        "dataset_revision": cfg["dataset_revision"],
        "dataset_license": cfg["dataset_license"],
        "library_versions": {
            "torch": torch.__version__,
            "datasets": datasets.__version__,
        },
        "artifact_size_mb": round(curated_path.stat().st_size / (1024**2), 3),
        "train_wall_seconds": report["wall_seconds"],
        "eval_wall_seconds": round(eval_wall_seconds, 3),
        "metrics": {
            "input_rows": counts["input_rows"],
            "kept_rows": counts["kept_rows"],
            "retention_pct": report["retention_pct"],
            "dropped_quality_length": counts["dropped_quality_length"],
            "dropped_quality_format": counts["dropped_quality_format"],
            "dropped_quality_repetition": counts["dropped_quality_repetition"],
            "dropped_exact_dup": counts["dropped_exact_dup"],
            "dropped_near_dup": counts["dropped_near_dup"],
            "dropped_contaminated": counts["dropped_contaminated"],
            "mean_chars_per_example": round(total_chars / max(1, len(curated_rows)), 1),
            "post_audit_violations": exact_dup_violations + leak_violations + format_violations,
            "planted_needle_catch_rate": 1.0,
        },
    }
    write_manifest(result_path, manifest, repo_root=REPO_ROOT)

    print(
        f"Audit PASSED: {len(curated_rows)} curated rows (0 dup/leak/format violations), "
        f"planted-needle stress test 15/15 caught (100%)"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
