"""Audit per-example evaluation predictions and emit the canonical JSON manifest."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.manifest import write_manifest
from shared.paths import artifact_dir as resolve_artifact_dir, configure_offline_hf_env, result_path as resolve_result_path

configure_offline_hf_env()

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit evaluation-harness outputs and write manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    artifact_dir = resolve_artifact_dir("evaluation-harness", cfg["tier"])
    result_path = resolve_result_path("evaluation-harness", cfg["tier"])

    summary_path = artifact_dir / "eval_summary.json"
    preds_path = artifact_dir / "predictions.jsonl"
    if not summary_path.exists() or not preds_path.exists():
        raise FileNotFoundError(f"Missing evaluation artifacts in {artifact_dir}. Run run.py first.")

    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in preds_path.read_text().splitlines() if line.strip()]

    # Audit invariants: sample completeness, finite metrics, exact-match consistency
    expected_n = int(cfg["gen_samples"])
    if len(rows) != expected_n:
        raise ValueError(f"Expected {expected_n} prediction rows, found {len(rows)}")
    if not math.isfinite(float(summary["eval_loss"])) or not math.isfinite(float(summary["perplexity"])):
        raise ValueError("Non-finite loss or perplexity detected in eval_summary.json")

    correct_n = sum(1 for r in rows if r["correct"])
    hash_format_n = sum(1 for r in rows if r["used_hash_format"])
    no_number_n = sum(1 for r in rows if r["pred_answer"] is None)
    wrong_number_n = len(rows) - correct_n - no_number_n

    recomputed_em = round(correct_n / max(1, len(rows)), 4)
    if abs(recomputed_em - float(summary["exact_match"])) > 1e-4:
        raise ValueError("Summary exact_match disagrees with per-example predictions.jsonl")

    manifest = {
        "protocol": "evaluation-harness",
        "category": "supporting",
        "tier": cfg["tier"],
        "target": summary["target"],
        "seed": int(cfg["seed"]),
        "device": summary["device"],
        "gpu_name": summary.get("gpu_name"),
        "dtype": summary["dtype"],
        "model_id": cfg["model_id"],
        "model_revision": cfg["model_revision"],
        "model_license": cfg["model_license"],
        "dataset_id": cfg["dataset_id"],
        "dataset_revision": cfg["dataset_revision"],
        "dataset_license": cfg["dataset_license"],
        "library_versions": summary["library_versions"],
        "eval_wall_seconds": summary["eval_wall_seconds"],
        "eval_peak_vram_mb": summary["eval_peak_vram_mb"],
        "metrics": {
            "eval_samples": summary["ppl_samples"],
            "eval_gen_samples": summary["gen_samples"],
            "supervised_tokens": summary["supervised_tokens"],
            "base_eval_loss": summary["eval_loss"],
            "base_perplexity": summary["perplexity"],
            "exact_match": summary["exact_match"],
            "exact_match_ci95_low": summary["exact_match_ci95_low"],
            "exact_match_ci95_high": summary["exact_match_ci95_high"],
            "hash_format_rate": round(hash_format_n / max(1, len(rows)), 4),
            "wrong_number_count": wrong_number_n,
            "no_number_count": no_number_n,
            "latency_p50_ms": summary["latency_p50_ms"],
            "latency_p95_ms": summary["latency_p95_ms"],
            "decode_tokens_per_sec": summary["decode_tokens_per_sec"],
        },
    }
    write_manifest(result_path, manifest, repo_root=REPO_ROOT)

    print(
        f"Audit PASSED ({len(rows)} predictions): EM={summary['exact_match']:.3f} "
        f"[{summary['exact_match_ci95_low']:.3f}, {summary['exact_match_ci95_high']:.3f}] | "
        f"hash_fmt={hash_format_n}/{len(rows)} wrong_num={wrong_number_n} no_num={no_number_n}"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
