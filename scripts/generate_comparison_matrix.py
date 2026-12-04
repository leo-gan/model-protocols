#!/usr/bin/env python3
"""Generate docs/comparison-matrix.md deterministically from reference JSON manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "docs" / "reference-manifests"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "comparison-matrix.md"

PROTOCOL_ORDER = [
    ("supervised-training", "creation", "Supervised Training"),
    ("knowledge-distillation", "creation", "Knowledge Distillation"),
    ("causal-lm-pretraining", "creation", "Causal LM Pretraining"),
    ("lora-finetuning", "modification", "LoRA Fine-Tuning"),
    ("full-finetuning", "modification", "Full Fine-Tuning (SFT)"),
    ("qlora-finetuning", "modification", "QLoRA Fine-Tuning"),
    ("post-training-quantization", "modification", "Post-Training Quantization"),
    ("dpo-alignment", "modification", "DPO Alignment"),
    ("weight-pruning", "modification", "Weight Pruning"),
    ("model-merging", "modification", "Model Merging"),
    ("evaluation-harness", "supporting", "Evaluation Harness"),
    ("dataset-curation", "supporting", "Dataset Curation"),
]


def _fmt_seconds(val: Any) -> str:
    if val is None:
        return "—"
    return f"`{float(val):.1f}s`"


def _fmt_mb(val: Any) -> str:
    if val is None:
        return "—"
    return f"`{float(val):.1f} MB`"


def _fmt_vram(rec: dict[str, Any]) -> str:
    m = rec.get("metrics", {})
    candidates = [
        rec.get("train_peak_vram_mb"),
        m.get("train_peak_vram_mb"),
        rec.get("eval_peak_vram_mb"),
        m.get("quant_peak_vram_mb"),
        m.get("pruned_peak_vram_mb"),
        m.get("peak_vram_mb"),
        m.get("eval_peak_vram_mb"),
    ]
    for c in candidates:
        if c is not None and float(c) > 0:
            return f"`{float(c):,.0f} MB`"
    return "CPU (`0 MB`)"


def _fmt_artifact(rec: dict[str, Any]) -> str:
    for key in ("adapter_size_mb", "quant_disk_mb", "artifact_size_mb"):
        if rec.get(key) is not None:
            return _fmt_mb(rec[key])
    return "—"


def _fmt_runtime(rec: dict[str, Any]) -> str:
    for key in ("train_wall_seconds", "quant_wall_seconds", "eval_wall_seconds"):
        if rec.get(key) is not None:
            return _fmt_seconds(rec[key])
    return "—"


def _summarize_metric(proto: str, rec: dict[str, Any]) -> str:
    m = rec.get("metrics", {})
    if proto == "supervised-training":
        return f"Test acc `{m['test_accuracy']*100:.2f}%`, macro F1 `{m['test_macro_f1']:.4f}`"
    if proto == "evaluation-harness":
        return (
            f"Base PPL `{m['base_perplexity']:.2f}`, EM `{m['exact_match']*100:.1f}%` "
            f"(`[ {m['exact_match_ci95_low']*100:.1f}%, {m['exact_match_ci95_high']*100:.1f}% ]`), "
            f"`{m['decode_tokens_per_sec']:.1f} tok/s`"
        )
    if proto in ("lora-finetuning", "full-finetuning", "qlora-finetuning", "knowledge-distillation"):
        return (
            f"PPL `{m['base_perplexity']:.2f} -> {m['adapted_perplexity']:.2f}`, "
            f"EM `{m['base_exact_match']*100:.1f}% -> {m['adapted_exact_match']*100:.1f}%`"
        )
    if proto == "post-training-quantization":
        return (
            f"INT4 PPL `{m['base_perplexity']:.2f} -> {m['quant_perplexity']:.2f}` "
            f"(`{m['perplexity_delta']:+.2f}`), `{rec.get('disk_compression_ratio', 0):.2f}x` smaller"
        )
    if proto == "dpo-alignment":
        return (
            f"DPO loss `{m['base_dpo_loss']:.3f} -> {m['adapted_dpo_loss']:.3f}`, "
            f"reward acc `{m['implicit_reward_accuracy']*100:.1f}%`"
        )
    if proto == "weight-pruning":
        return (
            f"Structured MLP `-{m['param_reduction_pct']:.1f}%` params, "
            f"PPL `{m['base_perplexity']:.2f} -> {m['pruned_perplexity']:.2f}`"
        )
    if proto == "model-merging":
        return (
            f"DARE-TIES PPL `{m['merged_perplexity']:.2f}` "
            f"(`{m['delta_ppl_vs_best_parent']:+.4f}` vs. best parent)"
        )
    if proto == "dataset-curation":
        return (
            f"`{m['input_rows']:,} -> {m['kept_rows']:,}` (`{m['retention_pct']:.2f}%`), "
            f"`{m['dropped_contaminated']}` leaks / `{m['dropped_near_dup']}` near-dup, "
            f"`{m['planted_needle_catch_rate']*100:.0f}%` needle catch"
        )
    if proto == "causal-lm-pretraining":
        return (
            f"`{m['total_params']/1e6:.1f}M` params, val PPL `{m['val_perplexity']:.1f}`, "
            f"BPB `{m['val_bits_per_byte']:.3f}` (random `{m['random_baseline_bpb']:.3f}`)"
        )
    return "—"


def render_matrix(manifests_dir: Path) -> str:
    records: dict[str, dict[str, Any]] = {}
    for p in sorted(manifests_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        records[str(rec["protocol"])] = rec

    lines: list[str] = [
        "# Cross-Protocol Comparison Matrix",
        "",
        "<!-- Auto-generated by scripts/generate_comparison_matrix.py from docs/reference-manifests/*.json -->",
        "",
        "This page compares verified reference runs recorded on our baseline **NVIDIA RTX A2000 8GB Laptop GPU** "
        "(Ubuntu 22.04, Python 3.12, `bf16` autocast) across all 12 protocols. All reference manifests are stored as "
        "plain-text JSON under `docs/reference-manifests/` so learners can diff their own local runs directly via:",
        "",
        "```bash",
        "python3 scripts/compare_results.py \\",
        "  docs/reference-manifests/lora-finetuning.json \\",
        "  ~/model-protocols-data/results/lora-finetuning/benchmark.json",
        "```",
        "",
        "## 1. Shared Lineage Comparison (`Qwen/Qwen2.5-0.5B` on `openai/gsm8k`)",
        "",
        "All rows below evaluate the exact same pinned Apache-2.0 base model (`060db6499f`) and MIT benchmark "
        "(`740312add8`). Compare perplexity, exact match, artifact footprint, runtime, and peak VRAM across adaptation, "
        "distillation, compression, and zero-training merging:",
        "",
        "| Protocol | Tier (`n` eval) | Base -> Result PPL | Exact Match (Base -> Result) | Artifact Size | Primary Runtime | Peak VRAM |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]

    gsm8k_protocols = [
        ("evaluation-harness", "supporting", "Evaluation Harness (Base)"),
        ("lora-finetuning", "modification", "LoRA Fine-Tuning"),
        ("full-finetuning", "modification", "Full Fine-Tuning (Adafactor SFT)"),
        ("qlora-finetuning", "modification", "QLoRA Fine-Tuning (4-bit NF4)"),
        ("knowledge-distillation", "creation", "Knowledge Distillation (1.5B -> 0.5B)"),
        ("post-training-quantization", "modification", "Post-Training Quantization (INT4)"),
        ("weight-pruning", "modification", "Weight Pruning (20% Structured MLP)"),
        ("model-merging", "modification", "Model Merging (DARE-TIES)"),
    ]

    for slug, cat, title in gsm8k_protocols:
        rec = records.get(slug)
        if rec is None:
            continue
        m = rec["metrics"]
        link = f"[{title}](../protocols/{cat}/{slug}/README.md)"
        tier_col = f"`{rec['tier']}` (`{m.get('eval_samples', '—')}`)"

        if slug == "evaluation-harness":
            ppl_col = f"`{m['base_perplexity']:.2f}` (baseline)"
            em_col = f"`{m['exact_match']*100:.1f}%` (`n={m['eval_gen_samples']}`)"
        elif slug in ("lora-finetuning", "full-finetuning", "qlora-finetuning", "knowledge-distillation"):
            delta = m["adapted_perplexity"] - m["base_perplexity"]
            ppl_col = f"`{m['base_perplexity']:.2f} -> {m['adapted_perplexity']:.2f}` (`{delta:+.2f}`)"
            em_col = f"`{m['base_exact_match']*100:.1f}% -> {m['adapted_exact_match']*100:.1f}%`"
        elif slug == "post-training-quantization":
            ppl_col = f"`{m['base_perplexity']:.2f} -> {m['quant_perplexity']:.2f}` (`{m['perplexity_delta']:+.2f}`)"
            em_col = "—"
        elif slug == "weight-pruning":
            ppl_col = f"`{m['base_perplexity']:.2f} -> {m['pruned_perplexity']:.2f}` (`{m['perplexity_delta']:+.2f}`)"
            em_col = "—"
        else:  # model-merging
            best_p = min(m["parent_a_perplexity"], m["parent_b_perplexity"])
            ppl_col = f"`{best_p:.2f} -> {m['merged_perplexity']:.2f}` (`{m['delta_ppl_vs_best_parent']:+.2f}` vs. best)"
            em_col = "—"

        lines.append(
            f"| {link} | {tier_col} | {ppl_col} | {em_col} | "
            f"{_fmt_artifact(rec)} | {_fmt_runtime(rec)} | {_fmt_vram(rec)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Full 12-Protocol Reference Matrix",
            "",
            "| # | Protocol | Category | Tier | Dataset | Key Verified Result | Artifact Size | Runtime | Peak VRAM |",
            "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )

    for idx, (slug, cat, title) in enumerate(PROTOCOL_ORDER, start=1):
        rec = records.get(slug)
        if rec is None:
            continue
        link = f"[{title}](../protocols/{cat}/{slug}/README.md)"
        ds = f"`{rec['dataset_id']}`" if rec.get("dataset_id") else "—"
        lines.append(
            f"| {idx} | {link} | `{cat}` | `{rec['tier']}` | {ds} | "
            f"{_summarize_metric(slug, rec)} | {_fmt_artifact(rec)} | {_fmt_runtime(rec)} | {_fmt_vram(rec)} |"
        )

    lines.extend(
        [
            "",
            "## Regenerating This Table",
            "",
            "```bash",
            "python3 scripts/generate_comparison_matrix.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or validate docs/comparison-matrix.md.")
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Exit non-zero if output differs from generated text.")
    args = parser.parse_args()

    rendered = render_matrix(args.manifests_dir)
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered:
            print(
                f"ERROR: {args.output} is out of date. Run 'python3 scripts/generate_comparison_matrix.py'.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"OK: {args.output} matches {args.manifests_dir}.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Generated {args.output} from {len(list(args.manifests_dir.glob('*.json')))} reference manifests.")


if __name__ == "__main__":
    main()
