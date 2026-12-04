#!/usr/bin/env python3
"""Generate docs/comparison-matrix.md and Pareto SVG charts deterministically from JSON manifests."""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "docs" / "reference-manifests"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "comparison-matrix.md"
DEFAULT_ASSETS_DIR = REPO_ROOT / "docs" / "assets"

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


def _extract_vram_mb(rec: dict[str, Any]) -> float | None:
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
            return float(c)
    return None


def _fmt_vram(rec: dict[str, Any]) -> str:
    vram = _extract_vram_mb(rec)
    return f"`{vram:,.0f} MB`" if vram is not None else "CPU (`0 MB`)"


def _extract_artifact_mb(rec: dict[str, Any]) -> float | None:
    for key in ("adapter_size_mb", "quant_disk_mb", "artifact_size_mb"):
        if rec.get(key) is not None:
            return float(rec[key])
    return None


def _fmt_artifact(rec: dict[str, Any]) -> str:
    val = _extract_artifact_mb(rec)
    return _fmt_mb(val) if val is not None else "—"


def _fmt_runtime(rec: dict[str, Any]) -> str:
    for key in ("train_wall_seconds", "quant_wall_seconds", "eval_wall_seconds"):
        if rec.get(key) is not None:
            return _fmt_seconds(rec[key])
    return "—"


def _extract_gsm8k_ppl(slug: str, rec: dict[str, Any]) -> float | None:
    m = rec.get("metrics", {})
    if slug == "evaluation-harness":
        return float(m["base_perplexity"])
    if slug in ("lora-finetuning", "full-finetuning", "qlora-finetuning", "knowledge-distillation"):
        return float(m["adapted_perplexity"])
    if slug == "post-training-quantization":
        return float(m["quant_perplexity"])
    if slug == "weight-pruning":
        return float(m["pruned_perplexity"])
    if slug == "model-merging":
        return float(m["merged_perplexity"])
    return None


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


def load_manifests(manifests_dir: Path) -> dict[str, dict[str, Any]]:
    """Load manifests from either flat *.json files or nested <proto>/{benchmark,lab,smoke}.json."""
    records: dict[str, dict[str, Any]] = {}
    flat_files = sorted(manifests_dir.glob("*.json"))
    if flat_files:
        for p in flat_files:
            rec = json.loads(p.read_text(encoding="utf-8"))
            records[str(rec["protocol"])] = rec
        return records

    for subdir in sorted(manifests_dir.iterdir()):
        if not subdir.is_dir():
            continue
        for tier in ("benchmark", "lab", "smoke"):
            cand = subdir / f"{tier}.json"
            if cand.is_file():
                rec = json.loads(cand.read_text(encoding="utf-8"))
                records[str(rec["protocol"])] = rec
                break
    return records


def _render_scatter_svg(
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    points: list[dict[str, Any]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_ticks: list[tuple[float, str]],
    y_ticks: list[tuple[float, str]],
    log_x: bool = False,
    base_ppl: float | None = None,
) -> str:
    w, h = 760, 420
    ml, mr, mt, mb = 68, 28, 86, 56
    pw, ph = w - ml - mr, h - mt - mb

    def sx(val: float) -> float:
        if log_x:
            lo, hi, v = math.log10(x_min), math.log10(x_max), math.log10(max(val, x_min))
            return ml + ((v - lo) / (hi - lo)) * pw
        return ml + ((val - x_min) / (x_max - x_min)) * pw

    def sy(val: float) -> float:
        # Lower PPL at bottom -> intuitive "lower-left is better"
        return mt + ph - ((val - y_min) / (y_max - y_min)) * ph

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
        "    .title { font-size: 15px; font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-size: 11.5px; fill: #475569; }",
        "    .axis-label { font-size: 12px; font-weight: 600; fill: #1e293b; }",
        "    .tick { font-size: 11px; fill: #475569; }",
        "    .pt-label { font-size: 11.5px; font-weight: 600; fill: #0f172a; }",
        "    .legend { font-size: 11px; fill: #334155; }",
        "  </style>",
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <text x="{ml}" y="26" class="title">{html.escape(title)}</text>',
        f'  <text x="{ml}" y="44" class="subtitle">{html.escape(subtitle)}</text>',
    ]

    # Gridlines and ticks
    for tv, lbl in x_ticks:
        x = sx(tv)
        elems.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        elems.append(f'  <text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{html.escape(lbl)}</text>')
    for tv, lbl in y_ticks:
        y = sy(tv)
        elems.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        elems.append(f'  <text x="{ml - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">{html.escape(lbl)}</text>')

    # Axes
    elems.append(f'  <line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#64748b" stroke-width="1.5"/>')
    elems.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#64748b" stroke-width="1.5"/>')
    elems.append(f'  <text x="{ml + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" class="axis-label">{html.escape(x_label)}</text>')
    elems.append(
        f'  <text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 18 {mt + ph / 2:.1f})">{html.escape(y_label)}</text>'
    )

    if base_ppl is not None:
        by = sy(base_ppl)
        elems.append(
            f'  <line x1="{ml}" y1="{by:.1f}" x2="{ml + pw}" y2="{by:.1f}" '
            f'stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )
        elems.append(
            f'  <text x="{ml + pw - 4}" y="{by - 6:.1f}" text-anchor="end" class="tick">'
            f"Base Qwen2.5-0.5B PPL ({base_ppl:.2f})</text>"
        )

    # Legend on its own dedicated row below subtitle (zero title overlap or edge clipping)
    legend_items = [
        ("#0d9488", "Adaptation"),
        ("#6366f1", "Distillation / Merging"),
        ("#d97706", "Compression"),
        ("#64748b", "Baseline"),
    ]
    lx = float(ml) + 4
    for color, name in legend_items:
        elems.append(f'  <circle cx="{lx:.1f}" cy="64" r="4.5" fill="{color}"/>')
        elems.append(f'  <text x="{lx + 9:.1f}" y="68" class="legend">{name}</text>')
        lx += len(name) * 6.8 + 34

    # Data points
    for pt in points:
        cx, cy = sx(pt["x"]), sy(pt["y"])
        dx, dy, anchor = pt["dx"], pt["dy"], pt["anchor"]
        elems.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{pt["color"]}" stroke="#ffffff" stroke-width="2"/>'
        )
        elems.append(
            f'  <text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" class="pt-label">'
            f'{html.escape(pt["label"])}</text>'
        )

    elems.append("</svg>\n")
    return "\n".join(elems)


def render_pareto_svgs(records: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Generate deterministic Pareto tradeoff SVGs from Qwen2.5-0.5B GSM8K manifests."""
    palette = {
        "evaluation-harness": ("#64748b", "Base (0.5B)"),
        "lora-finetuning": ("#0d9488", "LoRA"),
        "full-finetuning": ("#0d9488", "Full SFT (Adafactor)"),
        "qlora-finetuning": ("#0d9488", "QLoRA (NF4)"),
        "knowledge-distillation": ("#6366f1", "Distillation (1.5B->0.5B)"),
        "post-training-quantization": ("#d97706", "PTQ (INT4)"),
        "weight-pruning": ("#d97706", "Pruning (20% MLP)"),
        "model-merging": ("#6366f1", "Merging (DARE-TIES)"),
    }
    base_ppl = _extract_gsm8k_ppl("evaluation-harness", records["evaluation-harness"]) if "evaluation-harness" in records else None

    vram_offsets: dict[str, tuple[float, float, str]] = {
        "evaluation-harness": (10, -8, "start"),
        "lora-finetuning": (10, 15, "start"),
        "qlora-finetuning": (-10, -8, "end"),
        "knowledge-distillation": (10, 16, "start"),
        "full-finetuning": (-10, -10, "end"),
        "post-training-quantization": (-10, -8, "end"),
        "weight-pruning": (-10, 4, "end"),
        "model-merging": (10, 4, "start"),
    }
    vram_points: list[dict[str, Any]] = []
    for slug, (color, label) in palette.items():
        rec = records.get(slug)
        if not rec:
            continue
        vram = _extract_vram_mb(rec)
        ppl = _extract_gsm8k_ppl(slug, rec)
        if vram is None or ppl is None:
            continue
        dx, dy, anchor = vram_offsets.get(slug, (10, 4, "start"))
        vram_points.append({"x": vram, "y": ppl, "color": color, "label": f"{label} ({ppl:.2f})", "dx": dx, "dy": dy, "anchor": anchor})

    vram_svg = _render_scatter_svg(
        title="Qwen2.5-0.5B on GSM8K: Perplexity vs. Peak VRAM",
        subtitle="Lower-left is better (lower perplexity, lower VRAM) — RTX A2000 8GB GPU reference manifests",
        x_label="Peak VRAM (MB)",
        y_label="GSM8K Perplexity (lower is better)",
        points=vram_points,
        x_min=1500,
        x_max=6000,
        y_min=1.5,
        y_max=2.7,
        x_ticks=[(2000, "2,000"), (3000, "3,000"), (4000, "4,000"), (5000, "5,000"), (6000, "6,000")],
        y_ticks=[(1.6, "1.6"), (1.8, "1.8"), (2.0, "2.0"), (2.2, "2.2"), (2.4, "2.4"), (2.6, "2.6")],
        log_x=False,
        base_ppl=base_ppl,
    )

    art_offsets: dict[str, tuple[float, float, str]] = {
        "qlora-finetuning": (10, 14, "start"),
        "knowledge-distillation": (10, -8, "start"),
        "lora-finetuning": (10, 4, "start"),
        "post-training-quantization": (-10, -8, "end"),
        "weight-pruning": (-10, 4, "end"),
        "full-finetuning": (-10, 4, "end"),
        "model-merging": (-10, -10, "end"),
    }
    art_points: list[dict[str, Any]] = []
    for slug, (color, label) in palette.items():
        if slug == "evaluation-harness":
            continue
        rec = records.get(slug)
        if not rec:
            continue
        art_mb = _extract_artifact_mb(rec)
        ppl = _extract_gsm8k_ppl(slug, rec)
        if art_mb is None or ppl is None:
            continue
        dx, dy, anchor = art_offsets.get(slug, (10, 4, "start"))
        art_points.append({"x": art_mb, "y": ppl, "color": color, "label": f"{label} ({art_mb:.0f} MB)", "dx": dx, "dy": dy, "anchor": anchor})

    artifact_svg = _render_scatter_svg(
        title="Qwen2.5-0.5B on GSM8K: Perplexity vs. Saved Artifact Size (Log Scale)",
        subtitle="Lower-left is better (lower perplexity, smaller disk footprint) — adapters (~8–34 MB) vs. full/compressed weights",
        x_label="Saved Artifact Size (MB, log scale)",
        y_label="GSM8K Perplexity (lower is better)",
        points=art_points,
        x_min=5.0,
        x_max=1500.0,
        y_min=1.5,
        y_max=2.7,
        x_ticks=[(5, "5 MB"), (10, "10 MB"), (50, "50 MB"), (100, "100 MB"), (500, "500 MB"), (1000, "1 GB")],
        y_ticks=[(1.6, "1.6"), (1.8, "1.8"), (2.0, "2.0"), (2.2, "2.2"), (2.4, "2.4"), (2.6, "2.6")],
        log_x=True,
        base_ppl=base_ppl,
    )

    return {"pareto-vram.svg": vram_svg, "pareto-artifact.svg": artifact_svg}


def render_matrix(manifests_dir: Path) -> str:
    records = load_manifests(manifests_dir)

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
        "## 1. Visual Tradeoff Frontiers (`Qwen/Qwen2.5-0.5B` on `openai/gsm8k`)",
        "",
        "![GSM8K Perplexity vs Peak VRAM](assets/pareto-vram.svg)",
        "",
        "![GSM8K Perplexity vs Saved Artifact Size](assets/pareto-artifact.svg)",
        "",
        "## 2. Shared Lineage Comparison (`Qwen/Qwen2.5-0.5B` on `openai/gsm8k`)",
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
            "## 3. Full 12-Protocol Reference Matrix",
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
            "## Regenerating Tables & Charts",
            "",
            "```bash",
            "python3 scripts/generate_comparison_matrix.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or validate docs/comparison-matrix.md and Pareto SVGs.")
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--check", action="store_true", help="Exit non-zero if generated files are out of date.")
    args = parser.parse_args()

    records = load_manifests(args.manifests_dir)
    rendered_md = render_matrix(args.manifests_dir)
    svgs = render_pareto_svgs(records)

    if args.check:
        stale: list[str] = []
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered_md:
            stale.append(str(args.output))
        for fname, content in svgs.items():
            p = args.assets_dir / fname
            if not p.exists() or p.read_text(encoding="utf-8") != content:
                stale.append(str(p))
        if stale:
            print(
                f"ERROR: Out-of-date generated files: {', '.join(stale)}. "
                "Run 'python3 scripts/generate_comparison_matrix.py'.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"OK: {args.output} and {len(svgs)} SVG charts match {args.manifests_dir}.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered_md, encoding="utf-8")
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in svgs.items():
        (args.assets_dir / fname).write_text(content, encoding="utf-8")
    print(f"Generated {args.output} and {len(svgs)} Pareto SVG charts from {len(records)} manifests.")


if __name__ == "__main__":
    main()
