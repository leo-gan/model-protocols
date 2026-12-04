#!/usr/bin/env python3
"""Select changed protocols (or all protocols) and pack them into balanced CI shards."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Approximate CPU CI runtimes (seconds) for balanced greedy shard packing
ESTIMATED_SECONDS: dict[str, int] = {
    "protocols/modification/qlora-finetuning": 102,
    "protocols/modification/dpo-alignment": 90,
    "protocols/modification/lora-finetuning": 74,
    "protocols/creation/knowledge-distillation": 69,
    "protocols/modification/full-finetuning": 67,
    "protocols/modification/weight-pruning": 65,
    "protocols/modification/post-training-quantization": 65,
    "protocols/modification/model-merging": 49,
    "protocols/supporting/evaluation-harness": 33,
    "protocols/creation/causal-lm-pretraining": 27,
    "protocols/creation/supervised-training": 16,
    "protocols/supporting/dataset-curation": 11,
}

FULL_SUITE_TRIGGERS = (
    "shared/",
    "scripts/run_smoke_tests.sh",
    "scripts/plan_ci_smoke.py",
    ".github/workflows/ci.yml",
)


def discover_protocols(repo_root: Path = REPO_ROOT) -> list[str]:
    return sorted(p.parent.relative_to(repo_root).as_posix() for p in repo_root.glob("protocols/*/*/pyproject.toml"))


def select_protocols(
    event: str,
    changed_files: list[str],
    all_protocols: list[str],
) -> tuple[list[str], str]:
    """Return (selected_protocols, human_reason)."""
    if event != "pull_request":
        return list(all_protocols), f"full suite ({event})"

    for path in changed_files:
        if any(path == trig or path.startswith(trig) for trig in FULL_SUITE_TRIGGERS):
            return list(all_protocols), f"full suite (core file changed: {path})"

    known = set(all_protocols)
    selected: set[str] = set()
    for path in changed_files:
        if not path.startswith("protocols/"):
            continue
        # Pure Markdown edits (README.md, configs/production.md) are validated by guardrails/MkDocs
        if path.endswith(".md"):
            continue
        parts = path.split("/")
        if len(parts) >= 3:
            proto_rel = "/".join(parts[:3])
            if proto_rel in known:
                selected.add(proto_rel)

    if not selected:
        return [], "docs/non-protocol PR (0 protocol code changes)"
    return sorted(selected), f"selective PR ({len(selected)} changed protocol(s))"


def pack_shards(protocols: list[str], max_shards: int = 4) -> list[dict[str, object]]:
    """Pack protocols into up to max_shards load-balanced buckets (LPT greedy)."""
    if not protocols:
        return []
    n_shards = min(max(1, max_shards), len(protocols))
    ordered = sorted(protocols, key=lambda p: (-ESTIMATED_SECONDS.get(p, 60), p))
    buckets: list[list[str]] = [[] for _ in range(n_shards)]
    loads: list[int] = [0] * n_shards

    for proto in ordered:
        idx = min(range(n_shards), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[idx].append(proto)
        loads[idx] += ESTIMATED_SECONDS.get(proto, 60)

    return [
        {
            "id": i + 1,
            "protocols": " ".join(sorted(bucket)),
            "count": len(bucket),
            "est_seconds": loads[i],
        }
        for i, bucket in enumerate(buckets)
        if bucket
    ]


def git_changed_files(base_sha: str, head_sha: str, repo_root: Path = REPO_ROOT) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", "--name-only", base_sha, head_sha],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan path-aware parallel CI smoke-test shards.")
    parser.add_argument("--event", default="workflow_dispatch")
    parser.add_argument("--base-sha", default="")
    parser.add_argument("--head-sha", default="HEAD")
    parser.add_argument("--max-shards", type=int, default=4)
    parser.add_argument("--github-output", type=Path, default=None)
    args = parser.parse_args()

    all_protocols = discover_protocols(REPO_ROOT)
    changed = git_changed_files(args.base_sha, args.head_sha, REPO_ROOT) if args.event == "pull_request" and args.base_sha else []
    selected, reason = select_protocols(args.event, changed, all_protocols)
    shards = pack_shards(selected, max_shards=args.max_shards)

    plan = {
        "has_protocols": bool(shards),
        "protocol_count": len(selected),
        "reason": reason,
        "matrix": {"shard": shards},
    }
    print(json.dumps(plan, indent=2))

    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"has_protocols={'true' if shards else 'false'}\n")
            fh.write(f"reason={reason}\n")
            fh.write(f"matrix={json.dumps({'shard': shards})}\n")


if __name__ == "__main__":
    main()
