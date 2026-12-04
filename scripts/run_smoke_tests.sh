#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export MODEL_PROTOCOLS_HOME="${MODEL_PROTOCOLS_HOME:-$HOME/model-protocols-data}"

if [[ $# -gt 0 ]]; then
  PROTOCOLS=("$@")
elif [[ -d "$REPO_ROOT/protocols" ]]; then
  mapfile -t PROTOCOLS < <(find "$REPO_ROOT/protocols" -mindepth 2 -maxdepth 2 -type d | sort)
else
  PROTOCOLS=()
fi

if [[ ${#PROTOCOLS[@]} -eq 0 ]]; then
  echo "No protocols found yet; skipping smoke tests."
  exit 0
fi

INITIAL_GIT_STATUS="$(git -C "$REPO_ROOT" status --porcelain)"
SUMMARY=()
TOTAL_START=$SECONDS

for proto in "${PROTOCOLS[@]}"; do
  if [[ ! -f "$proto/pyproject.toml" ]]; then
    continue
  fi
  rel="${proto#"$REPO_ROOT"/}"
  echo "============================================================"
  echo "Smoke testing: $rel"
  echo "============================================================"
  proto_start=$SECONDS

  (
    cd "$proto"
    uv run --frozen python mechanism.py
    uv run --frozen python prepare.py --config configs/smoke.yaml
    HF_HUB_OFFLINE=1 uv run --frozen python run.py --config configs/smoke.yaml
    HF_HUB_OFFLINE=1 uv run --frozen python evaluate.py --config configs/smoke.yaml
  )

  elapsed=$((SECONDS - proto_start))
  SUMMARY+=("$rel: PASS (${elapsed}s)")
done

FINAL_GIT_STATUS="$(git -C "$REPO_ROOT" status --porcelain)"
if [[ "$INITIAL_GIT_STATUS" != "$FINAL_GIT_STATUS" ]]; then
  echo "ERROR: Smoke tests dirtied the Git repository!" >&2
  git -C "$REPO_ROOT" status --short >&2
  exit 1
fi

total_elapsed=$((SECONDS - TOTAL_START))
echo "============================================================"
echo "Smoke Test Summary (total: ${total_elapsed}s, git tree clean)"
echo "============================================================"
for line in "${SUMMARY[@]}"; do
  echo "  - $line"
done
