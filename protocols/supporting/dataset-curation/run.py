"""Offline dataset curation: quality heuristics, MinHashLSH deduplication, and test decontamination."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paths import artifact_dir as resolve_artifact_dir, configure_offline_hf_env, hf_cache_dir

configure_offline_hf_env()

import torch
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download

PRIME_31 = (1 << 31) - 1
MASK_30 = (1 << 30) - 1


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def word_ngrams(text: str, n: int) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def has_valid_gsm8k_answer(answer: str) -> bool:
    return bool(re.search(r"####\s*-?\d[\d,]*(?:\.\d+)?", answer))


def token_repetition_ratio(text: str) -> float:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 6:
        return 0.0
    trigrams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return 1.0 - (len(set(trigrams)) / len(trigrams))


def compute_minhash_signature(shingles: set[str], a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not shingles:
        return torch.full_like(a, PRIME_31)
    vals = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") & MASK_30 for s in shingles]
    x = torch.tensor(vals, dtype=torch.int64).unsqueeze(1)
    return ((x * a.unsqueeze(0) + b.unsqueeze(0)) % PRIME_31).min(dim=0).values


def load_local_gsm8k_split(dataset_id: str, revision: str, hf_cache: Path, split: str) -> list[dict[str, str]]:
    ds_dir = Path(
        snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(hf_cache),
            allow_patterns=["main/*.parquet", "README.md"],
            local_files_only=True,
        )
    )
    pq_file = ds_dir / "main" / f"{split}-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files={split: str(pq_file)}, split=split)
    return [{"question": str(r["question"]), "answer": str(r["answer"])} for r in ds]


def curate_rows(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    cfg: dict,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    min_chars = int(cfg["min_chars"])
    max_chars = int(cfg["max_chars"])
    max_rep = float(cfg["max_repetition_ratio"])
    shingle_n = int(cfg["shingle_size"])
    num_perm = int(cfg["minhash_num_perm"])
    jaccard_thresh = float(cfg["near_dup_jaccard"])
    contam_n = int(cfg["contamination_ngram"])

    # Build n-gram contamination index over all held-out test questions
    test_ngram_index: set[str] = set()
    for row in test_rows:
        test_ngram_index.update(word_ngrams(row["question"], contam_n))

    g = torch.Generator().manual_seed(int(cfg["seed"]))
    a = torch.randint(1, MASK_30, (num_perm,), generator=g, dtype=torch.int64)
    b = torch.randint(0, MASK_30, (num_perm,), generator=g, dtype=torch.int64)

    # LSH banding: 16 bands x 4 rows (for num_perm=64) -> fast near-duplicate candidate lookup
    band_rows = 4
    num_bands = max(1, num_perm // band_rows)
    buckets: list[dict[tuple[int, ...], list[int]]] = [defaultdict(list) for _ in range(num_bands)]

    seen_exact: set[str] = set()
    kept_rows: list[dict[str, str]] = []
    kept_shingles: list[set[str]] = []

    counts = {
        "input_rows": len(train_rows),
        "dropped_quality_length": 0,
        "dropped_quality_format": 0,
        "dropped_quality_repetition": 0,
        "dropped_exact_dup": 0,
        "dropped_near_dup": 0,
        "dropped_contaminated": 0,
        "kept_rows": 0,
    }

    for row in train_rows:
        q = row["question"].strip()
        ans = row["answer"].strip()
        full_len = len(q) + len(ans)

        # Stage 1: Quality heuristics
        if full_len < min_chars or full_len > max_chars:
            counts["dropped_quality_length"] += 1
            continue
        if not has_valid_gsm8k_answer(ans):
            counts["dropped_quality_format"] += 1
            continue
        if token_repetition_ratio(q) > max_rep or token_repetition_ratio(ans) > max_rep:
            counts["dropped_quality_repetition"] += 1
            continue

        # Stage 2: Exact deduplication
        norm_q = normalize_text(q)
        exact_hash = hashlib.sha256(norm_q.encode()).hexdigest()
        if exact_hash in seen_exact:
            counts["dropped_exact_dup"] += 1
            continue

        # Stage 3: Held-out benchmark n-gram decontamination
        if word_ngrams(q, contam_n) & test_ngram_index:
            counts["dropped_contaminated"] += 1
            continue

        # Stage 4: MinHashLSH near-deduplication with exact Jaccard verification on candidates
        shingles = word_ngrams(q, shingle_n)
        sig = compute_minhash_signature(shingles, a, b)
        sig_list = sig.tolist()

        candidates: set[int] = set()
        for band_idx in range(num_bands):
            band_key = tuple(sig_list[band_idx * band_rows : (band_idx + 1) * band_rows])
            if band_key in buckets[band_idx]:
                candidates.update(buckets[band_idx][band_key])

        is_near_dup = False
        for cand_idx in candidates:
            other = kept_shingles[cand_idx]
            union_sz = len(shingles | other)
            if union_sz > 0 and (len(shingles & other) / union_sz) >= jaccard_thresh:
                is_near_dup = True
                break

        if is_near_dup:
            counts["dropped_near_dup"] += 1
            continue

        kept_idx = len(kept_rows)
        seen_exact.add(exact_hash)
        kept_rows.append({"question": q, "answer": ans})
        kept_shingles.append(shingles)
        for band_idx in range(num_bands):
            band_key = tuple(sig_list[band_idx * band_rows : (band_idx + 1) * band_rows])
            buckets[band_idx][band_key].append(kept_idx)

    counts["kept_rows"] = len(kept_rows)
    return kept_rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline dataset curation and decontamination.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("dataset-curation", cfg["tier"])

    train_rows = load_local_gsm8k_split(cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "train")
    test_rows = load_local_gsm8k_split(cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "test")
    max_rows = int(cfg["max_train_rows"])
    train_slice = train_rows[:max_rows]

    t0 = time.perf_counter()
    kept_rows, counts = curate_rows(train_slice, test_rows, cfg)
    wall_seconds = time.perf_counter() - t0

    out_jsonl = artifact_dir / "curated.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r) for r in kept_rows) + "\n")

    retention_pct = 100.0 * counts["kept_rows"] / max(1, counts["input_rows"])
    report = {
        "tier": cfg["tier"],
        "wall_seconds": round(wall_seconds, 3),
        "test_reference_rows": len(test_rows),
        "retention_pct": round(retention_pct, 2),
        "counts": counts,
    }
    (artifact_dir / "curation_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"Curated {counts['input_rows']} -> {counts['kept_rows']} rows ({retention_pct:.1f}% retained) "
        f"in {wall_seconds:.2f}s | exact_dup={counts['dropped_exact_dup']} near_dup={counts['dropped_near_dup']} "
        f"contaminated={counts['dropped_contaminated']} rep={counts['dropped_quality_repetition']}"
    )
    print(f"Saved curated dataset and report to {artifact_dir}")


if __name__ == "__main__":
    main()
