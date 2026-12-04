"""Offline evaluation comparing Parent A, Parent B, and Merged Qwen2.5-0.5B checkpoints on GSM8K."""

from __future__ import annotations

import argparse
import gc
import json
import math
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
    result_path as resolve_result_path,
)

configure_offline_hf_env()

import datasets
import safetensors
import torch
import transformers
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import (
    format_prompt,
    load_local_gsm8k,
    resolve_device,
    resolve_dtype,
    resolve_local_snapshot,
    seed_everything,
)


class EvalGSM8KDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], tokenizer: AutoTokenizer, max_seq_len: int) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            prompt_ids = tokenizer.encode(format_prompt(row["question"]), add_special_tokens=False)
            answer_ids = tokenizer.encode(row["answer"].strip(), add_special_tokens=False) + [eos_id]
            input_ids = (prompt_ids + answer_ids)[:max_seq_len]
            prompt_keep = min(len(prompt_ids), len(input_ids))
            labels = ([-100] * prompt_keep) + input_ids[prompt_keep:]
            if any(lbl != -100 for lbl in labels):
                self.samples.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append([1] * len(item["input_ids"]) + [0] * pad_n)
            labels.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@torch.no_grad()
def evaluate_checkpoint(
    model_path: Path,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    total_nll = 0.0
    total_tokens = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        valid_tokens = int((batch["labels"][:, 1:] != -100).sum().item())
        if valid_tokens > 0:
            total_nll += outputs.loss.item() * valid_tokens
            total_tokens += valid_tokens

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    avg_loss = total_nll / max(1, total_tokens)
    return {
        "loss": avg_loss,
        "perplexity": math.exp(min(avg_loss, 20.0)),
        "peak_vram_mb": peak_vram_mb,
        "eval_tokens": total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Parent A, Parent B, and Merged Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    artifact_dir = resolve_artifact_dir("model-merging", cfg["tier"])
    result_path = resolve_result_path("model-merging", cfg["tier"])
    if not (artifact_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"Merged checkpoint not found in {artifact_dir}. Run run.py first.")

    merge_summary = json.loads((artifact_dir / "merge_summary.json").read_text())

    base_dir = resolve_local_snapshot(cfg["model_id"], cfg["model_revision"])
    dir_a = resolve_local_snapshot(cfg["model_a_id"], cfg["model_a_revision"])
    dir_b = resolve_local_snapshot(cfg["model_b_id"], cfg["model_b_revision"])

    # Use a single pinned base tokenizer across all 3 models for apples-to-apples token NLL
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_rows = load_local_gsm8k(
        cfg["dataset_id"],
        cfg["dataset_revision"],
        split="test",
        max_samples=int(cfg["eval_samples"]),
    )
    eval_ds = EvalGSM8KDataset(eval_rows, tokenizer, int(cfg["max_seq_len"]))
    eval_loader = DataLoader(
        eval_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    t0 = time.perf_counter()
    parent_a = evaluate_checkpoint(dir_a, eval_loader, device, dtype)
    parent_b = evaluate_checkpoint(dir_b, eval_loader, device, dtype)
    merged = evaluate_checkpoint(artifact_dir, eval_loader, device, dtype)
    eval_wall_seconds = time.perf_counter() - t0

    best_parent_ppl = min(parent_a["perplexity"], parent_b["perplexity"])
    mean_parent_ppl = 0.5 * (parent_a["perplexity"] + parent_b["perplexity"])
    peak_vram_mb = max(parent_a["peak_vram_mb"], parent_b["peak_vram_mb"], merged["peak_vram_mb"])

    metrics = {
        "merge_method": merge_summary["merge_method"],
        "eval_samples": len(eval_ds),
        "parent_a_loss": round(parent_a["loss"], 4),
        "parent_a_perplexity": round(parent_a["perplexity"], 4),
        "parent_b_loss": round(parent_b["loss"], 4),
        "parent_b_perplexity": round(parent_b["perplexity"], 4),
        "merged_loss": round(merged["loss"], 4),
        "merged_perplexity": round(merged["perplexity"], 4),
        "delta_ppl_vs_best_parent": round(merged["perplexity"] - best_parent_ppl, 4),
        "delta_ppl_vs_mean_parent": round(merged["perplexity"] - mean_parent_ppl, 4),
        "mean_parent_cosine": merge_summary["mean_parent_cosine"],
        "mean_sign_conflict_rate": merge_summary["mean_sign_conflict_rate"],
        "peak_vram_mb": round(peak_vram_mb, 1),
    }

    write_manifest(
        result_path,
        {
            "protocol": "model-merging",
            "category": "modification",
            "tier": cfg["tier"],
            "seed": int(cfg["seed"]),
            "device": str(device),
            "model_id": cfg["model_id"],
            "model_revision": cfg["model_revision"],
            "model_license": cfg["model_license"],
            "dataset_id": cfg["dataset_id"],
            "dataset_revision": cfg["dataset_revision"],
            "dataset_license": cfg["dataset_license"],
            "library_versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "safetensors": safetensors.__version__,
                "datasets": datasets.__version__,
            },
            "artifact_size_mb": merge_summary["artifact_size_mb"],
            "train_wall_seconds": merge_summary["merge_wall_seconds"],
            "eval_wall_seconds": round(eval_wall_seconds, 3),
            "metrics": metrics,
        },
        repo_root=REPO_ROOT,
    )

    print(
        f"[model-merging:{cfg['tier']}:{merge_summary['merge_method']}] "
        f"Parent A ppl={parent_a['perplexity']:.4f} | Parent B ppl={parent_b['perplexity']:.4f} | "
        f"Merged ppl={merged['perplexity']:.4f} "
        f"(vs best: {merged['perplexity'] - best_parent_ppl:+.4f}, vs mean: {merged['perplexity'] - mean_parent_ppl:+.4f})"
    )
    print(f"Manifest written -> {result_path}")


if __name__ == "__main__":
    main()
