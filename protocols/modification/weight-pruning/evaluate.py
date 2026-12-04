"""Offline base-vs-pruned evaluation (perplexity, parameter count, decode speed, VRAM) on GSM8K."""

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
    hf_cache_dir,
    result_path as resolve_result_path,
)

configure_offline_hf_env()

import datasets
import torch
import transformers
import yaml
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import format_prompt, load_local_gsm8k, resolve_device, resolve_dtype, seed_everything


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
def eval_perplexity_and_speed(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    loader: DataLoader,
    sample_prompt: str,
    device: torch.device,
    bench_gen_tokens: int,
) -> dict[str, float]:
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

    avg_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))

    inputs = tokenizer(sample_prompt, return_tensors="pt").to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=bench_gen_tokens,
        min_new_tokens=bench_gen_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    gen_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])
    tok_per_sec = gen_tokens / max(elapsed, 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    return {
        "loss": avg_loss,
        "perplexity": ppl,
        "tokens_per_sec": tok_per_sec,
        "peak_vram_mb": peak_vram_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs pruned Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("weight-pruning", cfg["tier"])
    result_path = resolve_result_path("weight-pruning", cfg["tier"])

    if not (artifact_dir / "config.json").exists():
        raise FileNotFoundError(f"Pruned checkpoint not found in {artifact_dir}. Run run.py first.")

    prune_summary = {}
    summary_path = artifact_dir / "prune_summary.json"
    if summary_path.exists():
        prune_summary = json.loads(summary_path.read_text())

    model_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_rows = load_local_gsm8k(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "test", int(cfg["eval_samples"]), int(cfg["seed"])
    )
    eval_ds = EvalGSM8KDataset(eval_rows, tokenizer, int(cfg["max_seq_len"]))
    eval_loader = DataLoader(
        eval_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )
    sample_prompt = format_prompt(eval_rows[0]["question"])
    bench_tokens = int(cfg["bench_gen_tokens"])

    t0 = time.perf_counter()

    base_model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=dtype).to(device)
    base_stats = eval_perplexity_and_speed(base_model, tokenizer, eval_loader, sample_prompt, device, bench_tokens)
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pruned_model = AutoModelForCausalLM.from_pretrained(str(artifact_dir), local_files_only=True, dtype=dtype).to(device)
    pruned_stats = eval_perplexity_and_speed(pruned_model, tokenizer, eval_loader, sample_prompt, device, bench_tokens)
    eval_wall_seconds = time.perf_counter() - t0

    manifest = {
        "protocol": "weight-pruning",
        "category": "modification",
        "tier": cfg["tier"],
        "seed": int(cfg["seed"]),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(dtype),
        "model_id": cfg["model_id"],
        "model_revision": cfg["model_revision"],
        "model_license": cfg["model_license"],
        "dataset_id": cfg["dataset_id"],
        "dataset_revision": cfg["dataset_revision"],
        "dataset_license": cfg["dataset_license"],
        "pruning_mode": cfg["pruning_mode"],
        "target_sparsity": float(cfg["sparsity_ratio"]),
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
        },
        "base_disk_mb": prune_summary.get("base_disk_mb"),
        "artifact_size_mb": prune_summary.get("pruned_disk_mb"),
        "eval_wall_seconds": round(eval_wall_seconds, 3),
        "metrics": {
            "eval_samples": len(eval_ds),
            "base_params": prune_summary.get("base_params"),
            "pruned_params": prune_summary.get("pruned_params"),
            "param_reduction_pct": prune_summary.get("param_reduction_pct"),
            "achieved_linear_zero_pct": prune_summary.get("achieved_linear_zero_pct"),
            "base_eval_loss": round(base_stats["loss"], 6),
            "pruned_eval_loss": round(pruned_stats["loss"], 6),
            "loss_delta": round(pruned_stats["loss"] - base_stats["loss"], 6),
            "base_perplexity": round(base_stats["perplexity"], 4),
            "pruned_perplexity": round(pruned_stats["perplexity"], 4),
            "perplexity_delta": round(pruned_stats["perplexity"] - base_stats["perplexity"], 4),
            "base_tokens_per_sec": round(base_stats["tokens_per_sec"], 2),
            "pruned_tokens_per_sec": round(pruned_stats["tokens_per_sec"], 2),
            "base_peak_vram_mb": round(base_stats["peak_vram_mb"], 2),
            "pruned_peak_vram_mb": round(pruned_stats["peak_vram_mb"], 2),
        },
    }
    write_manifest(result_path, manifest, repo_root=REPO_ROOT)

    print(
        f"Base:   loss={base_stats['loss']:.4f} ppl={base_stats['perplexity']:.2f} "
        f"speed={base_stats['tokens_per_sec']:.2f} tok/s"
    )
    print(
        f"Pruned: loss={pruned_stats['loss']:.4f} ppl={pruned_stats['perplexity']:.2f} "
        f"speed={pruned_stats['tokens_per_sec']:.2f} tok/s "
        f"(delta_ppl={pruned_stats['perplexity'] - base_stats['perplexity']:+.4f})"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
