"""Offline deterministic LLM evaluation harness (perplexity, exact match, Wilson CI, latency)."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paths import artifact_dir as resolve_artifact_dir, configure_offline_hf_env, hf_cache_dir

configure_offline_hf_env()

import datasets
import peft
import torch
import transformers
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:\n"


def extract_numeric_answer(text: str) -> tuple[str | None, bool]:
    """Return (extracted_number, used_hash_format)."""
    hash_match = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if hash_match:
        return hash_match.group(1).replace(",", ""), True
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return (nums[-1].replace(",", ""), False) if nums else (None, False)


def wilson_ci_95(correct: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(p * len(ordered))) - 1))
    return ordered[idx]


def load_local_gsm8k_test(
    dataset_id: str, revision: str, hf_cache: Path, max_samples: int, seed: int
) -> list[dict[str, str]]:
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
    pq_file = ds_dir / "main" / "test-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files={"test": str(pq_file)}, split="test")
    if max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    return [{"question": row["question"], "answer": row["answer"]} for row in ds]


class MaskedGSM8KDataset(Dataset):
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
def eval_token_weighted_perplexity(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float, int]:
    model.eval()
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
    return avg_loss, ppl, total_tokens


@torch.no_grad()
def eval_generation_suite(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    rows: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int,
) -> list[dict[str, object]]:
    model.eval()
    records: list[dict[str, object]] = []
    for idx, row in enumerate(rows):
        prompt = format_prompt(row["question"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        pred, used_hash = extract_numeric_answer(gen_text)
        gold, _ = extract_numeric_answer(row["answer"])
        correct = pred is not None and gold is not None and pred == gold

        records.append(
            {
                "index": idx,
                "gold_answer": gold,
                "pred_answer": pred,
                "used_hash_format": used_hash,
                "correct": correct,
                "generated_tokens": int(gen_ids.numel()),
                "latency_ms": round(elapsed_ms, 2),
                "prediction_preview": gen_text[:240],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic offline LLM evaluation harness.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local full-model checkpoint directory")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional local PEFT LoRA adapter directory")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("evaluation-harness", cfg["tier"])

    base_model_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    load_dir = args.checkpoint.expanduser() if args.checkpoint is not None else base_model_dir

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(load_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    target_label = "base"
    if args.checkpoint is not None:
        target_label = f"checkpoint:{load_dir.name}"
    if args.adapter is not None:
        adapter_path = args.adapter.expanduser()
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False).to(device)
        target_label = f"adapter:{adapter_path.name}"

    ppl_rows = load_local_gsm8k_test(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, int(cfg["ppl_samples"]), int(cfg["seed"])
    )
    gen_rows = ppl_rows[: int(cfg["gen_samples"])]
    ppl_ds = MaskedGSM8KDataset(ppl_rows, tokenizer, int(cfg["max_seq_len"]))
    ppl_loader = DataLoader(
        ppl_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    avg_loss, ppl, supervised_tokens = eval_token_weighted_perplexity(model, ppl_loader, device)
    predictions = eval_generation_suite(model, tokenizer, gen_rows, device, int(cfg["max_new_tokens"]))
    wall_seconds = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    correct_count = sum(1 for r in predictions if r["correct"])
    exact_match = correct_count / max(1, len(predictions))
    ci_lo, ci_hi = wilson_ci_95(correct_count, len(predictions))
    latencies = [float(r["latency_ms"]) for r in predictions]
    total_gen_tokens = sum(int(r["generated_tokens"]) for r in predictions)
    total_gen_sec = sum(latencies) / 1000.0
    tok_per_sec = total_gen_tokens / max(total_gen_sec, 1e-6)

    preds_path = artifact_dir / "predictions.jsonl"
    preds_path.write_text("\n".join(json.dumps(r) for r in predictions) + "\n")

    summary = {
        "tier": cfg["tier"],
        "target": target_label,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(dtype),
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "datasets": datasets.__version__,
        },
        "eval_wall_seconds": round(wall_seconds, 3),
        "eval_peak_vram_mb": round(peak_vram_mb, 2),
        "ppl_samples": len(ppl_ds),
        "supervised_tokens": supervised_tokens,
        "gen_samples": len(predictions),
        "eval_loss": round(avg_loss, 6),
        "perplexity": round(ppl, 4),
        "exact_match": round(exact_match, 4),
        "exact_match_ci95_low": round(ci_lo, 4),
        "exact_match_ci95_high": round(ci_hi, 4),
        "latency_p50_ms": round(percentile(latencies, 0.50), 2),
        "latency_p95_ms": round(percentile(latencies, 0.95), 2),
        "decode_tokens_per_sec": round(tok_per_sec, 2),
    }
    (artifact_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[{target_label}] loss={avg_loss:.4f} ppl={ppl:.2f} | "
        f"EM={exact_match:.3f} (95% CI [{ci_lo:.3f}, {ci_hi:.3f}], n={len(predictions)}) | "
        f"p50={summary['latency_p50_ms']:.0f}ms {tok_per_sec:.1f} tok/s ({wall_seconds:.1f}s)"
    )
    print(f"Saved predictions and summary to {artifact_dir}")


if __name__ == "__main__":
    main()
