"""Offline base-vs-quantized evaluation (perplexity, disk size, tokens/sec, VRAM) on pinned GSM8K."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

_DATA_HOME = Path(os.environ.get("MODEL_PROTOCOLS_HOME", Path.home() / "model-protocols-data")).expanduser()
os.environ["HF_HOME"] = str(_DATA_HOME / "cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import datasets
import torch
import torchao
import transformers
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from run import resolve_data_home, resolve_device, resolve_dtype, seed_everything


def git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def format_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:\n"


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


class EvalGSM8KDataset(Dataset):
    """Prompt-masked GSM8K evaluation set aligned with Pilot 2 for cross-protocol comparison."""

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
        valid_tokens = (batch["labels"][:, 1:] != -100).sum().item()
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
    gen_elapsed = time.perf_counter() - t0
    generated_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])
    tok_per_sec = generated_tokens / max(gen_elapsed, 1e-6)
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
    parser = argparse.ArgumentParser(description="Evaluate base vs quantized Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    data_home = resolve_data_home()
    hf_cache = data_home / "cache" / "huggingface"
    artifact_dir = data_home / "artifacts" / "post-training-quantization" / cfg["tier"]
    result_path = data_home / "results" / "post-training-quantization" / f"{cfg['tier']}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    quant_ckpt = artifact_dir / "quantized_state.pt"
    if not quant_ckpt.exists():
        raise FileNotFoundError(f"Quantized state not found at {quant_ckpt}. Run run.py first.")

    quant_summary = {}
    summary_path = artifact_dir / "quant_summary.json"
    if summary_path.exists():
        quant_summary = json.loads(summary_path.read_text())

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

    eval_rows = load_local_gsm8k_test(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, int(cfg["eval_samples"]), int(cfg["seed"])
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

    t_eval_start = time.perf_counter()

    # 1. Evaluate base checkpoint
    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    base_stats = eval_perplexity_and_speed(
        base_model, tokenizer, eval_loader, sample_prompt, device, bench_tokens
    )
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Reload saved quantized artifact strictly from disk and evaluate
    model_config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    quant_model = AutoModelForCausalLM.from_config(model_config, dtype=dtype)
    state_dict = torch.load(quant_ckpt, map_location=device, weights_only=False)
    quant_model.load_state_dict(state_dict, assign=True)
    quant_model.tie_weights()
    quant_model = quant_model.to(device)

    quant_stats = eval_perplexity_and_speed(
        quant_model, tokenizer, eval_loader, sample_prompt, device, bench_tokens
    )
    eval_wall_seconds = time.perf_counter() - t_eval_start

    manifest = {
        "protocol": "post-training-quantization",
        "category": "modification",
        "tier": cfg["tier"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_sha(),
        "seed": int(cfg["seed"]),
        "device": str(device),
        "dtype": str(dtype),
        "model_id": cfg["model_id"],
        "model_revision": cfg["model_revision"],
        "model_license": cfg["model_license"],
        "dataset_id": cfg["dataset_id"],
        "dataset_revision": cfg["dataset_revision"],
        "dataset_license": cfg["dataset_license"],
        "quant_method": cfg["quant_method"],
        "group_size": int(cfg["group_size"]),
        "library_versions": {
            "torch": torch.__version__,
            "torchao": torchao.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
        },
        "base_disk_mb": quant_summary.get("base_disk_mb"),
        "quant_disk_mb": quant_summary.get("quant_disk_mb"),
        "disk_compression_ratio": quant_summary.get("disk_compression_ratio"),
        "quant_wall_seconds": quant_summary.get("quant_wall_seconds"),
        "eval_wall_seconds": round(eval_wall_seconds, 3),
        "metrics": {
            "eval_samples": len(eval_ds),
            "base_eval_loss": round(base_stats["loss"], 6),
            "quant_eval_loss": round(quant_stats["loss"], 6),
            "loss_delta": round(quant_stats["loss"] - base_stats["loss"], 6),
            "base_perplexity": round(base_stats["perplexity"], 4),
            "quant_perplexity": round(quant_stats["perplexity"], 4),
            "perplexity_delta": round(quant_stats["perplexity"] - base_stats["perplexity"], 4),
            "base_tokens_per_sec": round(base_stats["tokens_per_sec"], 2),
            "quant_tokens_per_sec": round(quant_stats["tokens_per_sec"], 2),
            "base_peak_vram_mb": round(base_stats["peak_vram_mb"], 2),
            "quant_peak_vram_mb": round(quant_stats["peak_vram_mb"], 2),
        },
    }
    result_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"Base:  loss={base_stats['loss']:.4f} ppl={base_stats['perplexity']:.2f} "
        f"speed={base_stats['tokens_per_sec']:.2f} tok/s"
    )
    print(
        f"Quant: loss={quant_stats['loss']:.4f} ppl={quant_stats['perplexity']:.2f} "
        f"speed={quant_stats['tokens_per_sec']:.2f} tok/s "
        f"(delta_ppl={quant_stats['perplexity'] - base_stats['perplexity']:+.4f})"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
