"""Offline base-vs-adapted LoRA evaluation on pinned GSM8K with JSON manifest output."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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
import peft
import torch
import transformers
import yaml
from huggingface_hub import snapshot_download
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import (
    MaskedGSM8KDataset,
    format_prompt,
    load_local_gsm8k,
    make_collate_fn,
    resolve_data_home,
    resolve_device,
    resolve_dtype,
    seed_everything,
)


def git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def extract_numeric_answer(text: str) -> str | None:
    hash_match = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if hash_match:
        return hash_match.group(1).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


@torch.no_grad()
def evaluate_answer_loss(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        # Causal LM shifts labels by 1 internally; count supervised target tokens
        valid_tokens = (batch["labels"][:, 1:] != -100).sum().item()
        if valid_tokens > 0:
            total_nll += outputs.loss.item() * valid_tokens
            total_tokens += valid_tokens
    avg_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl


@torch.no_grad()
def evaluate_exact_match(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    rows: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int,
) -> float:
    if not rows:
        return 0.0
    model.eval()
    correct = 0
    for row in rows:
        prompt = format_prompt(row["question"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        pred = extract_numeric_answer(gen_text)
        gold = extract_numeric_answer(row["answer"])
        if pred is not None and gold is not None and pred == gold:
            correct += 1
    return correct / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA-adapted Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    data_home = resolve_data_home()
    hf_cache = data_home / "cache" / "huggingface"
    artifact_dir = data_home / "artifacts" / "lora-finetuning" / cfg["tier"]
    result_path = data_home / "results" / "lora-finetuning" / f"{cfg['tier']}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    if not (artifact_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"LoRA adapter not found in {artifact_dir}. Run run.py first.")

    train_summary = {}
    summary_path = artifact_dir / "train_summary.json"
    if summary_path.exists():
        train_summary = json.loads(summary_path.read_text())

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
    eval_ds = MaskedGSM8KDataset(eval_rows, tokenizer, int(cfg["max_seq_len"]))
    eval_loader = DataLoader(
        eval_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )
    gen_rows = eval_rows[: int(cfg.get("eval_gen_samples", 0))]

    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()

    # Load adapter once; toggle disable_adapter() for exact base vs. adapted comparison on same weights
    model = PeftModel.from_pretrained(base_model, str(artifact_dir), is_trainable=False).to(device)

    with model.disable_adapter():
        base_loss, base_ppl = evaluate_answer_loss(model, eval_loader, device)
        base_em = evaluate_exact_match(model, tokenizer, gen_rows, device, int(cfg["max_new_tokens"]))

    adapted_loss, adapted_ppl = evaluate_answer_loss(model, eval_loader, device)
    adapted_em = evaluate_exact_match(model, tokenizer, gen_rows, device, int(cfg["max_new_tokens"]))

    eval_wall_seconds = time.perf_counter() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    manifest = {
        "protocol": "lora-finetuning",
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
        "lora_config": {
            "r": int(cfg["lora_r"]),
            "alpha": int(cfg["lora_alpha"]),
            "dropout": float(cfg["lora_dropout"]),
            "target_modules": list(cfg["target_modules"]),
        },
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "datasets": datasets.__version__,
        },
        "trainable_params": train_summary.get("trainable_params"),
        "total_params": train_summary.get("total_params"),
        "trainable_pct": train_summary.get("trainable_pct"),
        "adapter_size_mb": train_summary.get("adapter_size_mb"),
        "train_wall_seconds": train_summary.get("train_wall_seconds"),
        "train_peak_vram_mb": train_summary.get("train_peak_vram_mb"),
        "eval_wall_seconds": round(eval_wall_seconds, 3),
        "eval_peak_vram_mb": round(peak_vram_mb, 2),
        "metrics": {
            "eval_samples": len(eval_ds),
            "eval_gen_samples": len(gen_rows),
            "base_eval_loss": round(base_loss, 6),
            "adapted_eval_loss": round(adapted_loss, 6),
            "loss_delta": round(adapted_loss - base_loss, 6),
            "base_perplexity": round(base_ppl, 4),
            "adapted_perplexity": round(adapted_ppl, 4),
            "base_exact_match": round(base_em, 4),
            "adapted_exact_match": round(adapted_em, 4),
        },
    }
    result_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"Base:    loss={base_loss:.4f} ppl={base_ppl:.2f} exact_match={base_em:.3f} (n={len(gen_rows)})"
    )
    print(
        f"Adapted: loss={adapted_loss:.4f} ppl={adapted_ppl:.2f} exact_match={adapted_em:.3f} "
        f"(delta_loss={adapted_loss - base_loss:+.4f})"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
