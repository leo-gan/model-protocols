"""Offline evaluation of Student Base vs. Distilled Student (and Teacher reference) on GSM8K."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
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
    resolve_device,
    resolve_dtype,
    seed_everything,
)


def extract_numeric_answer(text: str) -> str | None:
    hash_match = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if hash_match:
        return hash_match.group(1).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def make_eval_collate(pad_token_id: int):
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
def evaluate_answer_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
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
    return avg_loss, math.exp(min(avg_loss, 20.0))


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
        inputs = tokenizer(format_prompt(row["question"]), return_tensors="pt").to(device)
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
    parser = argparse.ArgumentParser(description="Evaluate distilled student vs base student offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("knowledge-distillation", cfg["tier"])
    result_path = resolve_result_path("knowledge-distillation", cfg["tier"])

    if not (artifact_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Distilled adapter not found in {artifact_dir}. Run run.py first.")

    train_summary = {}
    summary_path = artifact_dir / "train_summary.json"
    if summary_path.exists():
        train_summary = json.loads(summary_path.read_text())

    student_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(str(student_dir), local_files_only=True)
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
        collate_fn=make_eval_collate(tokenizer.pad_token_id),
    )
    gen_rows = eval_rows[: int(cfg.get("eval_gen_samples", 0))]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()

    # 1. Student Base vs. Distilled Student
    student_base = AutoModelForCausalLM.from_pretrained(str(student_dir), local_files_only=True, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(student_base, str(artifact_dir), is_trainable=False).to(device)

    with model.disable_adapter():
        base_loss, base_ppl = evaluate_answer_loss(model, eval_loader, device)
        base_em = evaluate_exact_match(model, tokenizer, gen_rows, device, int(cfg["max_new_tokens"]))

    distilled_loss, distilled_ppl = evaluate_answer_loss(model, eval_loader, device)
    distilled_em = evaluate_exact_match(model, tokenizer, gen_rows, device, int(cfg["max_new_tokens"]))

    del model, student_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Teacher reference perplexity when distinct from student
    teacher_loss, teacher_ppl = base_loss, base_ppl
    if cfg["teacher_model_id"] != cfg["model_id"]:
        teacher_dir = Path(
            snapshot_download(
                repo_id=cfg["teacher_model_id"],
                repo_type="model",
                revision=cfg["teacher_model_revision"],
                cache_dir=str(hf_cache),
                local_files_only=True,
            )
        )
        teacher = AutoModelForCausalLM.from_pretrained(str(teacher_dir), local_files_only=True, dtype=dtype).to(device)
        teacher_loss, teacher_ppl = evaluate_answer_loss(teacher, eval_loader, device)
        del teacher
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    eval_wall_seconds = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    manifest = {
        "protocol": "knowledge-distillation",
        "category": "creation",
        "tier": cfg["tier"],
        "seed": int(cfg["seed"]),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(dtype),
        "teacher_model_id": cfg["teacher_model_id"],
        "teacher_model_revision": cfg["teacher_model_revision"],
        "model_id": cfg["model_id"],
        "model_revision": cfg["model_revision"],
        "model_license": cfg["model_license"],
        "dataset_id": cfg["dataset_id"],
        "dataset_revision": cfg["dataset_revision"],
        "dataset_license": cfg["dataset_license"],
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "datasets": datasets.__version__,
        },
        "trainable_params": train_summary.get("trainable_params"),
        "adapter_size_mb": train_summary.get("adapter_size_mb"),
        "teacher_topk_cache_mb": train_summary.get("teacher_topk_cache_mb"),
        "train_wall_seconds": train_summary.get("train_wall_seconds"),
        "train_peak_vram_mb": train_summary.get("train_peak_vram_mb"),
        "eval_wall_seconds": round(eval_wall_seconds, 3),
        "eval_peak_vram_mb": round(peak_vram_mb, 2),
        "metrics": {
            "eval_samples": len(eval_ds),
            "eval_gen_samples": len(gen_rows),
            "teacher_eval_loss": round(teacher_loss, 6),
            "teacher_perplexity": round(teacher_ppl, 4),
            "base_eval_loss": round(base_loss, 6),
            "adapted_eval_loss": round(distilled_loss, 6),
            "loss_delta": round(distilled_loss - base_loss, 6),
            "base_perplexity": round(base_ppl, 4),
            "adapted_perplexity": round(distilled_ppl, 4),
            "base_exact_match": round(base_em, 4),
            "adapted_exact_match": round(distilled_em, 4),
        },
    }
    write_manifest(result_path, manifest, repo_root=REPO_ROOT)

    print(
        f"Teacher ({cfg['teacher_model_id']}): loss={teacher_loss:.4f} ppl={teacher_ppl:.2f}"
    )
    print(
        f"Student Base:      loss={base_loss:.4f} ppl={base_ppl:.2f} exact_match={base_em:.3f} (n={len(gen_rows)})"
    )
    print(
        f"Student Distilled: loss={distilled_loss:.4f} ppl={distilled_ppl:.2f} exact_match={distilled_em:.3f} "
        f"(delta_loss={distilled_loss - base_loss:+.4f})"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
