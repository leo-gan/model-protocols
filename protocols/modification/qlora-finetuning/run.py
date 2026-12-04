"""Offline QLoRA fine-tuning (4-bit NF4 + double quant + PEFT LoRA) on pinned Qwen2.5-0.5B."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paths import artifact_dir as resolve_artifact_dir, configure_offline_hf_env, hf_cache_dir

configure_offline_hf_env()

import bitsandbytes as bnb
import torch
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_compute_dtype(device: torch.device) -> torch.dtype:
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


def build_bnb_config(cfg: dict, compute_dtype: torch.dtype) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=str(cfg["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_local_gsm8k(
    dataset_id: str, revision: str, hf_cache: Path, split: str, max_samples: int, seed: int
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
    pq_file = ds_dir / "main" / f"{split}-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files={split: str(pq_file)}, split=split)
    if max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    return [{"question": row["question"], "answer": row["answer"]} for row in ds]


class MaskedGSM8KDataset(Dataset):
    """Tokenizes prompt + answer and masks prompt tokens with -100."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning of Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    compute_dtype = resolve_compute_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("qlora-finetuning", cfg["tier"])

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

    train_rows = load_local_gsm8k(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "train", int(cfg["train_samples"]), int(cfg["seed"])
    )
    train_ds = MaskedGSM8KDataset(train_rows, tokenizer, int(cfg["max_seq_len"]))
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    bnb_cfg = build_bnb_config(cfg, compute_dtype)
    device_map = {"": 0} if device.type == "cuda" else "cpu"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        quantization_config=bnb_cfg,
        device_map=device_map,
    )
    use_gc = bool(cfg.get("gradient_checkpointing", False))
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=use_gc)
    if use_gc:
        base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Note: 4-bit packed Params4bit store 2 weights per uint8 element; report exact trainable + packed counts
    packed_total_elements = sum(p.numel() for p in model.parameters())
    print(
        f"Device={device} quant={cfg['bnb_4bit_quant_type']} double_quant={cfg['bnb_4bit_use_double_quant']} "
        f"compute={compute_dtype} | trainable={trainable_params:,} (packed_elements={packed_total_elements:,})"
    )

    grad_accum = int(cfg["grad_accum_steps"])
    epochs = int(cfg["epochs"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = max(1, steps_per_epoch * epochs)

    trainable_list = [p for p in model.parameters() if p.requires_grad]
    if device.type == "cuda":
        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_list,
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        optimizer_name = "PagedAdamW8bit"
    else:
        optimizer = torch.optim.AdamW(
            trainable_list,
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        optimizer_name = "AdamW"

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_opt_steps // 10) if total_opt_steps > 2 else 0,
        num_training_steps=total_opt_steps,
    )

    start_time = time.perf_counter()
    model.train()
    step_losses: list[float] = []
    opt_step = 0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            accum_loss += outputs.loss.item()
            accum_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_loss = accum_loss / accum_count
                step_losses.append(avg_loss)
                print(f"epoch={epoch}/{epochs} step={opt_step}/{total_opt_steps} train_loss={avg_loss:.4f}")
                accum_loss = 0.0
                accum_count = 0

    wall_seconds = time.perf_counter() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    model.save_pretrained(str(artifact_dir))
    adapter_bytes = sum(
        p.stat().st_size for p in artifact_dir.rglob("*") if p.is_file() and p.name != "train_summary.json"
    )

    summary = {
        "tier": cfg["tier"],
        "device": str(device),
        "compute_dtype": str(compute_dtype),
        "optimizer": optimizer_name,
        "bnb_4bit_quant_type": cfg["bnb_4bit_quant_type"],
        "bnb_4bit_use_double_quant": bool(cfg["bnb_4bit_use_double_quant"]),
        "trainable_params": trainable_params,
        "adapter_size_mb": round(adapter_bytes / (1024**2), 3),
        "initial_step_loss": round(step_losses[0], 6) if step_losses else None,
        "final_step_loss": round(step_losses[-1], 6) if step_losses else None,
        "optimizer_steps": opt_step,
        "train_wall_seconds": round(wall_seconds, 3),
        "train_peak_vram_mb": round(peak_vram_mb, 2),
    }
    (artifact_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved QLoRA adapter to {artifact_dir} ({summary['adapter_size_mb']:.2f} MB, {wall_seconds:.1f}s)")


if __name__ == "__main__":
    main()
