"""Offline two-stage top-K logit Knowledge Distillation (Qwen2.5-1.5B -> Qwen2.5-0.5B)."""

from __future__ import annotations

import argparse
import gc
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

import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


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


@torch.no_grad()
def extract_teacher_topk(
    teacher_dir: Path,
    samples: list[dict[str, list[int]]],
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[dict[str, torch.Tensor]], float, float]:
    """Run teacher once to cache sparse top-K logits at supervised positions, then release VRAM."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    teacher.eval()

    cached: list[dict[str, torch.Tensor]] = []
    for sample in samples:
        input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor(sample["labels"], dtype=torch.long)
        valid_pos = (labels[1:] != -100).nonzero(as_tuple=False).squeeze(-1)

        logits = teacher(input_ids=input_ids).logits[0, :-1, :]  # (seq-1, vocab)
        sup_logits = logits[valid_pos.to(device)]  # (n_valid, vocab)
        vals, idx = torch.topk(sup_logits, k=top_k, dim=-1)
        cached.append(
            {
                "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
                "labels": labels,
                "valid_pos": valid_pos.to(torch.int16),
                "teacher_idx": idx.cpu().to(torch.int32),
                "teacher_vals": vals.cpu().to(torch.float16),
            }
        )

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return cached, elapsed, peak_vram


class TopKDistillDataset(Dataset):
    def __init__(self, records: list[dict[str, torch.Tensor]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.records[idx]


def make_kd_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, object]:
        max_len = max(item["input_ids"].numel() for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            n = item["input_ids"].numel()
            pad_n = max_len - n
            input_ids.append(torch.cat([item["input_ids"], torch.full((pad_n,), pad_token_id, dtype=torch.long)]))
            attention_mask.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad_n, dtype=torch.long)]))
            labels.append(torch.cat([item["labels"], torch.full((pad_n,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
            "valid_pos": [item["valid_pos"] for item in batch],
            "teacher_idx": [item["teacher_idx"] for item in batch],
            "teacher_vals": [item["teacher_vals"] for item in batch],
        }

    return collate


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline top-K logit knowledge distillation.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("knowledge-distillation", cfg["tier"])

    student_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    teacher_dir = Path(
        snapshot_download(
            repo_id=cfg["teacher_model_id"],
            repo_type="model",
            revision=cfg["teacher_model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(str(student_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_local_gsm8k(
        cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "train", int(cfg["train_samples"]), int(cfg["seed"])
    )
    raw_ds = MaskedGSM8KDataset(train_rows, tokenizer, int(cfg["max_seq_len"]))

    # Stage 1: Offline sparse top-K teacher logit extraction
    top_k = int(cfg["top_k_logits"])
    cached_records, teacher_seconds, teacher_peak_vram_mb = extract_teacher_topk(
        teacher_dir, raw_ds.samples, top_k, device, dtype
    )
    topk_cache_path = artifact_dir / "teacher_topk.pt"
    torch.save(cached_records, topk_cache_path)
    topk_mb = topk_cache_path.stat().st_size / (1024**2)
    print(
        f"Stage 1 (Teacher {cfg['teacher_model_id']}): extracted top-{top_k} logits for {len(cached_records)} "
        f"samples in {teacher_seconds:.1f}s ({topk_mb:.2f} MB cache, peak VRAM={teacher_peak_vram_mb:.0f} MB)"
    )

    # Stage 2: Distill into Student + LoRA adapter (teacher already freed from VRAM)
    kd_ds = TopKDistillDataset(cached_records)
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        kd_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=make_kd_collate_fn(tokenizer.pad_token_id),
    )

    student_base = AutoModelForCausalLM.from_pretrained(
        str(student_dir),
        local_files_only=True,
        dtype=dtype,
    )
    if cfg.get("gradient_checkpointing", False):
        if hasattr(student_base, "activation_checkpointing_enable"):
            student_base.activation_checkpointing_enable()
        else:
            student_base.gradient_checkpointing_enable()
        student_base.enable_input_require_grads()
        student_base.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(student_base, lora_cfg).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    temperature = float(cfg["kd_temperature"])
    alpha = float(cfg["kd_alpha"])
    grad_accum = int(cfg["grad_accum_steps"])
    epochs = int(cfg["epochs"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = max(1, steps_per_epoch * epochs)

    trainable_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_list,
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_opt_steps // 10) if total_opt_steps > 2 else 0,
        num_training_steps=total_opt_steps,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_train = time.perf_counter()
    model.train()
    step_losses: list[float] = []
    opt_step = 0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_total = 0.0
        accum_kl = 0.0
        accum_ce = 0.0
        accum_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            hard_ce = outputs.loss

            # Sparse top-K KL divergence strictly on supervised answer tokens
            kl_sum = torch.tensor(0.0, device=device)
            kl_tokens = 0
            for i in range(input_ids.size(0)):
                vpos = batch["valid_pos"][i].to(device=device, dtype=torch.long)
                t_idx = batch["teacher_idx"][i].to(device=device, dtype=torch.long)
                t_vals = batch["teacher_vals"][i].to(device=device, dtype=torch.float32)

                s_logits_sup = outputs.logits[i, vpos, :].float()  # (n_valid, vocab)
                s_topk = s_logits_sup.gather(dim=-1, index=t_idx)  # (n_valid, K)
                p_teacher = F.softmax(t_vals / temperature, dim=-1)
                log_p_student = F.log_softmax(s_topk / temperature, dim=-1)
                kl_sum = kl_sum + F.kl_div(log_p_student, p_teacher, reduction="sum") * (temperature ** 2)
                kl_tokens += int(vpos.numel())

            soft_kl = kl_sum / max(1, kl_tokens)
            total_loss = (1.0 - alpha) * hard_ce + alpha * soft_kl
            (total_loss / grad_accum).backward()

            accum_total += total_loss.item()
            accum_kl += soft_kl.item()
            accum_ce += hard_ce.item()
            accum_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_tot = accum_total / accum_count
                step_losses.append(avg_tot)
                print(
                    f"epoch={epoch}/{epochs} step={opt_step}/{total_opt_steps} "
                    f"kd_total={avg_tot:.4f} (ce={accum_ce/accum_count:.4f}, kl={accum_kl/accum_count:.4f})"
                )
                accum_total = accum_kl = accum_ce = 0.0
                accum_count = 0

    student_train_seconds = time.perf_counter() - t_train
    student_peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    model.save_pretrained(str(artifact_dir))
    adapter_bytes = sum(
        p.stat().st_size
        for p in artifact_dir.rglob("*")
        if p.is_file() and p.name not in {"train_summary.json", "teacher_topk.pt"}
    )

    summary = {
        "tier": cfg["tier"],
        "device": str(device),
        "dtype": str(dtype),
        "teacher_model_id": cfg["teacher_model_id"],
        "teacher_model_revision": cfg["teacher_model_revision"],
        "top_k_logits": top_k,
        "kd_temperature": temperature,
        "kd_alpha": alpha,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "adapter_size_mb": round(adapter_bytes / (1024**2), 3),
        "teacher_topk_cache_mb": round(topk_mb, 3),
        "teacher_extract_seconds": round(teacher_seconds, 3),
        "teacher_peak_vram_mb": round(teacher_peak_vram_mb, 2),
        "train_wall_seconds": round(teacher_seconds + student_train_seconds, 3),
        "student_train_seconds": round(student_train_seconds, 3),
        "train_peak_vram_mb": round(max(teacher_peak_vram_mb, student_peak_vram_mb), 2),
        "student_peak_vram_mb": round(student_peak_vram_mb, 2),
    }
    (artifact_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Saved distilled student adapter to {artifact_dir} ({summary['adapter_size_mb']:.2f} MB, "
        f"total={summary['train_wall_seconds']:.1f}s, peak VRAM={summary['train_peak_vram_mb']:.0f} MB)"
    )


if __name__ == "__main__":
    main()
