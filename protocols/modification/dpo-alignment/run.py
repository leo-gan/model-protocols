"""Offline LoRA-shared-reference DPO alignment on pinned Qwen2.5-0.5B and Intel/orca_dpo_pairs."""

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

import torch
import torch.nn.functional as F
import yaml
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


def format_prompt(system: str, question: str) -> str:
    prefix = f"System: {system.strip()}\n" if system and system.strip() else ""
    return f"{prefix}User: {question.strip()}\nAssistant:\n"


def load_local_dpo_splits(
    dataset_id: str, revision: str, hf_cache: Path, train_n: int, eval_n: int, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    ds_dir = Path(
        snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    jsonl_file = ds_dir / "orca_rlhf.jsonl"
    rows: list[dict[str, str]] = []
    with jsonl_file.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("question") and item.get("chosen") and item.get("rejected"):
                rows.append(
                    {
                        "system": str(item.get("system") or ""),
                        "question": str(item["question"]),
                        "chosen": str(item["chosen"]),
                        "rejected": str(item["rejected"]),
                    }
                )
    rng = random.Random(seed)
    rng.shuffle(rows)
    # Deterministic disjoint split: first eval_n reserved strictly for evaluation, next train_n for training
    eval_rows = rows[:eval_n]
    train_rows = rows[eval_n : eval_n + train_n]
    return train_rows, eval_rows


class PreferencePairDataset(Dataset):
    """Tokenizes (prompt+chosen) and (prompt+rejected) pairs with -100 masking on prompt tokens."""

    def __init__(self, rows: list[dict[str, str]], tokenizer: AutoTokenizer, max_seq_len: int) -> None:
        self.pairs: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            prompt_ids = tokenizer.encode(format_prompt(row["system"], row["question"]), add_special_tokens=False)
            chosen_ids = tokenizer.encode(row["chosen"].strip(), add_special_tokens=False) + [eos_id]
            rejected_ids = tokenizer.encode(row["rejected"].strip(), add_special_tokens=False) + [eos_id]

            # Leave room for response tokens when prompts are long
            max_prompt = max(16, max_seq_len // 2)
            prompt_ids = prompt_ids[:max_prompt]

            c_input = (prompt_ids + chosen_ids)[:max_seq_len]
            r_input = (prompt_ids + rejected_ids)[:max_seq_len]
            c_labels = ([-100] * len(prompt_ids)) + c_input[len(prompt_ids) :]
            r_labels = ([-100] * len(prompt_ids)) + r_input[len(prompt_ids) :]
            if any(x != -100 for x in c_labels) and any(x != -100 for x in r_labels):
                self.pairs.append(
                    {
                        "chosen_input_ids": c_input,
                        "chosen_labels": c_labels,
                        "rejected_input_ids": r_input,
                        "rejected_labels": r_labels,
                    }
                )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.pairs[idx]


def make_collate_fn(pad_token_id: int):
    def _pad(seqs: list[list[int]], pad_val: int) -> torch.Tensor:
        max_len = max(len(s) for s in seqs)
        return torch.tensor([s + [pad_val] * (max_len - len(s)) for s in seqs], dtype=torch.long)

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        c_in = _pad([b["chosen_input_ids"] for b in batch], pad_token_id)
        c_lbl = _pad([b["chosen_labels"] for b in batch], -100)
        r_in = _pad([b["rejected_input_ids"] for b in batch], pad_token_id)
        r_lbl = _pad([b["rejected_labels"] for b in batch], -100)
        return {
            "chosen_input_ids": c_in,
            "chosen_attention_mask": (c_in != pad_token_id).long(),
            "chosen_labels": c_lbl,
            "rejected_input_ids": r_in,
            "rejected_attention_mask": (r_in != pad_token_id).long(),
            "rejected_labels": r_lbl,
        }

    return collate


def compute_response_logps(
    model: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Sum per-token log-probabilities strictly over unmasked response tokens."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    shift_logits = outputs.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * valid_mask).sum(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DPO LoRA adapter on Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("dpo-alignment", cfg["tier"])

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

    train_rows, _ = load_local_dpo_splits(
        cfg["dataset_id"],
        cfg["dataset_revision"],
        hf_cache,
        int(cfg["train_samples"]),
        int(cfg["eval_samples"]),
        int(cfg["seed"]),
    )
    train_ds = PreferencePairDataset(train_rows, tokenizer, int(cfg["max_seq_len"]))
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    )
    if cfg.get("gradient_checkpointing", False):
        if hasattr(base_model, "activation_checkpointing_enable"):
            base_model.activation_checkpointing_enable()
        else:
            base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
        base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(cfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    beta = float(cfg["beta"])
    print(
        f"Device={device} dtype={dtype} beta={beta} | "
        f"trainable={trainable_params:,}/{total_params:,} ({100.0 * trainable_params / total_params:.3f}%)"
    )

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

    start_time = time.perf_counter()
    model.train()
    step_losses: list[float] = []
    opt_step = 0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_margin = 0.0
        accum_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}

            # Reference log-probs from the exact same frozen base weights (zero extra model copy in VRAM)
            with torch.no_grad(), model.disable_adapter():
                ref_chosen_lp = compute_response_logps(
                    model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_labels"]
                )
                ref_rejected_lp = compute_response_logps(
                    model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"]
                )

            pi_chosen_lp = compute_response_logps(
                model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_labels"]
            )
            pi_rejected_lp = compute_response_logps(
                model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"]
            )

            margins = beta * ((pi_chosen_lp - ref_chosen_lp) - (pi_rejected_lp - ref_rejected_lp))
            dpo_batch_loss = -F.logsigmoid(margins).mean()
            (dpo_batch_loss / grad_accum).backward()

            accum_loss += dpo_batch_loss.item()
            accum_margin += margins.detach().mean().item()
            accum_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_loss = accum_loss / accum_count
                avg_margin = accum_margin / accum_count
                step_losses.append(avg_loss)
                print(
                    f"epoch={epoch}/{epochs} step={opt_step}/{total_opt_steps} "
                    f"dpo_loss={avg_loss:.4f} margin={avg_margin:+.4f}"
                )
                accum_loss = 0.0
                accum_margin = 0.0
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
        "dtype": str(dtype),
        "beta": beta,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "adapter_size_mb": round(adapter_bytes / (1024**2), 3),
        "initial_step_loss": round(step_losses[0], 6) if step_losses else None,
        "final_step_loss": round(step_losses[-1], 6) if step_losses else None,
        "optimizer_steps": opt_step,
        "train_wall_seconds": round(wall_seconds, 3),
        "train_peak_vram_mb": round(peak_vram_mb, 2),
    }
    (artifact_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved DPO LoRA adapter to {artifact_dir} ({summary['adapter_size_mb']:.2f} MB, {wall_seconds:.1f}s)")


if __name__ == "__main__":
    main()
