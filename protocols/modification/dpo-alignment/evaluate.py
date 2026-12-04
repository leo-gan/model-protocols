"""Offline held-out preference evaluation (DPO loss, reward accuracy, margin) with JSON manifest output."""

from __future__ import annotations

import argparse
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

import peft
import torch
import torch.nn.functional as F
import transformers
import yaml
from huggingface_hub import snapshot_download
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import (
    PreferencePairDataset,
    compute_response_logps,
    load_local_dpo_splits,
    make_collate_fn,
    resolve_device,
    resolve_dtype,
    seed_everything,
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DPO LoRA adapter offline on held-out preference pairs.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)
    beta = float(cfg["beta"])

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("dpo-alignment", cfg["tier"])
    result_path = resolve_result_path("dpo-alignment", cfg["tier"])

    if not (artifact_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"DPO LoRA adapter not found in {artifact_dir}. Run run.py first.")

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

    _, eval_rows = load_local_dpo_splits(
        cfg["dataset_id"],
        cfg["dataset_revision"],
        hf_cache,
        int(cfg["train_samples"]),
        int(cfg["eval_samples"]),
        int(cfg["seed"]),
    )
    eval_ds = PreferencePairDataset(eval_rows, tokenizer, int(cfg["max_seq_len"]))
    eval_loader = DataLoader(
        eval_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(artifact_dir), is_trainable=False).to(device)
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    losses: list[float] = []
    chosen_rewards: list[float] = []
    rejected_rewards: list[float] = []
    margins: list[float] = []
    base_raw_correct = 0
    adapted_raw_correct = 0
    reward_correct = 0
    total_pairs = 0

    for batch in eval_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with model.disable_adapter():
            ref_c = compute_response_logps(
                model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_labels"]
            )
            ref_r = compute_response_logps(
                model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"]
            )
        pi_c = compute_response_logps(
            model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_labels"]
        )
        pi_r = compute_response_logps(
            model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"]
        )

        rc = beta * (pi_c - ref_c)
        rr = beta * (pi_r - ref_r)
        m = rc - rr
        batch_losses = -F.logsigmoid(m)

        losses.extend(batch_losses.cpu().tolist())
        chosen_rewards.extend(rc.cpu().tolist())
        rejected_rewards.extend(rr.cpu().tolist())
        margins.extend(m.cpu().tolist())

        base_raw_correct += int((ref_c > ref_r).sum().item())
        adapted_raw_correct += int((pi_c > pi_r).sum().item())
        reward_correct += int((m > 0).sum().item())
        total_pairs += int(m.numel())

    eval_wall_seconds = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    mean_loss = sum(losses) / max(1, total_pairs)
    mean_rc = sum(chosen_rewards) / max(1, total_pairs)
    mean_rr = sum(rejected_rewards) / max(1, total_pairs)
    mean_margin = sum(margins) / max(1, total_pairs)
    reward_acc = reward_correct / max(1, total_pairs)
    base_raw_acc = base_raw_correct / max(1, total_pairs)
    adapted_raw_acc = adapted_raw_correct / max(1, total_pairs)

    manifest = {
        "protocol": "dpo-alignment",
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
        "dpo_beta": beta,
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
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
            "eval_pairs": total_pairs,
            "base_dpo_loss": round(math.log(2.0), 6),
            "adapted_dpo_loss": round(mean_loss, 6),
            "loss_delta": round(mean_loss - math.log(2.0), 6),
            "mean_chosen_reward": round(mean_rc, 4),
            "mean_rejected_reward": round(mean_rr, 4),
            "mean_reward_margin": round(mean_margin, 4),
            "implicit_reward_accuracy": round(reward_acc, 4),
            "base_raw_pref_accuracy": round(base_raw_acc, 4),
            "adapted_raw_pref_accuracy": round(adapted_raw_acc, 4),
        },
    }
    write_manifest(result_path, manifest, repo_root=REPO_ROOT)

    print(
        f"DPO Eval (n={total_pairs}): loss={mean_loss:.4f} (base=0.6931) | "
        f"reward_acc={reward_acc:.3f} margin={mean_margin:+.4f} "
        f"(chosen={mean_rc:+.3f}, rejected={mean_rr:+.3f}) | "
        f"raw_pref={base_raw_acc:.3f}->{adapted_raw_acc:.3f}"
    )
    print(f"Manifest written to {result_path}")


if __name__ == "__main__":
    main()
