"""Offline unstructured (Magnitude / Wanda) and structured SwiGLU MLP pruning on pinned Qwen2.5-0.5B."""

from __future__ import annotations

import argparse
import json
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
import torch.nn as nn
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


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


def iter_transformer_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name != "lm_head"
    ]


@torch.no_grad()
def collect_input_l2_norms(
    model: nn.Module,
    target_modules: list[tuple[str, nn.Linear]],
    tokenizer: AutoTokenizer,
    calib_rows: list[dict[str, str]],
    max_seq_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Accumulate per-channel input L2 norms ||X_j||_2 via forward pre-hooks."""
    sq_sums: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(layer_name: str):
        def hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach().float()
            flat = x.reshape(-1, x.shape[-1])
            col_sq = (flat * flat).sum(dim=0).cpu()
            if layer_name not in sq_sums:
                sq_sums[layer_name] = col_sq
            else:
                sq_sums[layer_name] += col_sq

        return hook

    for name, mod in target_modules:
        handles.append(mod.register_forward_pre_hook(make_hook(name)))

    model.eval()
    for row in calib_rows:
        text = format_prompt(row["question"]) + row["answer"].strip()
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len).to(device)
        model(**enc)

    for h in handles:
        h.remove()

    return {name: torch.sqrt(val.clamp(min=1e-12)) for name, val in sq_sums.items()}


@torch.no_grad()
def apply_unstructured_pruning(
    linears: list[tuple[str, nn.Linear]],
    sparsity: float,
    act_norms: dict[str, torch.Tensor] | None,
) -> tuple[int, int]:
    """Zero lowest-importance weights per output row; return (zeroed_weights, total_linear_weights)."""
    zeroed = 0
    total = 0
    for name, mod in linears:
        w = mod.weight.data
        w_abs = w.float().abs()
        if act_norms is not None and name in act_norms:
            score = w_abs * act_norms[name].to(w.device).unsqueeze(0)
        else:
            score = w_abs
        k = int(w.shape[1] * sparsity)
        if k > 0:
            thresh = torch.kthvalue(score, k, dim=1, keepdim=True).values
            mask = score > thresh
            w.mul_(mask)
        zeroed += int((w == 0).sum().item())
        total += w.numel()
    return zeroed, total


@torch.no_grad()
def apply_structured_mlp_pruning(
    model: nn.Module,
    sparsity: float,
    act_norms: dict[str, torch.Tensor],
) -> tuple[int, int]:
    """Physically slice SwiGLU MLP intermediate neurons (gate_proj, up_proj, down_proj) across all layers."""
    orig_intermediate = int(model.config.intermediate_size)
    # Round keep_k to a multiple of 8 for Tensor Core efficiency
    raw_keep = max(8, int(round(orig_intermediate * (1.0 - sparsity))))
    keep_k = max(8, (raw_keep // 8) * 8)

    for idx, layer in enumerate(model.model.layers):
        down_name = f"model.layers.{idx}.mlp.down_proj"
        mlp = layer.mlp
        w_down = mlp.down_proj.weight.data  # (hidden, intermediate)
        col_w_norm = w_down.float().norm(p=2, dim=0)
        col_x_norm = act_norms[down_name].to(w_down.device)
        scores = col_w_norm * col_x_norm
        keep_idx = torch.topk(scores, k=keep_k, largest=True).indices.sort().values

        # Replace projections with physically smaller nn.Linear modules
        for proj_name in ("gate_proj", "up_proj"):
            old = getattr(mlp, proj_name)
            new_lin = nn.Linear(old.in_features, keep_k, bias=old.bias is not None, device=old.weight.device, dtype=old.weight.dtype)
            new_lin.weight.data.copy_(old.weight.data[keep_idx, :])
            if old.bias is not None:
                new_lin.bias.data.copy_(old.bias.data[keep_idx])
            setattr(mlp, proj_name, new_lin)

        old_down = mlp.down_proj
        new_down = nn.Linear(keep_k, old_down.out_features, bias=old_down.bias is not None, device=old_down.weight.device, dtype=old_down.weight.dtype)
        new_down.weight.data.copy_(old_down.weight.data[:, keep_idx])
        if old_down.bias is not None:
            new_down.bias.data.copy_(old_down.bias.data)
        mlp.down_proj = new_down

    model.config.intermediate_size = keep_k
    return orig_intermediate, keep_k


def main() -> None:
    parser = argparse.ArgumentParser(description="Prune pinned Qwen2.5-0.5B offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    dtype = resolve_dtype(device)

    hf_cache = hf_cache_dir()
    artifact_dir = resolve_artifact_dir("weight-pruning", cfg["tier"])

    model_dir = Path(
        snapshot_download(
            repo_id=cfg["model_id"],
            repo_type="model",
            revision=cfg["model_revision"],
            cache_dir=str(hf_cache),
            local_files_only=True,
        )
    )
    base_disk_mb = (model_dir / "model.safetensors").stat().st_size / (1024**2)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()
    base_params = sum(p.numel() for p in model.parameters())

    mode = str(cfg["pruning_mode"])
    sparsity = float(cfg["sparsity_ratio"])
    linears = iter_transformer_linears(model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    achieved_linear_sparsity = 0.0
    intermediate_before = int(model.config.intermediate_size)
    intermediate_after = intermediate_before

    if mode == "magnitude_unstructured":
        zeroed, total = apply_unstructured_pruning(linears, sparsity, act_norms=None)
        achieved_linear_sparsity = zeroed / max(1, total)
    elif mode == "wanda_unstructured":
        calib_rows = load_local_gsm8k(
            cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "train", int(cfg["calib_samples"]), int(cfg["seed"])
        )
        act_norms = collect_input_l2_norms(model, linears, tokenizer, calib_rows, int(cfg["max_seq_len"]), device)
        zeroed, total = apply_unstructured_pruning(linears, sparsity, act_norms=act_norms)
        achieved_linear_sparsity = zeroed / max(1, total)
    elif mode == "structured_mlp":
        calib_rows = load_local_gsm8k(
            cfg["dataset_id"], cfg["dataset_revision"], hf_cache, "train", int(cfg["calib_samples"]), int(cfg["seed"])
        )
        down_linears = [(n, m) for n, m in linears if n.endswith(".mlp.down_proj")]
        act_norms = collect_input_l2_norms(model, down_linears, tokenizer, calib_rows, int(cfg["max_seq_len"]), device)
        intermediate_before, intermediate_after = apply_structured_mlp_pruning(model, sparsity, act_norms)
    else:
        raise ValueError(f"Unsupported pruning_mode: {mode}")

    prune_wall_seconds = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    pruned_params = sum(p.numel() for p in model.parameters())
    model = model.to("cpu")
    model.save_pretrained(str(artifact_dir), safe_serialization=True)
    pruned_disk_mb = (artifact_dir / "model.safetensors").stat().st_size / (1024**2)

    summary = {
        "tier": cfg["tier"],
        "device": str(device),
        "dtype": str(dtype),
        "pruning_mode": mode,
        "target_sparsity": sparsity,
        "achieved_linear_zero_pct": round(100.0 * achieved_linear_sparsity, 2),
        "base_params": base_params,
        "pruned_params": pruned_params,
        "param_reduction_pct": round(100.0 * (1.0 - pruned_params / base_params), 2),
        "intermediate_size_before": intermediate_before,
        "intermediate_size_after": intermediate_after,
        "base_disk_mb": round(base_disk_mb, 2),
        "pruned_disk_mb": round(pruned_disk_mb, 2),
        "prune_wall_seconds": round(prune_wall_seconds, 3),
        "prune_peak_vram_mb": round(peak_vram_mb, 2),
    }
    (artifact_dir / "prune_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"Pruned ({mode}, target={sparsity:.0%}) in {prune_wall_seconds:.2f}s | "
        f"params: {base_params:,} -> {pruned_params:,} (-{summary['param_reduction_pct']:.1f}%) | "
        f"linear zeros: {summary['achieved_linear_zero_pct']:.1f}% | "
        f"disk: {base_disk_mb:.1f} -> {pruned_disk_mb:.1f} MB"
    )
    print(f"Saved pruned model to {artifact_dir}")


if __name__ == "__main__":
    main()
