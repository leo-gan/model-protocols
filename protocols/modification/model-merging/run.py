"""Offline zero-training model merging (SLERP, TIES, DARE-TIES) across pinned Qwen2.5-0.5B checkpoints."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paths import (
    artifact_dir as resolve_artifact_dir,
    configure_offline_hf_env,
    hf_cache_dir,
)

configure_offline_hf_env()

import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from mechanism import dare_drop_rescale, slerp


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def format_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:\n"


def load_local_gsm8k(dataset_id: str, dataset_revision: str, split: str, max_samples: int) -> list[dict[str, str]]:
    from datasets import load_dataset

    dataset_dir = Path(
        snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            revision=dataset_revision,
            cache_dir=str(hf_cache_dir()),
            allow_patterns=["main/*.parquet", "README.md"],
            local_files_only=True,
        )
    )
    parquet_path = dataset_dir / "main" / f"{split}-00000-of-00001.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Expected cached GSM8K split missing: {parquet_path}")
    ds = load_dataset("parquet", data_files={split: str(parquet_path)}, split=split)
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))
    return [{"question": row["question"], "answer": row["answer"]} for row in ds]


def _trim_task_vector(tv: torch.Tensor, density: float) -> torch.Tensor:
    """Keep top-density fraction by magnitude using deterministic strided quantile for large tensors."""
    if density >= 1.0:
        return tv
    flat_abs = tv.abs().reshape(-1)
    numel = flat_abs.numel()
    # torch.quantile caps input size at 2^24 (~16M); deterministic stride handles 136M-param embeddings cleanly
    step = max(1, numel // 1_000_000)
    sample = flat_abs[::step]
    thresh = torch.quantile(sample, 1.0 - density)
    return torch.where(tv.abs() >= thresh, tv, torch.zeros_like(tv))


def _elect_and_average(task_vectors: list[torch.Tensor]) -> torch.Tensor:
    """TIES sign election and disjoint mean over pre-trimmed or DARE-sparsified task vectors."""
    stacked = torch.stack(task_vectors, dim=0)
    elected_sign = torch.sign(stacked.sum(dim=0))
    aligned = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned).sum(dim=0)
    aligned_cnt = aligned.sum(dim=0).clamp(min=1)
    return aligned_sum / aligned_cnt


def resolve_local_snapshot(repo_id: str, revision: str) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            cache_dir=str(hf_cache_dir()),
            local_files_only=True,
        )
    )


def copy_model_metadata(src_dir: Path, dst_dir: Path) -> None:
    """Copy non-weight HF config and tokenizer files so the merged artifact loads via from_pretrained."""
    metadata_files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ]
    for name in metadata_files:
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, dst_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge two pinned Qwen2.5-0.5B checkpoints offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed = int(cfg["seed"])
    seed_everything(seed)

    method = str(cfg["merge_method"]).lower()
    if method not in {"slerp", "ties", "dare_ties"}:
        raise ValueError(f"Unsupported merge_method={method!r}; expected slerp, ties, or dare_ties")

    base_dir = resolve_local_snapshot(cfg["model_id"], cfg["model_revision"])
    dir_a = resolve_local_snapshot(cfg["model_a_id"], cfg["model_a_revision"])
    dir_b = resolve_local_snapshot(cfg["model_b_id"], cfg["model_b_revision"])

    artifact_dir = resolve_artifact_dir("model-merging", cfg["tier"])
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[model-merging:{cfg['tier']}] method={method} | "
        f"A={cfg['model_a_id']} | B={cfg['model_b_id']} | base={cfg['model_id']}"
    )

    t0 = time.perf_counter()
    generator = torch.Generator(device="cpu").manual_seed(seed)

    merged_tensors: dict[str, torch.Tensor] = {}
    cosine_sims: list[float] = []
    tv_a_norms: list[float] = []
    tv_b_norms: list[float] = []
    sign_conflict_ratios: list[float] = []
    total_params = 0

    with (
        safe_open(base_dir / "model.safetensors", framework="pt", device="cpu") as f_base,
        safe_open(dir_a / "model.safetensors", framework="pt", device="cpu") as f_a,
        safe_open(dir_b / "model.safetensors", framework="pt", device="cpu") as f_b,
    ):
        keys_a = list(f_a.keys())
        keys_b = set(f_b.keys())
        keys_base = set(f_base.keys())
        if set(keys_a) != keys_b or set(keys_a) != keys_base:
            raise ValueError("Parent and base checkpoints have mismatched state_dict keys.")

        for key in keys_a:
            wa = f_a.get_tensor(key)
            wb = f_b.get_tensor(key)
            if wa.shape != wb.shape:
                raise ValueError(f"Shape mismatch for {key}: {wa.shape} vs {wb.shape}")

            orig_dtype = wa.dtype
            total_params += wa.numel()

            wa_f = wa.float()
            wb_f = wb.float()

            # Use float64 dot/norm to prevent fp32 summation drift on 136M-param embeddings
            wa_d, wb_d = wa_f.double(), wb_f.double()
            na, nb = wa_d.norm().item(), wb_d.norm().item()
            if na > 1e-8 and nb > 1e-8:
                cos_val = max(-1.0, min(1.0, float((wa_d * wb_d).sum().item() / (na * nb))))
                cosine_sims.append(cos_val)

            if method == "slerp":
                t_val = float(cfg.get("slerp_t", 0.5))
                merged_f = slerp(wa_f.reshape(-1), wb_f.reshape(-1), t=t_val).reshape(wa.shape)
            else:
                w0_f = f_base.get_tensor(key).float()
                tv_a = wa_f - w0_f
                tv_b = wb_f - w0_f
                tv_a_norms.append(float(tv_a.norm().item()))
                tv_b_norms.append(float(tv_b.norm().item()))

                both_nz = (tv_a != 0) & (tv_b != 0)
                if both_nz.any():
                    conflicts = ((tv_a * tv_b) < 0) & both_nz
                    sign_conflict_ratios.append(float(conflicts.sum().item() / both_nz.sum().item()))

                scaling = float(cfg.get("scaling", 1.0))
                if method == "ties":
                    density = float(cfg.get("density", 0.5))
                    trimmed_a = _trim_task_vector(tv_a, density=density)
                    trimmed_b = _trim_task_vector(tv_b, density=density)
                    delta = _elect_and_average([trimmed_a, trimmed_b])
                else:  # dare_ties
                    drop_rate = float(cfg.get("drop_rate", 0.5))
                    dare_a = dare_drop_rescale(tv_a, drop_rate=drop_rate, generator=generator)
                    dare_b = dare_drop_rescale(tv_b, drop_rate=drop_rate, generator=generator)
                    delta = _elect_and_average([dare_a, dare_b])
                merged_f = w0_f + scaling * delta

            merged_tensors[key] = merged_f.to(dtype=orig_dtype)

    save_file(merged_tensors, str(artifact_dir / "model.safetensors"), metadata={"format": "pt"})
    copy_model_metadata(dir_a, artifact_dir)
    merge_seconds = time.perf_counter() - t0

    summary = {
        "merge_method": method,
        "model_base_id": cfg["model_id"],
        "model_a_id": cfg["model_a_id"],
        "model_b_id": cfg["model_b_id"],
        "num_tensors_merged": len(merged_tensors),
        "total_params": total_params,
        "mean_parent_cosine": round(sum(cosine_sims) / max(1, len(cosine_sims)), 6),
        "mean_sign_conflict_rate": (
            round(sum(sign_conflict_ratios) / len(sign_conflict_ratios), 4)
            if sign_conflict_ratios
            else 0.0
        ),
        "mean_tv_a_l2": round(sum(tv_a_norms) / len(tv_a_norms), 4) if tv_a_norms else 0.0,
        "mean_tv_b_l2": round(sum(tv_b_norms) / len(tv_b_norms), 4) if tv_b_norms else 0.0,
        "merge_wall_seconds": round(merge_seconds, 3),
        "artifact_size_mb": round((artifact_dir / "model.safetensors").stat().st_size / (1024**2), 3),
    }
    (artifact_dir / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"Merged {summary['num_tensors_merged']} tensors ({total_params / 1e6:.1f}M params) "
        f"in {merge_seconds:.2f}s | parent_cos={summary['mean_parent_cosine']:.5f} | "
        f"sign_conflict={summary['mean_sign_conflict_rate']:.1%} | saved -> {artifact_dir}"
    )


if __name__ == "__main__":
    main()
