"""Offline evaluation of the from-scratch MiniCausalLM (val loss, perplexity, bits-per-byte, sample generation)."""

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
    result_path as resolve_result_path,
)

configure_offline_hf_env()

import safetensors
import tokenizers
import torch
import yaml
from safetensors.torch import load_model
from tokenizers import Tokenizer

from run import (
    MiniCausalLM,
    encode_and_pack,
    load_orca_documents,
    resolve_device,
    seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained MiniCausalLM offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    artifact_dir = resolve_artifact_dir("causal-lm-pretraining", cfg["tier"])
    result_path = resolve_result_path("causal-lm-pretraining", cfg["tier"])
    if not (artifact_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"Pretrained checkpoint missing in {artifact_dir}. Run run.py first.")

    model_cfg = json.loads((artifact_dir / "model_config.json").read_text())
    train_summary = json.loads((artifact_dir / "train_summary.json").read_text())
    tokenizer = Tokenizer.from_file(str(artifact_dir / "tokenizer.json"))

    model = MiniCausalLM(**model_cfg)
    load_model(model, str(artifact_dir / "model.safetensors"))
    model = model.to(device)
    model.eval()

    _, val_docs = load_orca_documents(
        cfg["dataset_id"],
        cfg["dataset_revision"],
        int(cfg["max_docs"]),
        int(cfg["val_docs"]),
    )
    val_tokens = encode_and_pack(tokenizer, val_docs)

    block_size = int(model_cfg["block_size"])
    batch_size = int(cfg["batch_size"])
    max_eval_batches = int(cfg["eval_batches"])

    # Partition packed validation token stream into non-overlapping contiguous chunks
    n_chunks = (len(val_tokens) - 1) // block_size
    n_chunks = min(n_chunks, max_eval_batches * batch_size)
    if n_chunks == 0:
        raise ValueError("Validation stream too short for even one block_size chunk.")

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    total_nll_nats = 0.0
    total_tokens = 0
    total_utf8_bytes = 0

    with torch.no_grad():
        for start_chunk in range(0, n_chunks, batch_size):
            end_chunk = min(n_chunks, start_chunk + batch_size)
            xs, ys = [], []
            for c in range(start_chunk, end_chunk):
                offset = c * block_size
                xs.append(val_tokens[offset : offset + block_size])
                y_chunk = val_tokens[offset + 1 : offset + block_size + 1]
                ys.append(y_chunk)
                decoded = tokenizer.decode(y_chunk.tolist(), skip_special_tokens=False)
                total_utf8_bytes += len(decoded.encode("utf-8"))

            xb = torch.stack(xs).to(device)
            yb = torch.stack(ys).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(xb, yb)
            assert loss is not None
            n_tok = yb.numel()
            total_nll_nats += loss.item() * n_tok
            total_tokens += n_tok

        # Deterministic greedy continuation from sample_prompt
        prompt_text = str(cfg["sample_prompt"])
        prompt_ids = torch.tensor([tokenizer.encode(prompt_text).ids], dtype=torch.long, device=device)
        eos_id = tokenizer.token_to_id("<|eos|>")
        gen_ids = model.generate_greedy(prompt_ids, int(cfg["sample_max_new_tokens"]), eos_id)
        completion = tokenizer.decode(gen_ids[0, prompt_ids.shape[1] :].tolist(), skip_special_tokens=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_seconds = time.perf_counter() - t0
    eval_peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    val_loss = total_nll_nats / max(1, total_tokens)
    val_ppl = math.exp(min(val_loss, 20.0))
    bits_per_byte = total_nll_nats / (max(1, total_utf8_bytes) * math.log(2.0))
    random_bpb = math.log2(model_cfg["vocab_size"]) * (total_tokens / max(1, total_utf8_bytes))

    metrics = {
        "total_params": train_summary["total_params"],
        "vocab_size": model_cfg["vocab_size"],
        "tokens_seen": train_summary["tokens_seen"],
        "init_train_loss": train_summary["init_train_loss"],
        "final_train_loss": train_summary["final_train_loss"],
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(val_ppl, 4),
        "val_bits_per_byte": round(bits_per_byte, 4),
        "random_baseline_bpb": round(random_bpb, 4),
        "train_tokens_per_sec": train_summary["train_tokens_per_sec"],
        "train_peak_vram_mb": train_summary["train_peak_vram_mb"],
        "eval_peak_vram_mb": round(eval_peak_vram_mb, 1),
    }

    write_manifest(
        result_path,
        {
            "protocol": "causal-lm-pretraining",
            "category": "creation",
            "tier": cfg["tier"],
            "seed": int(cfg["seed"]),
            "device": str(device),
            "model_id": f"mini-causal-lm-{train_summary['total_params'] / 1e6:.1f}M",
            "model_revision": "from-scratch",
            "model_license": "Apache-2.0",
            "dataset_id": cfg["dataset_id"],
            "dataset_revision": cfg["dataset_revision"],
            "dataset_license": cfg["dataset_license"],
            "library_versions": {
                "torch": torch.__version__,
                "tokenizers": tokenizers.__version__,
                "safetensors": safetensors.__version__,
            },
            "artifact_size_mb": train_summary["artifact_size_mb"],
            "train_wall_seconds": train_summary["train_wall_seconds"],
            "eval_wall_seconds": round(eval_seconds, 3),
            "metrics": metrics,
        },
        repo_root=REPO_ROOT,
    )

    print(
        f"[causal-lm-pretraining:{cfg['tier']}] "
        f"val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | "
        f"val_bpb={bits_per_byte:.3f} (random={random_bpb:.3f}) | "
        f"train={train_summary['train_tokens_per_sec']:,.0f} tok/s"
    )
    print(f"Sample completion: {completion[:160]!r}")
    print(f"Manifest written -> {result_path}")


if __name__ == "__main__":
    main()
