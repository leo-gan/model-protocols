"""Offline from-scratch Causal LM pretraining (Byte-Level BPE + RMSNorm + RoPE + SwiGLU)."""

from __future__ import annotations

import argparse
import json
import math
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
import torch.nn as nn
import torch.nn.functional as F
import yaml
from huggingface_hub import snapshot_download
from safetensors.torch import save_model
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_orca_documents(
    dataset_id: str,
    dataset_revision: str,
    max_train_docs: int,
    max_val_docs: int,
) -> tuple[list[str], list[str]]:
    """Load disjoint train and tail validation documents from pinned Intel/orca_dpo_pairs."""
    dataset_dir = Path(
        snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            revision=dataset_revision,
            cache_dir=str(hf_cache_dir()),
            allow_patterns=["orca_rlhf.jsonl", "README.md"],
            local_files_only=True,
        )
    )
    jsonl_path = dataset_dir / "orca_rlhf.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Expected cached corpus missing: {jsonl_path}")

    docs: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            q = str(row.get("question", "")).strip()
            a = str(row.get("chosen", "")).strip()
            if q and a:
                docs.append(f"Question: {q}\nAnswer: {a}")

    if len(docs) < max_train_docs + max_val_docs:
        raise ValueError(
            f"Corpus has {len(docs)} docs, fewer than requested train({max_train_docs}) + val({max_val_docs})"
        )
    train_docs = docs[:max_train_docs]
    val_docs = docs[-max_val_docs:]
    return train_docs, val_docs


def train_bpe_tokenizer(docs: list[str], vocab_size: int) -> Tokenizer:
    """Train a lossless Byte-Level BPE tokenizer strictly on the training split."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|eos|>"],
    )
    tokenizer.train_from_iterator(docs, trainer=trainer)
    return tokenizer


def encode_and_pack(tokenizer: Tokenizer, docs: list[str]) -> torch.Tensor:
    """Encode documents and pack into one contiguous token stream separated by <|eos|>."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    token_ids: list[int] = []
    for enc in tokenizer.encode_batch(docs):
        token_ids.extend(enc.ids)
        token_ids.append(eos_id)
    return torch.tensor(token_ids, dtype=torch.long)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (T, D/2)
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[:, :, : x.shape[2], :].to(dtype=x.dtype)
    s = sin[:, :, : x.shape[2], :].to(dtype=x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = apply_rotary(q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rotary(k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, dim))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MiniCausalLM(nn.Module):
    """Modern decoder-only causal LM: RMSNorm + RoPE + SwiGLU + tied embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        block_size: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope(block_size, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*n_layers) for stable pretraining variance
        resid_std = 0.02 / math.sqrt(2 * n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.mlp.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate_greedy(self, input_ids: torch.Tensor, max_new_tokens: int, eos_id: int) -> torch.Tensor:
        out = input_ids
        for _ in range(max_new_tokens):
            ctx = out[:, -self.block_size :]
            logits, _ = self(ctx)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out = torch.cat([out, next_tok], dim=1)
            if int(next_tok.item()) == eos_id:
                break
        return out


def sample_batch(tokens: torch.Tensor, batch_size: int, block_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - block_size - 1
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([tokens[s : s + block_size] for s in starts]).to(device, non_blocking=True)
    y = torch.stack([tokens[s + 1 : s + block_size + 1] for s in starts]).to(device, non_blocking=True)
    return x, y


def cosine_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain a MiniCausalLM from scratch offline.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    artifact_dir = resolve_artifact_dir("causal-lm-pretraining", cfg["tier"])
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    train_docs, val_docs = load_orca_documents(
        cfg["dataset_id"],
        cfg["dataset_revision"],
        int(cfg["max_docs"]),
        int(cfg["val_docs"]),
    )

    t_tok = time.perf_counter()
    tokenizer = train_bpe_tokenizer(train_docs, vocab_size=int(cfg["vocab_size"]))
    vocab_actual = tokenizer.get_vocab_size()
    train_tokens = encode_and_pack(tokenizer, train_docs)
    tok_seconds = time.perf_counter() - t_tok

    model_cfg = {
        "vocab_size": vocab_actual,
        "d_model": int(cfg["d_model"]),
        "n_layers": int(cfg["n_layers"]),
        "n_heads": int(cfg["n_heads"]),
        "d_ff": int(cfg["d_ff"]),
        "block_size": int(cfg["block_size"]),
    }
    model = MiniCausalLM(**model_cfg).to(device)
    # Count unique parameters (excluding tied lm_head alias)
    total_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(cfg["weight_decay"])},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=float(cfg["lr"]),
        betas=(0.9, 0.95),
    )

    batch_size = int(cfg["batch_size"])
    grad_accum = int(cfg["grad_accum_steps"])
    block_size = int(cfg["block_size"])
    max_steps = int(cfg["max_steps"])
    warmup_steps = int(cfg["warmup_steps"])
    base_lr = float(cfg["lr"])
    grad_clip = float(cfg["grad_clip"])

    print(
        f"[causal-lm-pretraining:{cfg['tier']}] device={device} | bf16={use_bf16} | "
        f"params={total_params / 1e6:.2f}M | vocab={vocab_actual} | train_tokens={len(train_tokens):,} "
        f"(BPE trained in {tok_seconds:.2f}s)"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model.train()
    t0 = time.perf_counter()
    init_loss: float | None = None
    last_loss = 0.0
    tokens_seen = 0
    log_every = max(1, max_steps // 5)

    for step in range(max_steps):
        lr = cosine_lr(step, max_steps, warmup_steps, base_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = sample_batch(train_tokens, batch_size, block_size, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(xb, yb)
            assert loss is not None
            (loss / grad_accum).backward()
            step_loss += loss.item() / grad_accum
            tokens_seen += batch_size * block_size

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if init_loss is None:
            init_loss = step_loss
        last_loss = step_loss
        if (step + 1) % log_every == 0 or step == 0 or step + 1 == max_steps:
            print(f"  step {step + 1:4d}/{max_steps} | loss={step_loss:.4f} | lr={lr:.2e}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - t0
    train_tok_per_sec = tokens_seen / max(train_seconds, 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    # Save weights (safetensors handles tied embed_tokens/lm_head automatically), model config, and BPE tokenizer
    model = model.to("cpu")
    save_model(model, str(artifact_dir / "model.safetensors"))
    tokenizer.save(str(artifact_dir / "tokenizer.json"))
    (artifact_dir / "model_config.json").write_text(json.dumps(model_cfg, indent=2) + "\n")

    summary = {
        "total_params": total_params,
        "vocab_size": vocab_actual,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_corpus_tokens": len(train_tokens),
        "tokens_seen": tokens_seen,
        "init_train_loss": round(float(init_loss or 0.0), 4),
        "final_train_loss": round(last_loss, 4),
        "train_tokens_per_sec": round(train_tok_per_sec, 1),
        "tokenizer_seconds": round(tok_seconds, 3),
        "train_wall_seconds": round(train_seconds, 3),
        "train_peak_vram_mb": round(peak_vram_mb, 1),
        "artifact_size_mb": round((artifact_dir / "model.safetensors").stat().st_size / (1024**2), 3),
    }
    (artifact_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"Done in {train_seconds:.2f}s ({train_tok_per_sec:,.0f} tok/s) | "
        f"loss {summary['init_train_loss']:.4f} -> {summary['final_train_loss']:.4f} | "
        f"peak_vram={peak_vram_mb:.0f} MB | saved -> {artifact_dir}"
    )


if __name__ == "__main__":
    main()
