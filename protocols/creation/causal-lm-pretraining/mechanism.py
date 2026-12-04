"""Glass-box core: pure-PyTorch RoPE + causal self-attention verifying strict causality and next-token learning."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, T, D) where D is even."""
    _, _, seq_len, dim = x.shape
    half = dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (T, D/2)
    cos, sin = angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class TinyCausalLM(nn.Module):
    """Single-block RMSNorm + RoPE + causal self-attention LM for glass-box verification."""

    def __init__(self, vocab_size: int = 32, d_model: int = 32, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.embed = nn.Embedding(vocab_size, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.SiLU(), nn.Linear(2 * d_model, d_model))
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.embed(input_ids)
        h = self._rmsnorm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = apply_rope(k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn_out = (scores.softmax(dim=-1) @ v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        x = x + self.proj(attn_out)
        x = x + self.ffn(self._rmsnorm(x))
        return self.head(self._rmsnorm(x))


def main() -> None:
    torch.manual_seed(42)
    vocab_size = 32
    model = TinyCausalLM(vocab_size=vocab_size, d_model=32, n_heads=4)

    # 1. Strict causality invariant: mutating token t+1 MUST NOT change any logit at positions <= t
    seq_a = torch.randint(0, vocab_size, (1, 16))
    seq_b = seq_a.clone()
    seq_b[0, 9] = (seq_b[0, 9] + 7) % vocab_size  # perturb future token at index 9
    with torch.no_grad():
        logits_a = model(seq_a)
        logits_b = model(seq_b)
    past_diff = (logits_a[:, :9, :] - logits_b[:, :9, :]).abs().max().item()
    future_diff = (logits_a[:, 9:, :] - logits_b[:, 9:, :]).abs().max().item()
    assert past_diff == 0.0, f"Causality leak detected! past_diff={past_diff}"
    assert future_diff > 1e-4, "Expected future positions to respond to token perturbation"

    # 2. Next-token prediction training check on deterministic pattern
    pattern = torch.arange(vocab_size).repeat(2)[:24].unsqueeze(0)  # (1, 24)
    x_in, y_tgt = pattern[:, :-1], pattern[:, 1:]
    init_loss = F.cross_entropy(model(x_in).reshape(-1, vocab_size), y_tgt.reshape(-1)).item()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-2)
    for _ in range(80):
        opt.zero_grad()
        loss = F.cross_entropy(model(x_in).reshape(-1, vocab_size), y_tgt.reshape(-1))
        loss.backward()
        opt.step()
    final_loss = loss.item()
    assert final_loss < 0.05, f"Expected causal LM to memorize pattern (<0.05), got {final_loss:.4f}"

    print(f"Causality check: max past diff = {past_diff:.1e} (exact 0), future diff = {future_diff:.4f}")
    print(f"Next-token CE loss: {init_loss:.4f} -> {final_loss:.4f} (random baseline ln({vocab_size})={math.log(vocab_size):.3f})")
    print("Glass-box causal LM (RoPE + causal mask + shifted CE) check PASSED.")


if __name__ == "__main__":
    main()
