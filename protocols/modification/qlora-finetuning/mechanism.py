"""Glass-box core: pure-PyTorch 4-bit NormalFloat (NF4), double quantization, and QLoRALinear."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact 16 information-theoretically optimal NF4 quantiles for N(0, 1) (Dettmers et al., 2023)
NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def quantize_nf4_double(w: torch.Tensor, block_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize weights to packed 4-bit NF4 and double-quantize block scales to uint8."""
    flat = w.reshape(-1, block_size)
    absmax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    normed = flat / absmax  # [-1, 1]

    # Nearest NF4 level index in [0..15] and nibble-pack 2 indices per uint8 byte
    idx = (normed.unsqueeze(-1) - NF4_CODEBOOK).abs().argmin(dim=-1).to(torch.uint8)
    idx_pairs = idx.reshape(-1, 2)
    packed_weights = (idx_pairs[:, 0] << 4) | idx_pairs[:, 1]

    # Double quantization: compress fp32 block absmax scales -> uint8 + 1 super-scale
    scale_vec = absmax.squeeze(-1)
    super_scale = scale_vec.amax().clamp(min=1e-8) / 255.0
    quant_scales = torch.clamp(torch.round(scale_vec / super_scale), 1, 255).to(torch.uint8)
    return packed_weights, quant_scales, super_scale


def dequantize_nf4_double(
    packed_weights: torch.Tensor, quant_scales: torch.Tensor, super_scale: torch.Tensor, shape: tuple[int, int], block_size: int = 64
) -> torch.Tensor:
    hi = ((packed_weights >> 4) & 0x0F).long()
    lo = (packed_weights & 0x0F).long()
    idx = torch.stack([hi, lo], dim=-1).reshape(-1, block_size)
    scales = (quant_scales.float() * super_scale).unsqueeze(-1)
    return (NF4_CODEBOOK[idx] * scales).reshape(shape)


class QLoRALinear(nn.Module):
    """Frozen packed NF4 base weight dequantized on-the-fly + trainable fp32 LoRA bypass."""

    def __init__(self, base_weight: torch.Tensor, rank: int = 4, alpha: float = 8.0, block_size: int = 64) -> None:
        super().__init__()
        self.out_features, self.in_features = base_weight.shape
        self.block_size = block_size
        self.scaling = alpha / rank

        packed, q_scales, s_scale = quantize_nf4_double(base_weight.detach(), block_size=block_size)
        self.register_buffer("packed_w", packed)
        self.register_buffer("q_scales", q_scales)
        self.register_buffer("super_scale", s_scale)

        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = dequantize_nf4_double(
            self.packed_w, self.q_scales, self.super_scale, (self.out_features, self.in_features), self.block_size
        )
        return F.linear(x, w_deq) + self.scaling * ((x @ self.lora_a.T) @ self.lora_b.T)


def main() -> None:
    torch.manual_seed(42)
    out_dim, in_dim, block_size = 256, 256, 64
    w = torch.randn(out_dim, in_dim) * 0.05

    # 1. Compare NF4 vs uniform INT4 reconstruction MSE on Gaussian weights
    packed, qs, ss = quantize_nf4_double(w, block_size=block_size)
    w_nf4 = dequantize_nf4_double(packed, qs, ss, (out_dim, in_dim), block_size=block_size)
    mse_nf4 = F.mse_loss(w_nf4, w).item()

    wg = w.reshape(-1, block_size)
    u_scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    w_int4 = (torch.clamp(torch.round(wg / u_scale), -7, 7) * u_scale).reshape(out_dim, in_dim)
    mse_int4 = F.mse_loss(w_int4, w).item()
    assert mse_nf4 < mse_int4 * 0.85, "NF4 should beat uniform INT4 on Gaussian weights"

    # 2. Train QLoRALinear adapter on top of frozen NF4 base weights
    qlora = QLoRALinear(w, rank=4, alpha=8.0, block_size=block_size)
    packed_before = qlora.packed_w.clone()

    x = torch.randn(256, in_dim)
    delta_true = (torch.randn(out_dim, 4) * 0.25) @ (torch.randn(4, in_dim) * 0.25)
    y_target = F.linear(x, w + delta_true)

    opt = torch.optim.AdamW(qlora.parameters(), lr=5e-2)
    init_loss = F.mse_loss(qlora(x), y_target).item()
    for _ in range(150):
        opt.zero_grad()
        F.mse_loss(qlora(x), y_target).backward()
        opt.step()
    final_loss = F.mse_loss(qlora(x), y_target).item()

    fp16_bytes = w.numel() * 2
    nf4_bytes = packed.numel() + qs.numel() + ss.element_size()
    assert torch.equal(qlora.packed_w, packed_before), "Frozen NF4 base weights were mutated!"
    assert final_loss < init_loss * 0.05, "QLoRA adapter should fit target shift cleanly"

    print(f"Gaussian weight MSE: uniform_int4={mse_int4:.2e} vs NF4={mse_nf4:.2e} ({mse_int4/mse_nf4:.2f}x lower error)")
    print(f"Base storage: fp16={fp16_bytes:,} B -> NF4+double_quant={nf4_bytes:,} B ({fp16_bytes/nf4_bytes:.2f}x smaller)")
    print(f"QLoRA training MSE: {init_loss:.6f} -> {final_loss:.6f}")
    print("Glass-box NF4 + QLoRALinear check PASSED.")


if __name__ == "__main__":
    main()
