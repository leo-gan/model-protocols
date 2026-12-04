"""Glass-box core: pure-PyTorch symmetric absmax INT8 and grouped INT4 weight quantization."""

import torch
import torch.nn.functional as F


def quantize_per_channel_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Per-output-channel symmetric absmax: q = round(w / s), s = max(|w|) / 127
    qmax = 127
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_per_channel_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(torch.float32) * scale.to(torch.float32)


def quantize_grouped_int4(w: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    # Reshape (out, in) -> (out, num_groups, group_size), quantize symmetrically to [-7, 7], pack 2 per byte
    out_dim, in_dim = w.shape
    assert in_dim % group_size == 0 and group_size % 2 == 0
    qmax = 7
    wg = w.view(out_dim, -1, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(wg / scale), -qmax, qmax).to(torch.int8)

    # Shift signed [-7, 7] -> unsigned [0, 14] and pack pairs into uint8 (high nibble | low nibble)
    u = (q + 8).to(torch.uint8).view(out_dim, -1, 2)
    packed = (u[:, :, 0] << 4) | u[:, :, 1]
    return packed, scale.squeeze(-1).to(torch.float16)


def dequantize_grouped_int4(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    out_dim = packed.shape[0]
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    lo = (packed & 0x0F).to(torch.int8) - 8
    q = torch.stack([hi, lo], dim=-1).view(out_dim, -1, group_size)
    return (q.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)).view(out_dim, -1)


def main() -> None:
    torch.manual_seed(42)
    out_dim, in_dim, group_size = 256, 256, 32
    w = torch.randn(out_dim, in_dim) * 0.05
    # Inject a realistic transformer weight outlier to highlight per-tensor vs per-group resilience
    w[0, 0] = 2.0
    x = torch.randn(16, in_dim)
    y_ref = F.linear(x, w)

    # 1. Per-channel INT8
    q8, s8 = quantize_per_channel_int8(w)
    w_int8 = dequantize_per_channel_int8(q8, s8)
    y_int8 = F.linear(x, w_int8)
    mse_int8 = F.mse_loss(y_int8, y_ref).item()

    # 2. Naive per-tensor INT4 vs grouped INT4
    q4_tensor_scale = w.abs().amax().clamp(min=1e-8) / 7
    w_int4_tensor = torch.clamp(torch.round(w / q4_tensor_scale), -7, 7) * q4_tensor_scale
    mse_int4_tensor = F.mse_loss(F.linear(x, w_int4_tensor), y_ref).item()

    packed4, s4 = quantize_grouped_int4(w, group_size=group_size)
    w_int4_grouped = dequantize_grouped_int4(packed4, s4, group_size=group_size)
    mse_int4_grouped = F.mse_loss(F.linear(x, w_int4_grouped), y_ref).item()

    fp16_bytes = w.numel() * 2
    int8_bytes = q8.numel() * q8.element_size() + s8.numel() * s8.element_size()
    int4_bytes = packed4.numel() * packed4.element_size() + s4.numel() * s4.element_size()

    assert mse_int8 < 1e-4, f"Expected tiny INT8 output error, got {mse_int8}"
    assert mse_int4_grouped < mse_int4_tensor * 0.1, "Grouped INT4 should strongly beat per-tensor INT4 under outliers"
    assert fp16_bytes / int4_bytes > 3.4, "Packed INT4 should achieve >3.4x compression vs fp16"

    print(f"Storage (bytes): fp16={fp16_bytes:,} | int8={int8_bytes:,} ({fp16_bytes/int8_bytes:.2f}x) | "
          f"int4_g{group_size}={int4_bytes:,} ({fp16_bytes/int4_bytes:.2f}x)")
    print(f"Output MSE:      int8={mse_int8:.2e} | int4_per_tensor={mse_int4_tensor:.2e} | "
          f"int4_grouped={mse_int4_grouped:.2e}")
    print("Glass-box INT8/INT4 absmax PTQ check PASSED.")


if __name__ == "__main__":
    main()
