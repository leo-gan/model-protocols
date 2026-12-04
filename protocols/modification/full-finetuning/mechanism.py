"""Glass-box core: Full SFT optimizer-state memory (AdamW vs Adafactor) and bf16 underflow proof."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        for val in state.values():
            if isinstance(val, torch.Tensor):
                total += val.numel() * val.element_size()
    return total


def main() -> None:
    torch.manual_seed(42)
    x = torch.randn(128, 256)
    target_proj = torch.randn(256, 256) * 0.1
    y = x @ target_proj

    # 1. Compare optimizer state bytes: AdamW (2x full matrices) vs Adafactor (factored row+col vectors)
    model_adam = nn.Sequential(nn.Linear(256, 512, bias=False), nn.GELU(), nn.Linear(512, 256, bias=False))
    model_adaf = nn.Sequential(nn.Linear(256, 512, bias=False), nn.GELU(), nn.Linear(512, 256, bias=False))
    model_adaf.load_state_dict(model_adam.state_dict())

    opt_adam = torch.optim.AdamW(model_adam.parameters(), lr=1e-3)
    opt_adaf = torch.optim.Adafactor(model_adaf.parameters(), lr=2e-2)

    init_loss = F.mse_loss(model_adaf(x), y).item()
    for _ in range(40):
        opt_adam.zero_grad()
        F.mse_loss(model_adam(x), y).backward()
        opt_adam.step()

        opt_adaf.zero_grad()
        F.mse_loss(model_adaf(x), y).backward()
        opt_adaf.step()

    final_loss_adam = F.mse_loss(model_adam(x), y).item()
    final_loss_adaf = F.mse_loss(model_adaf(x), y).item()

    param_bytes = sum(p.numel() * p.element_size() for p in model_adam.parameters())
    adam_state = optimizer_state_bytes(opt_adam)
    adaf_state = optimizer_state_bytes(opt_adaf)

    assert adam_state >= 2 * param_bytes, "AdamW must allocate >= 2x param bytes (m + v)"
    assert adaf_state < 0.05 * adam_state, "Factored Adafactor state should be >95% smaller than AdamW"
    assert final_loss_adaf < init_loss * 0.2, "Adafactor full-parameter updates should reduce loss sharply"

    # 2. Demonstrate pure-bf16 weight update underflow vs fp32 master weights at small SFT learning rate
    w_bf16 = torch.ones(1024, dtype=torch.bfloat16)
    w_fp32 = torch.ones(1024, dtype=torch.float32)
    grad = torch.full((1024,), 0.1, dtype=torch.float32)
    tiny_lr = 1e-4  # Step = 1e-5 < bf16 ULP at 1.0 (~7.8e-3 / 2 = 3.9e-3) -> rounds to zero in pure bf16!
    for _ in range(100):
        w_bf16 = (w_bf16 - (tiny_lr * grad).to(torch.bfloat16)).to(torch.bfloat16)
        w_fp32 = w_fp32 - tiny_lr * grad

    bf16_moved = (w_bf16.float() - 1.0).abs().max().item()
    fp32_moved = (w_fp32 - 1.0).abs().max().item()
    assert bf16_moved == 0.0 and fp32_moved > 5e-4, "Expected bf16 underflow while fp32 master weights accumulate"

    print(f"Param bytes: {param_bytes:,} | AdamW state: {adam_state:,} ({adam_state/param_bytes:.1f}x) | "
          f"Adafactor state: {adaf_state:,} ({100.0*adaf_state/adam_state:.2f}% of AdamW)")
    print(f"Full SFT MSE loss: init={init_loss:.4f} -> AdamW={final_loss_adam:.4f}, Adafactor={final_loss_adaf:.4f}")
    print(f"100 small steps (1e-5): pure bf16 delta={bf16_moved:.6f} (stalled!) vs fp32 master delta={fp32_moved:.6f}")
    print("Glass-box full SFT check PASSED.")


if __name__ == "__main__":
    main()
