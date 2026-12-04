"""Glass-box core: pure-PyTorch LoRALinear module (W + (alpha / r) * B @ A) and merge proof."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear layer with a trainable low-rank bypass."""

    def __init__(self, base_layer: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_layer
        for param in self.base.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.scaling = alpha / rank

        # Standard Hu et al. init: A ~ Kaiming uniform, B = 0 => initial delta W = 0
        self.lora_a = nn.Parameter(torch.empty(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_a.T) @ self.lora_b.T
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + self.scaling * (self.lora_b @ self.lora_a)


def main() -> None:
    torch.manual_seed(42)
    in_dim, out_dim, rank, alpha = 128, 128, 4, 8.0

    base = nn.Linear(in_dim, out_dim, bias=True)
    initial_base_weight = base.weight.detach().clone()
    lora = LoRALinear(base, rank=rank, alpha=alpha)

    # Synthetic low-rank target shift: y = base(x) + x @ delta_true.T
    x = torch.randn(256, in_dim)
    u_true = torch.randn(out_dim, rank) * 0.3
    v_true = torch.randn(rank, in_dim) * 0.3
    with torch.no_grad():
        base_out_init = base(x)
        lora_out_init = lora(x)
        y_target = base_out_init + x @ (u_true @ v_true).T

    # Invariant 1: At step 0, B == 0 guarantees exact identity with the base layer
    init_diff = (lora_out_init - base_out_init).abs().max().item()
    assert init_diff < 1e-6, f"Expected exact zero delta at init, got {init_diff}"

    total_params = sum(p.numel() for p in lora.parameters())
    trainable_params = sum(p.numel() for p in lora.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW([lora.lora_a, lora.lora_b], lr=5e-2)
    init_loss = F.mse_loss(lora(x), y_target).item()

    for _ in range(150):
        optimizer.zero_grad()
        loss = F.mse_loss(lora(x), y_target)
        loss.backward()
        optimizer.step()

    final_loss = F.mse_loss(lora(x), y_target).item()

    # Invariant 2: Base weights stayed frozen bit-for-bit
    assert torch.equal(base.weight, initial_base_weight), "Base weight was mutated!"

    # Invariant 3: Merged single matmul matches unmerged LoRA forward pass
    with torch.no_grad():
        unmerged_out = lora(x)
        merged_out = F.linear(x, lora.merged_weight(), base.bias)
        merge_diff = (unmerged_out - merged_out).abs().max().item()
    assert merge_diff < 1e-5, f"Merged forward diverged: {merge_diff}"
    assert final_loss < init_loss * 0.05, "Expected LoRA adapter to fit low-rank shift"

    print(f"Trainable params: {trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)")
    print(f"Init max diff vs base: {init_diff:.2e} | Merge max diff: {merge_diff:.2e}")
    print(f"MSE loss: {init_loss:.6f} -> {final_loss:.6f}")
    print("Glass-box LoRALinear check PASSED.")


if __name__ == "__main__":
    main()
