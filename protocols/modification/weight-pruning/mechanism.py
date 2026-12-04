"""Glass-box core: Magnitude vs. Wanda activation-aware unstructured pruning and structured MLP slicing."""

import torch
import torch.nn.functional as F


def magnitude_prune(w: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Zero out the smallest |W_ij| per output row."""
    k = int(w.shape[1] * sparsity)
    thresh = torch.kthvalue(w.abs(), k, dim=1, keepdim=True).values
    return w * (w.abs() > thresh)


def wanda_prune(w: torch.Tensor, x: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Zero out the smallest |W_ij| * ||X_j||_2 per output row (Sun et al., 2023)."""
    col_norm = x.norm(p=2, dim=0, keepdim=True)  # (1, in_dim)
    importance = w.abs() * col_norm
    k = int(w.shape[1] * sparsity)
    thresh = torch.kthvalue(importance, k, dim=1, keepdim=True).values
    return w * (importance > thresh)


def structured_mlp_prune(
    w_up: torch.Tensor, w_down: torch.Tensor, x: torch.Tensor, sparsity: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Physically delete the least-important hidden neurons using Wanda column importance."""
    hidden = F.silu(F.linear(x, w_up))  # (N, hidden_dim)
    neuron_act_norm = hidden.norm(p=2, dim=0)
    neuron_w_norm = w_down.norm(p=2, dim=0)
    scores = neuron_w_norm * neuron_act_norm
    keep_k = max(1, int(round(w_up.shape[0] * (1.0 - sparsity))))
    keep_idx = torch.topk(scores, k=keep_k, largest=True).indices.sort().values
    return w_up[keep_idx, :].contiguous(), w_down[:, keep_idx].contiguous()


def main() -> None:
    torch.manual_seed(42)
    out_dim, in_dim, hidden_dim = 128, 128, 256

    # 1. Construct realistic transformer outlier activations (4 channels have 25x larger scale)
    x = torch.randn(64, in_dim)
    x[:, :4] *= 25.0
    w = torch.randn(out_dim, in_dim) * 0.05
    w[:, :4] *= 0.25  # Small weights on huge activation channels: magnitude pruning traps them!

    y_ref = F.linear(x, w)
    w_mag = magnitude_prune(w, sparsity=0.50)
    w_wanda = wanda_prune(w, x, sparsity=0.50)

    mse_mag = F.mse_loss(F.linear(x, w_mag), y_ref).item()
    mse_wanda = F.mse_loss(F.linear(x, w_wanda), y_ref).item()
    achieved_sparsity = (w_wanda == 0).float().mean().item()

    assert mse_wanda < mse_mag * 0.20, f"Wanda ({mse_wanda}) must strongly beat magnitude ({mse_mag}) under outliers"
    assert abs(achieved_sparsity - 0.50) < 0.02, f"Expected ~50% sparsity, got {achieved_sparsity}"

    # 2. Structured MLP neuron slicing physically shrinks tensor shapes
    w_up = torch.randn(hidden_dim, in_dim) * 0.05
    w_down = torch.randn(out_dim, hidden_dim) * 0.05
    # Make half the neurons low-energy so structured pruning preserves the active subspace
    w_up[hidden_dim // 2 :] *= 0.05
    y_mlp_ref = F.linear(F.silu(F.linear(x, w_up)), w_down)

    w_up_p, w_down_p = structured_mlp_prune(w_up, w_down, x, sparsity=0.50)
    y_mlp_pruned = F.linear(F.silu(F.linear(x, w_up_p)), w_down_p)
    mse_struct = F.mse_loss(y_mlp_pruned, y_mlp_ref).item()

    orig_params = w_up.numel() + w_down.numel()
    pruned_params = w_up_p.numel() + w_down_p.numel()
    rel_mse_struct = mse_struct / y_mlp_ref.pow(2).mean().item()
    assert pruned_params == orig_params // 2, "Structured pruning must physically halve parameter count"
    assert rel_mse_struct < 5e-3, f"Expected tiny relative structured pruning MSE, got {rel_mse_struct}"

    print(f"50% Unstructured MSE: magnitude={mse_mag:.4f} vs Wanda={mse_wanda:.4f} ({mse_mag/mse_wanda:.1f}x better)")
    print(f"50% Structured MLP:   params {orig_params:,} -> {pruned_params:,} (shape {tuple(w_up_p.shape)}), rel_MSE={rel_mse_struct:.2e}")
    print("Glass-box weight pruning check PASSED.")


if __name__ == "__main__":
    main()
