"""Glass-box core: raw PyTorch supervised classification loop with manual cross-entropy."""

import math
import torch


def make_synthetic_classification(
    num_samples: int = 512, in_features: int = 64, num_classes: int = 10, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(num_classes, in_features, generator=g) * 1.5
    labels = torch.randint(0, num_classes, (num_samples,), generator=g)
    inputs = centers[labels] + torch.randn(num_samples, in_features, generator=g) * 0.9
    return inputs, labels


def manual_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Numerically stable log-softmax: log p(y|x) = z_y - log sum_k exp(z_k)
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    nll = -log_probs[torch.arange(targets.size(0)), targets]
    return nll.mean()


def main() -> None:
    torch.manual_seed(42)
    x, y = make_synthetic_classification(num_samples=640, in_features=64, num_classes=10)
    x_train, y_train = x[:512], y[:512]
    x_val, y_val = x[512:], y[512:]

    in_dim, hidden_dim, num_classes = 64, 128, 10
    # Explicit parameters (Kaiming-style scaling) instead of nn.Linear wrappers
    w1 = torch.nn.Parameter(torch.randn(in_dim, hidden_dim) * math.sqrt(2.0 / in_dim))
    b1 = torch.nn.Parameter(torch.zeros(hidden_dim))
    w2 = torch.nn.Parameter(torch.randn(hidden_dim, num_classes) * math.sqrt(2.0 / hidden_dim))
    b2 = torch.nn.Parameter(torch.zeros(num_classes))
    params = [w1, b1, w2, b2]

    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=1e-2)

    def forward(batch_x: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(batch_x @ w1 + b1)
        return hidden @ w2 + b2

    with torch.no_grad():
        init_logits = forward(x_val)
        init_loss = manual_cross_entropy(init_logits, y_val).item()
        init_acc = (init_logits.argmax(dim=-1) == y_val).float().mean().item()

    batch_size = 64
    for epoch in range(1, 21):
        perm = torch.randperm(x_train.size(0))
        for start in range(0, x_train.size(0), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = manual_cross_entropy(forward(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        final_logits = forward(x_val)
        final_loss = manual_cross_entropy(final_logits, y_val).item()
        final_acc = (final_logits.argmax(dim=-1) == y_val).float().mean().item()

    # Cross-check manual cross-entropy against PyTorch's built-in implementation
    builtin_loss = torch.nn.functional.cross_entropy(final_logits, y_val).item()
    assert abs(final_loss - builtin_loss) < 1e-6, "Manual CE diverged from F.cross_entropy"
    assert final_loss < init_loss * 0.25, "Expected substantial validation loss drop"
    assert final_acc > init_acc + 0.5, "Expected substantial validation accuracy gain"

    print(f"Initial val_loss={init_loss:.4f} val_acc={init_acc:.3f}")
    print(f"Final   val_loss={final_loss:.4f} val_acc={final_acc:.3f} (F.cross_entropy={builtin_loss:.4f})")
    print("Glass-box supervised training check PASSED.")


if __name__ == "__main__":
    main()
