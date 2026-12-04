"""Glass-box core: token-weighted causal-LM perplexity, masking, and Wilson 95% CI."""

import math
import torch
import torch.nn.functional as F


def token_weighted_causal_nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
    """Compute exact sum of negative log-likelihoods over unmasked next-token targets."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels != -100

    log_probs = shift_logits - torch.logsumexp(shift_logits, dim=-1, keepdim=True)
    safe_labels = shift_labels.clamp(min=0)
    token_nll = -log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_nll = token_nll * valid_mask
    return masked_nll.sum().item(), int(valid_mask.sum().item())


def wilson_ci_95(correct: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binary exact-match accuracy."""
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def main() -> None:
    torch.manual_seed(42)
    vocab_size = 64

    # Batch 1: short answer (4 target tokens, high loss); Batch 2: long answer (40 target tokens, low loss)
    b1_logits = torch.randn(1, 10, vocab_size)
    b1_labels = torch.tensor([[-100, -100, -100, -100, -100, -100, 3, 7, 11, 15]])

    b2_logits = torch.randn(1, 46, vocab_size) * 0.2
    b2_targets = torch.randint(0, vocab_size, (40,))
    for idx, tok in enumerate(b2_targets):
        b2_logits[0, 5 + idx, tok] += 4.0  # Confident predictions on the longer sequence
    b2_labels = torch.cat([torch.full((6,), -100), b2_targets]).unsqueeze(0)

    # 1. Cross-check manual token-weighted NLL against PyTorch F.cross_entropy
    nll1, tok1 = token_weighted_causal_nll(b1_logits, b1_labels)
    nll2, tok2 = token_weighted_causal_nll(b2_logits, b2_labels)

    ref1 = F.cross_entropy(b1_logits[:, :-1].reshape(-1, vocab_size), b1_labels[:, 1:].reshape(-1), ignore_index=-100).item()
    ref2 = F.cross_entropy(b2_logits[:, :-1].reshape(-1, vocab_size), b2_labels[:, 1:].reshape(-1), ignore_index=-100).item()
    assert abs((nll1 / tok1) - ref1) < 1e-6, "Batch 1 NLL mismatch"
    assert abs((nll2 / tok2) - ref2) < 1e-6, "Batch 2 NLL mismatch"

    # 2. Prove why naive batch-mean perplexity biases toward short sequences
    naive_mean_loss = 0.5 * ((nll1 / tok1) + (nll2 / tok2))
    exact_token_loss = (nll1 + nll2) / (tok1 + tok2)
    assert naive_mean_loss > exact_token_loss + 1.0, "Expected large bias from unweighted batch averaging"

    # 3. Demonstrate Wilson 95% CI width shrinkage as sample size grows (n=32 vs n=256)
    lo_32, hi_32 = wilson_ci_95(9, 32)
    lo_256, hi_256 = wilson_ci_95(72, 256)
    assert (hi_256 - lo_256) < (hi_32 - lo_32) * 0.45, "CI should tighten substantially at n=256"

    print(f"Token-weighted loss={exact_token_loss:.4f} (ppl={math.exp(exact_token_loss):.2f}) vs "
          f"naive batch-avg={naive_mean_loss:.4f} (ppl={math.exp(naive_mean_loss):.2f})")
    print(f"Wilson 95% CI @ 28.1%: n=32 -> [{lo_32:.3f}, {hi_32:.3f}] (width={hi_32-lo_32:.3f}) | "
          f"n=256 -> [{lo_256:.3f}, {hi_256:.3f}] (width={hi_256-lo_256:.3f})")
    print("Glass-box evaluation harness check PASSED.")


if __name__ == "__main__":
    main()
