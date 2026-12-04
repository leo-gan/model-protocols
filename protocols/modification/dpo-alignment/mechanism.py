"""Glass-box core: Direct Preference Optimization (DPO) loss and implicit reward alignment."""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sequence_logprob(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Sum token log-probabilities over each sequence."""
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    tok_lp = log_probs.gather(dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(dim=-1)


def dpo_loss(
    pi_chosen_lp: torch.Tensor,
    pi_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen_rewards = beta * (pi_chosen_lp - ref_chosen_lp)
    rejected_rewards = beta * (pi_rejected_lp - ref_rejected_lp)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()


def main() -> None:
    torch.manual_seed(42)
    num_pairs, seq_len, hidden, vocab = 128, 6, 32, 24

    # Synthetic preference problem: chosen tokens lie in [0..11], rejected tokens lie in [12..23]
    prompts = torch.randn(num_pairs, seq_len, hidden)
    chosen_tokens = torch.randint(0, vocab // 2, (num_pairs, seq_len))
    rejected_tokens = torch.randint(vocab // 2, vocab, (num_pairs, seq_len))

    ref_policy = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, vocab))
    for p in ref_policy.parameters():
        p.requires_grad = False
    policy = copy.deepcopy(ref_policy)
    for p in policy.parameters():
        p.requires_grad = True
    ref_snapshot = [p.detach().clone() for p in ref_policy.parameters()]

    with torch.no_grad():
        ref_logits = ref_policy(prompts)
        ref_chosen_lp = sequence_logprob(ref_logits, chosen_tokens)
        ref_rejected_lp = sequence_logprob(ref_logits, rejected_tokens)
        init_logits = policy(prompts)
        init_loss, init_rc, init_rr = dpo_loss(
            sequence_logprob(init_logits, chosen_tokens),
            sequence_logprob(init_logits, rejected_tokens),
            ref_chosen_lp,
            ref_rejected_lp,
            beta=0.1,
        )

    # Invariant 1: When pi == ref, margin == 0 and DPO loss == ln(2) = 0.693147...
    assert abs(init_loss.item() - math.log(2.0)) < 1e-6, f"Expected ln(2) at init, got {init_loss.item()}"
    assert (init_rc - init_rr).abs().max().item() < 1e-6, "Expected zero reward margin at init"

    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-2)
    for _ in range(120):
        optimizer.zero_grad()
        logits = policy(prompts)
        loss, _, _ = dpo_loss(
            sequence_logprob(logits, chosen_tokens),
            sequence_logprob(logits, rejected_tokens),
            ref_chosen_lp,
            ref_rejected_lp,
            beta=0.1,
        )
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits = policy(prompts)
        final_loss, rc, rr = dpo_loss(
            sequence_logprob(final_logits, chosen_tokens),
            sequence_logprob(final_logits, rejected_tokens),
            ref_chosen_lp,
            ref_rejected_lp,
            beta=0.1,
        )
        margins = rc - rr
        pref_acc = (margins > 0).float().mean().item()

    # Invariant 2: Frozen reference stays unchanged; chosen beats rejected with positive margin
    assert all(torch.equal(p, s) for p, s in zip(ref_policy.parameters(), ref_snapshot)), "Reference mutated!"
    assert final_loss.item() < 0.05 and pref_acc > 0.98, "Expected DPO policy to align chosen > rejected"

    print(f"Init:  dpo_loss={init_loss.item():.6f} (ln2={math.log(2):.6f}) margin={(init_rc-init_rr).mean().item():+.4f}")
    print(f"Final: dpo_loss={final_loss.item():.6f} margin={margins.mean().item():+.4f} pref_acc={pref_acc:.3f}")
    print("Glass-box DPO alignment check PASSED.")


if __name__ == "__main__":
    main()
