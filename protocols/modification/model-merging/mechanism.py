"""Glass-box core: pure-PyTorch SLERP, TIES-Merging, and DARE task-vector operators."""

import torch


def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float = 0.5, eps: float = 1e-7) -> torch.Tensor:
    """Spherical linear interpolation preserving vector norm along the geodesic."""
    v0_f, v1_f = v0.float(), v1.float()
    n0, n1 = v0_f.norm(), v1_f.norm()
    if n0 < eps or n1 < eps:
        return (1.0 - t) * v0_f + t * v1_f
    dot = torch.clamp((v0_f * v1_f).sum() / (n0 * n1), -1.0, 1.0)
    if dot.abs() > 0.9995:
        return (1.0 - t) * v0_f + t * v1_f
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    s0 = torch.sin((1.0 - t) * theta) / sin_theta
    s1 = torch.sin(t * theta) / sin_theta
    # Interpolate unit directions spherically and blend norms linearly
    unit_blend = s0 * (v0_f / n0) + s1 * (v1_f / n1)
    return unit_blend * ((1.0 - t) * n0 + t * n1)


def ties_merge(task_vectors: list[torch.Tensor], density: float = 0.5) -> torch.Tensor:
    """Trim low-magnitude deltas, elect majority-magnitude sign, and average aligned entries."""
    trimmed = []
    for tv in task_vectors:
        flat = tv.float().reshape(-1)
        k = max(1, int(round(flat.numel() * density)))
        thresh = torch.topk(flat.abs(), k=k, largest=True).values[-1]
        trimmed.append(torch.where(tv.abs() >= thresh, tv.float(), torch.zeros_like(tv, dtype=torch.float32)))

    stacked = torch.stack(trimmed, dim=0)  # (M, ...)
    elected_sign = torch.sign(stacked.sum(dim=0))
    aligned = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned).sum(dim=0)
    aligned_cnt = aligned.sum(dim=0).clamp(min=1)
    return aligned_sum / aligned_cnt


def dare_drop_rescale(task_vector: torch.Tensor, drop_rate: float, generator: torch.Generator) -> torch.Tensor:
    """Drop fraction p of task-vector deltas at random and rescale survivors by 1 / (1 - p)."""
    keep_prob = 1.0 - drop_rate
    mask = (torch.rand(task_vector.shape, generator=generator) < keep_prob).float()
    return (task_vector.float() * mask) / keep_prob


def main() -> None:
    torch.manual_seed(42)

    # 1. SLERP preserves norm while naive LERP shrinks norm by cos(theta/2) = 0.707 on orthogonal vectors
    v0 = torch.zeros(256)
    v1 = torch.zeros(256)
    v0[:128] = 1.0
    v1[128:] = 1.0
    v0 = v0 / v0.norm() * 10.0
    v1 = v1 / v1.norm() * 10.0
    v_lerp = 0.5 * v0 + 0.5 * v1
    v_slerp = slerp(v0, v1, t=0.5)
    assert abs(v_slerp.norm().item() - 10.0) < 1e-5, "SLERP must preserve equal parent norms exactly"
    assert v_lerp.norm().item() < 7.2, "LERP should suffer norm shrinkage on orthogonal weights"

    # 2. TIES trims small noise and resolves opposite-sign interference instead of cancelling out
    tv_a = torch.tensor([1.0, 0.05, -0.9, 0.7, 0.01])
    tv_b = torch.tensor([0.8, -0.02, 0.2, -0.4, 0.03])
    merged_ties = ties_merge([tv_a, tv_b], density=0.6)
    # idx 0: (1.0 + 0.8)/2 = 0.9; idx 1 & 4: trimmed to 0.0;
    # idx 2: -0.9 vs +0.2 -> elected '-' -> -0.9 (not -0.35); idx 3: +0.7 vs -0.4 -> elected '+' -> +0.7
    assert abs(merged_ties[0].item() - 0.9) < 1e-5, "Expected TIES to average aligned positive entries (1.0, 0.8)"
    assert abs(merged_ties[1].item()) < 1e-6 and abs(merged_ties[4].item()) < 1e-6, "Expected low-magnitude noise trimmed"
    assert abs(merged_ties[2].item() - (-0.9)) < 1e-5, f"Expected TIES to preserve -0.9, got {merged_ties[2]}"
    assert abs(merged_ties[3].item() - 0.7) < 1e-5, f"Expected TIES to preserve +0.7, got {merged_ties[3]}"

    # 3. DARE is an unbiased estimator of the original task vector: E[DARE(tv)] == tv
    tv = torch.randn(4096)
    g = torch.Generator().manual_seed(42)
    samples = torch.stack([dare_drop_rescale(tv, drop_rate=0.7, generator=g) for _ in range(400)], dim=0)
    mean_err = (samples.mean(dim=0) - tv).abs().mean().item()
    assert mean_err < 0.08, f"Expected unbiased DARE expectation, got mean err {mean_err}"

    print(f"SLERP norm={v_slerp.norm().item():.3f} (exact 10.0) vs LERP norm={v_lerp.norm().item():.3f}")
    print(f"TIES merge: {merged_ties.tolist()} (resolved interference on idx 2 & 3)")
    print(f"DARE(p=0.7) unbiased check over 400 draws: mean abs error={mean_err:.4f}")
    print("Glass-box model merging (SLERP / TIES / DARE) check PASSED.")


if __name__ == "__main__":
    main()
