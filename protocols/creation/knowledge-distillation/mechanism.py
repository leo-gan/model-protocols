"""Glass-box core: Hinton temperature-scaled KL distillation (teacher -> compact student)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 3.0,
    alpha: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hard_ce = F.cross_entropy(student_logits, targets)
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    # T^2 factor keeps soft-target gradient magnitudes invariant to temperature scaling
    soft_kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temperature ** 2)
    total = (1.0 - alpha) * hard_ce + alpha * soft_kl
    return total, hard_ce.detach(), soft_kl.detach()


def main() -> None:
    torch.manual_seed(42)
    in_dim, num_classes = 24, 8
    centers = torch.randn(num_classes, in_dim) * 1.1

    def sample_batch(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.randint(0, num_classes, (n,))
        x = centers[y] + torch.randn(n, in_dim) * 1.65
        return x, y

    # Teacher trains on abundant data (2,048 samples); students see a scarce slice (80 samples)
    x_t, y_t = sample_batch(2048)
    x_s, y_s = sample_batch(80)
    x_va, y_va = sample_batch(512)

    teacher = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, num_classes))
    t_opt = torch.optim.AdamW(teacher.parameters(), lr=1e-2, weight_decay=0.05)
    for _ in range(120):
        t_opt.zero_grad()
        F.cross_entropy(teacher(x_t), y_t, label_smoothing=0.05).backward()
        t_opt.step()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Two identical compact students from the same initialization: CE-only vs. Hinton KD
    student_ce = nn.Sequential(nn.Linear(in_dim, 24), nn.GELU(), nn.Linear(24, num_classes))
    student_kd = nn.Sequential(nn.Linear(in_dim, 24), nn.GELU(), nn.Linear(24, num_classes))
    student_kd.load_state_dict(student_ce.state_dict())

    opt_ce = torch.optim.AdamW(student_ce.parameters(), lr=1e-2)
    opt_kd = torch.optim.AdamW(student_kd.parameters(), lr=1e-2)

    with torch.no_grad():
        teacher_s_logits = teacher(x_s)
        teacher_va_logits = teacher(x_va)
        teacher_va_acc = (teacher_va_logits.argmax(dim=-1) == y_va).float().mean().item()

    for _ in range(160):
        opt_ce.zero_grad()
        F.cross_entropy(student_ce(x_s), y_s).backward()
        opt_ce.step()

        opt_kd.zero_grad()
        loss_kd, _, _ = distillation_loss(student_kd(x_s), teacher_s_logits, y_s, temperature=3.0, alpha=0.8)
        loss_kd.backward()
        opt_kd.step()

    with torch.no_grad():
        ce_logits = student_ce(x_va)
        kd_logits = student_kd(x_va)
        ce_acc = (ce_logits.argmax(dim=-1) == y_va).float().mean().item()
        kd_acc = (kd_logits.argmax(dim=-1) == y_va).float().mean().item()
        kl_ce = F.kl_div(F.log_softmax(ce_logits, dim=-1), F.softmax(teacher_va_logits, dim=-1), reduction="batchmean").item()
        kl_kd = F.kl_div(F.log_softmax(kd_logits, dim=-1), F.softmax(teacher_va_logits, dim=-1), reduction="batchmean").item()

    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student_kd.parameters())
    assert teacher_va_acc > 0.85, f"Expected strong teacher, got {teacher_va_acc}"
    assert kl_kd < kl_ce * 0.5, "Distilled student must match teacher distribution much closer than CE-only"
    assert kd_acc > ce_acc, f"Distilled student ({kd_acc:.3f}) should beat CE-only ({ce_acc:.3f}) under scarce labels"

    print(f"Teacher ({teacher_params:,} params): val_acc={teacher_va_acc:.3f}")
    print(f"Student CE-only ({student_params:,} params): val_acc={ce_acc:.3f} | KL(teacher||student)={kl_ce:.4f}")
    print(f"Student KD      ({student_params:,} params): val_acc={kd_acc:.3f} | KL(teacher||student)={kl_kd:.4f}")
    print("Glass-box knowledge distillation check PASSED.")


if __name__ == "__main__":
    main()
