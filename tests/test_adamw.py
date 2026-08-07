import math
import pytest
import torch
from blocksmith_lm.adamw import AdamW


def test_adamw_decoupled_decay_closed_form():
    # With zero grads the Adam update is a no-op (m and v stay 0), so only
    # decoupled decay remains: each step multiplies by (1 - lr * weight_decay).
    lr, wd, steps = 0.1, 0.05, 25
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    opt = AdamW([p], lr=lr, weight_decay=wd)
    for _ in range(steps):
        p.grad = torch.zeros_like(p)
        opt.step()
    expected = 2.0 * (1.0 - lr * wd) ** steps
    assert math.isclose(p.item(), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(lr=3e-3, betas=(0.8, 0.95), eps=1e-7, weight_decay=0.04),
        dict(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01),
        dict(lr=5e-4, betas=(0.95, 0.99), eps=1e-6, weight_decay=0.1),
    ],
)
def test_adamw_matches_pytorch(kwargs):
    torch.manual_seed(17)
    init = torch.randn(3, 5)
    grads = [torch.randn_like(init) for _ in range(40)]

    ours = torch.nn.Parameter(init.clone())
    ref = torch.nn.Parameter(init.clone())
    ours_opt = AdamW([ours], **kwargs)
    ref_opt = torch.optim.AdamW([ref], **kwargs)

    for g in grads:
        ours.grad = g.clone()
        ref.grad = g.clone()
        ours_opt.step()
        ref_opt.step()

    torch.testing.assert_close(ours.detach(), ref.detach(), atol=1e-6, rtol=1e-5)


def test_adamw_skips_params_without_grad():
    active = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    frozen = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    frozen_before = frozen.detach().clone()
    opt = AdamW([active, frozen], lr=0.1, weight_decay=0.05)
    active.grad = torch.tensor([0.5, -0.25])
    opt.step()
    assert frozen.grad is None
    torch.testing.assert_close(frozen.detach(), frozen_before)


def test_adamw_per_group_lr():
    init = torch.tensor([1.0, -1.0])
    g = torch.tensor([0.2, 0.2])
    slow = torch.nn.Parameter(init.clone())
    fast = torch.nn.Parameter(init.clone())
    opt = AdamW(
        [
            {"params": [slow], "lr": 0.1},
            {"params": [fast], "lr": 0.9},
        ],
        weight_decay=0.0,
    )
    slow.grad = g.clone()
    fast.grad = g.clone()
    opt.step()
    assert (fast.detach() - init).abs().sum() > (slow.detach() - init).abs().sum()

    # Mutating group["lr"] between construction and step must take effect.
    p = torch.nn.Parameter(init.clone())
    scheduled = AdamW([p], lr=0.1, weight_decay=0.0)
    scheduled.param_groups[0]["lr"] = 0.9
    p.grad = g.clone()
    scheduled.step()

    q = torch.nn.Parameter(init.clone())
    fixed = AdamW([q], lr=0.9, weight_decay=0.0)
    q.grad = g.clone()
    fixed.step()
    torch.testing.assert_close(p.detach(), q.detach())
