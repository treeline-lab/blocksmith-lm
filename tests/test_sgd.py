import torch
from blocksmith_lm.sgd import SGD


def _run_steps(opt_cls, initial, grads, **kwargs):
    param = torch.nn.Parameter(initial.clone())
    opt = opt_cls([param], **kwargs)
    for g in grads:
        param.grad = g.clone()
        opt.step()
    return param.detach()


def test_sgd_matches_pytorch():
    initial = torch.tensor([1.0, 2.0, 3.0])
    grads = [torch.tensor([0.1, 0.2, 0.3])]
    kwargs = dict(lr=0.1, weight_decay=0.5)
    torch.testing.assert_close(
        _run_steps(SGD, initial, grads, **kwargs),
        _run_steps(torch.optim.SGD, initial, grads, **kwargs),
    )


def test_sgd_momentum_matches_pytorch():
    initial = torch.tensor([1.0, -0.5, 2.0])
    grads = [
        torch.tensor([0.2, -0.1, 0.3]),
        torch.tensor([0.1, 0.4, -0.2]),
        torch.tensor([-0.3, 0.05, 0.1]),
    ]
    kwargs = dict(lr=0.05, momentum=0.9, weight_decay=0.01)
    torch.testing.assert_close(
        _run_steps(SGD, initial, grads, **kwargs),
        _run_steps(torch.optim.SGD, initial, grads, **kwargs),
    )
