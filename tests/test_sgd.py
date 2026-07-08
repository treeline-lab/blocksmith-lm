import torch

from blocksmith_lm.sgd import SGD


def test_sgd_matches_pytorch():
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    param.grad = torch.tensor([0.1, 0.2, 0.3])
    initial = param.data.clone()
    grad = param.grad.clone()

    ours = torch.nn.Parameter(initial.clone())
    ours.grad = grad.clone()
    ours_opt = SGD([ours], lr=0.1, weight_decay=0.5)
    ours_opt.step()

    ref = torch.nn.Parameter(initial.clone())
    ref.grad = grad.clone()
    ref_opt = torch.optim.SGD([ref], lr=0.1, weight_decay=0.5)
    ref_opt.step()

    torch.testing.assert_close(ours.data, ref.data)
