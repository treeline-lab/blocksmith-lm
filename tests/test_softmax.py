import numpy
import torch
import torch.nn.functional as F

from blocksmith_lm.softmax import softmax


def test_softmax_matches_pytorch():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 5, generator=generator)
    expected = F.softmax(x, dim=-1)
    numpy.testing.assert_allclose(softmax(x, dim=-1).detach().numpy(), expected.detach().numpy(), atol=1e-5)
    numpy.testing.assert_allclose(
        softmax(x + 100, dim=-1).detach().numpy(),
        expected.detach().numpy(),
        atol=1e-5,
    )


def test_softmax_rows_sum_to_one():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4, 7, generator=generator)
    sums = softmax(x, dim=-1).sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums))


def test_softmax_non_default_dim_sums_to_one():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(3, 5, generator=generator)
    sums = softmax(x, dim=0).sum(dim=0)
    torch.testing.assert_close(sums, torch.ones_like(sums))
