import torch

from blocksmith_lm.linear import Linear
from tests.common import assert_tensors_close, pytorch_linear


def test_linear_matches_pytorch():
    d_in, d_out = 6, 4
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, d_in, generator=generator)
    weight = torch.randn(d_out, d_in, generator=generator)
    layer = Linear(d_in, d_out)
    layer.weight.data = weight
    assert_tensors_close(layer(x), pytorch_linear(x, weight))
