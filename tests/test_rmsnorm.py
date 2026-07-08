import torch

from blocksmith_lm.rmsnorm import RMSNorm
from tests.common import assert_tensors_close, pytorch_rmsnorm


def test_rmsnorm_matches_pytorch():
    d_model = 16
    x = torch.randn(2, 5, d_model)
    weight = torch.randn(d_model)
    layer = RMSNorm(d_model)
    layer.weight.data = weight
    assert_tensors_close(layer(x), pytorch_rmsnorm(x, weight, eps=layer.eps), atol=1e-4)
