import torch
import torch.nn.functional as F
from einops import rearrange

from blocksmith_lm.swiglu import SwiGLU
from tests.common import assert_tensors_close, pytorch_linear


def test_silu_matches_pytorch():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 5, generator=generator)
    assert_tensors_close(SwiGLU.silu(x), F.silu(x), atol=1e-6)


def test_swiglu_matches_pytorch_ops():
    d_model, d_ff = 8, 16
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 4, d_model, generator=generator)
    w1 = torch.randn(d_ff, d_model, generator=generator)
    w2 = torch.randn(d_model, d_ff, generator=generator)
    w3 = torch.randn(d_ff, d_model, generator=generator)

    layer = SwiGLU(d_model, d_ff)
    layer.w1.weight.data = w1
    layer.w2.weight.data = w2
    layer.w3.weight.data = w3

    expected = pytorch_linear(
        F.silu(pytorch_linear(x, w1)) * pytorch_linear(x, w3),
        w2,
    )
    assert_tensors_close(layer(x), expected, atol=1e-5)
