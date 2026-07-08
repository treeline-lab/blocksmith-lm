import torch
from einops import rearrange

from blocksmith_lm.scaled_dot_product_attention import scaled_dot_product_attention
from tests.common import assert_tensors_close, pytorch_sdpa_causal


def test_scaled_dot_product_attention_matches_pytorch_3d(q, k, v):
    assert_tensors_close(
        scaled_dot_product_attention(q, k, v, mask=torch.tril(torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool))),
        pytorch_sdpa_causal(q, k, v),
        atol=1e-5,
    )


def test_scaled_dot_product_attention_matches_pytorch_4d(q, k, v):
    q4 = rearrange(q, "(batch head) seq d -> batch head seq d", head=2)
    k4 = rearrange(k, "(batch head) seq d -> batch head seq d", head=2)
    v4 = rearrange(v, "(batch head) seq d -> batch head seq d", head=2)
    mask4 = torch.tril(torch.ones(q4.shape[-2], q4.shape[-2], dtype=torch.bool)).unsqueeze(0).expand(2, -1, -1)
    assert_tensors_close(
        scaled_dot_product_attention(q4, k4, v4, mask=mask4),
        pytorch_sdpa_causal(q4, k4, v4),
        atol=1e-5,
    )
