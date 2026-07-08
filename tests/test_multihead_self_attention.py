import torch

from blocksmith_lm.multihead_self_attention import MultiheadSelfAttention
from tests.common import assert_tensors_close, pytorch_multihead_self_attention


def test_multihead_self_attention_matches_pytorch(in_features, d_model, n_heads):
    attn = MultiheadSelfAttention(d_model, n_heads)
    for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
        torch.nn.init.normal_(getattr(attn, name).weight, std=0.02)

    expected = pytorch_multihead_self_attention(
        in_features,
        attn.q_proj.weight,
        attn.k_proj.weight,
        attn.v_proj.weight,
        attn.output_proj.weight,
        n_heads,
    )
    assert_tensors_close(attn(in_features), expected, atol=1e-5)
