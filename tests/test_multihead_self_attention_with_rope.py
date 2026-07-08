import torch
import torch.nn.functional as F
from einops import rearrange

from blocksmith_lm.multihead_self_attention_with_rope import MultiheadSelfAttentionWithRoPE
from blocksmith_lm.rotary_positional_embedding import RotaryPositionalEmbedding
from tests.common import assert_tensors_close


def _pytorch_mha_with_rope(
    in_features: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    token_positions: torch.Tensor,
) -> torch.Tensor:
    q = F.linear(in_features, q_weight)
    k = F.linear(in_features, k_weight)
    v = F.linear(in_features, v_weight)
    q = rearrange(q, "b s (h d) -> b h s d", h=num_heads)
    k = rearrange(k, "b s (h d) -> b h s d", h=num_heads)
    v = rearrange(v, "b s (h d) -> b h s d", h=num_heads)

    d_k = q.shape[-1]
    rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len)
    q = rope(q, token_positions)
    k = rope(k, token_positions)

    attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attended = rearrange(attended, "b h s d -> b s (h d)")
    return F.linear(attended, o_weight)


def test_multihead_self_attention_with_rope_matches_pytorch(in_features, d_model, n_heads, context_length, theta, pos_ids):
    attn = MultiheadSelfAttentionWithRoPE(d_model, n_heads, context_length, theta)
    for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
        torch.nn.init.normal_(getattr(attn, name).weight, std=0.02)

    positions = pos_ids.unsqueeze(0).expand(in_features.shape[0], -1)
    expected = _pytorch_mha_with_rope(
        in_features,
        attn.q_proj.weight,
        attn.k_proj.weight,
        attn.v_proj.weight,
        attn.output_proj.weight,
        n_heads,
        context_length,
        theta,
        positions,
    )
    assert_tensors_close(attn(in_features, positions), expected, atol=1e-5)
