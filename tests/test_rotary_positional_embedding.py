import torch

from blocksmith_lm.rotary_positional_embedding import RotaryPositionalEmbedding


def test_rope_is_deterministic_and_shape_preserving(in_features, d_model, n_heads, pos_ids, theta):
    d_k = d_model // n_heads
    x = in_features[..., :d_k]
    rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len=x.shape[-2])
    out1 = rope(x, pos_ids)
    out2 = rope(x, pos_ids)
    assert out1.shape == x.shape
    torch.testing.assert_close(out1, out2)
    assert torch.isfinite(out1).all()
