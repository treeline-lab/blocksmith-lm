import torch

from blocksmith_lm.transformer_block import TransformerBlock


def _init_block(block: TransformerBlock, d_model: int, d_ff: int):
    for module in block.modules():
        if hasattr(module, "weight") and module.weight is not None and module.weight.ndim >= 1:
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


def test_transformer_block_forward(in_features, d_model, n_heads, d_ff, context_length, theta):
    block = TransformerBlock(d_model, n_heads, d_ff, context_length, theta)
    _init_block(block, d_model, d_ff)
    out1 = block(in_features)
    out2 = block(in_features)
    assert out1.shape == in_features.shape
    torch.testing.assert_close(out1, out2)
    assert torch.isfinite(out1).all()
