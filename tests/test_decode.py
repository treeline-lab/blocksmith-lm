import torch

from blocksmith_lm.decode import decode_tokens
from blocksmith_lm.transformer_lm import TransformerLM


def test_decode_tokens_returns_vocab_index(vocab_size, context_length, d_model, n_heads, d_ff, theta):
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=1,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    for module in model.modules():
        if hasattr(module, "weight") and module.weight is not None and module.weight.ndim >= 1:
            torch.nn.init.normal_(module.weight, std=0.02)

    token_ids = [1, 4, 7, 2]
    next_id = decode_tokens(token_ids, model)
    assert isinstance(next_id, int)
    assert 0 <= next_id < vocab_size
