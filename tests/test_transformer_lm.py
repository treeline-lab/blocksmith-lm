import torch

from blocksmith_lm.transformer_lm import TransformerLM


def _init_model(model: TransformerLM):
    for module in model.modules():
        if hasattr(module, "weight") and module.weight is not None and module.weight.ndim >= 1:
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


def test_transformer_lm_forward(token_ids, vocab_size, context_length, d_model, n_heads, d_ff, theta):
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=2,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    _init_model(model)
    logits1 = model(token_ids)
    logits2 = model(token_ids)
    assert logits1.shape == (token_ids.shape[0], token_ids.shape[1], vocab_size)
    torch.testing.assert_close(logits1, logits2)
    assert torch.isfinite(logits1).all()


def test_transformer_lm_truncated_input(token_ids, vocab_size, context_length, d_model, n_heads, d_ff, theta):
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=1,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    _init_model(model)
    short_ids = token_ids[:, : token_ids.shape[1] // 2]
    logits = model(short_ids)
    assert logits.shape == (short_ids.shape[0], short_ids.shape[1], vocab_size)
