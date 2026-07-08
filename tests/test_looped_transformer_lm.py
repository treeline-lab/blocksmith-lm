import pytest
import torch

from blocksmith_lm.looped_transformer_lm import LoopedTransformerLM
from blocksmith_lm.transformer_lm import TransformerLM


def _init_model(model: torch.nn.Module):
    for module in model.modules():
        if hasattr(module, "weight") and module.weight is not None and module.weight.ndim >= 1:
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


def _param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_looped_transformer_lm_forward(token_ids, vocab_size, context_length, d_model, n_heads, d_ff, theta):
    model = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=3,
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


def test_looped_transformer_lm_truncated_input(token_ids, vocab_size, context_length, d_model, n_heads, d_ff, theta):
    model = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=2,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    _init_model(model)
    short_ids = token_ids[:, : token_ids.shape[1] // 2]
    logits = model(short_ids)
    assert logits.shape == (short_ids.shape[0], short_ids.shape[1], vocab_size)


def test_num_loops_must_be_at_least_one(vocab_size, context_length, d_model, n_heads, d_ff, theta):
    with pytest.raises(ValueError, match=r"num_loops must be >= 1"):
        LoopedTransformerLM(
            vocab_size=vocab_size,
            context_length=context_length,
            num_loops=0,
            d_model=d_model,
            num_heads=n_heads,
            d_ff=d_ff,
            theta=theta,
        )


def test_more_loops_change_output(token_ids, vocab_size, context_length, d_model, n_heads, d_ff, theta):
    shallow = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=1,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    deep = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=4,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    _init_model(shallow)
    _init_model(deep)
    logits_shallow = shallow(token_ids)
    logits_deep = deep(token_ids)
    assert not torch.allclose(logits_shallow, logits_deep)


def test_parameter_count_independent_of_num_loops(vocab_size, context_length, d_model, n_heads, d_ff, theta):
    one_loop = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=1,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    many_loops = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=8,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    assert _param_count(one_loop) == _param_count(many_loops)


def test_looped_has_fewer_params_than_stacked_layers(vocab_size, context_length, d_model, n_heads, d_ff, theta):
    depth = 4
    looped = LoopedTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=depth,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    stacked = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=depth,
        d_model=d_model,
        num_heads=n_heads,
        d_ff=d_ff,
        theta=theta,
    )
    assert _param_count(looped) < _param_count(stacked)
