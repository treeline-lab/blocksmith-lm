"""CLI wiring for --model architectures via build_language_model / load_model."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from blocksmith_lm.adamw import AdamW
from blocksmith_lm.checkpoint import load_checkpoint, save_checkpoint
from blocksmith_lm.delta_rule_lm import DeltaRuleLM
from blocksmith_lm.llm import MODEL_TYPES, build_language_model, generate_completion, train_model
from blocksmith_lm.lstm_lm import LSTMLM
from blocksmith_lm.mlp_lm import MLPLM
from blocksmith_lm.looped_transformer_lm import LoopedTransformerLM
from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.train_bpe import train_bpe
from blocksmith_lm.transformer_lm import TransformerLM
from tests.common import CORPUS_PATH


def _tiny_tokenizer_and_tokens():
    vocab, merges = train_bpe(
        str(CORPUS_PATH / "microstories.txt"),
        vocab_size=256,
        special_tokens=["<|endoftext|>"],
        num_processes=1,
    )
    tok = Tokenizer(vocab, merges, ["<|endoftext|>"])
    text = (CORPUS_PATH / "microstories.txt").read_text(encoding="utf-8")
    tokens = np.array(tok.encode(text), dtype=np.int64)
    return tok, tokens, len(vocab)


def _common_kwargs(vocab_size: int, **overrides):
    kwargs = dict(
        vocab_size=vocab_size,
        context_length=16,
        num_layers=1,
        num_loops=1,
        d_model=32,
        num_heads=2,
        d_ff=64,
        theta=10000.0,
        device=torch.device("cpu"),
        dtype=None,
    )
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    ("model_type", "expected_cls", "extra"),
    [
        ("plain", TransformerLM, {}),
        ("looped", LoopedTransformerLM, {"num_loops": 2}),
        ("mlp", MLPLM, {}),
        ("delta", DeltaRuleLM, {"gate_mode": "scalar", "beta_max": 2.0, "num_householder": 2}),
        ("lstm", LSTMLM, {}),
    ],
)
def test_build_language_model_constructs_expected_class(model_type, expected_cls, extra):
    model = build_language_model(model_type, **_common_kwargs(32, **extra))
    assert isinstance(model, expected_cls)
    if model_type == "delta":
        assert model.gate_mode == "scalar"
        assert model.beta_max == 2.0
        assert model.layers[0].attn.num_householder == 2


def test_model_types_tuple_matches_cli_choices():
    assert MODEL_TYPES == ("plain", "looped", "mlp", "delta", "lstm")


@pytest.mark.parametrize("model_type", ["delta", "lstm"])
def test_train_and_checkpoint_roundtrip_for_recurrent_cli_models(tmp_path, model_type):
    torch.manual_seed(0)
    tok, tokens, vocab_size = _tiny_tokenizer_and_tokens()
    kwargs = _common_kwargs(
        vocab_size,
        gate_mode="channel",
        gate_quantization="bfloat16",
        use_short_conv=False,
    )
    model = build_language_model(model_type, **kwargs)

    losses = []
    train_model(
        model,
        tokens,
        max_iters=8,
        batch_size=4,
        context_length=16,
        device="cpu",
        lr_max=3e-3,
        lr_min=3e-4,
        warmup_iters=2,
        grad_clip=1.0,
        log_every=4,
        on_log=lambda it, loss, acc, lr: losses.append(loss),
    )
    assert len(losses) >= 2 and all(np.isfinite(losses))

    ckpt = tmp_path / "checkpoint.pt"
    optimizer = AdamW(model.parameters(), lr=3e-3)
    save_checkpoint(model, optimizer, 8, ckpt)

    # Mimic hyperparameters.json fields that load_model / train persist.
    hyperparameters = {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "context_length": 16,
        "num_layers": 1,
        "num_loops": 1,
        "d_model": 32,
        "num_heads": 2,
        "d_ff": 64,
        "theta": 10000.0,
        "gate_mode": "channel",
        "beta_max": 1.0,
        "num_householder": 1,
        "use_short_conv": False,
        "gate_quantization": "bfloat16",
        "device": "cpu",
        "dtype": None,
        "lr_max": 3e-3,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.01,
    }
    (tmp_path / "hyperparameters.json").write_text(json.dumps(hyperparameters), encoding="utf-8")

    restored = build_language_model(
        hyperparameters["model_type"],
        vocab_size=hyperparameters["vocab_size"],
        context_length=hyperparameters["context_length"],
        num_layers=hyperparameters["num_layers"],
        num_loops=hyperparameters["num_loops"],
        d_model=hyperparameters["d_model"],
        num_heads=hyperparameters["num_heads"],
        d_ff=hyperparameters["d_ff"],
        theta=hyperparameters["theta"],
        device=torch.device("cpu"),
        dtype=None,
        gate_mode=hyperparameters["gate_mode"],
        beta_max=hyperparameters["beta_max"],
        num_householder=hyperparameters["num_householder"],
        use_short_conv=hyperparameters["use_short_conv"],
        gate_quantization=hyperparameters["gate_quantization"],
    )
    restored_opt = AdamW(restored.parameters(), lr=3e-3)
    assert load_checkpoint(ckpt, restored, restored_opt) == 8

    out = generate_completion(
        restored,
        tok,
        "Once upon a time",
        max_new_tokens=4,
        context_length=16,
        device=torch.device("cpu"),
    )
    assert isinstance(out, str)


def test_build_language_model_rejects_unknown_type():
    with pytest.raises(ValueError, match="Invalid model type"):
        build_language_model("not-a-model", **_common_kwargs(16))
