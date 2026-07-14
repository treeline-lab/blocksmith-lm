"""The top-level programmatic train/generate entry points (roadmap: library use
without the argparse CLI)."""
import numpy as np
import torch

import blocksmith_lm
from blocksmith_lm import (
    Tokenizer,
    build_language_model,
    generate_completion,
    train_bpe,
    train_model,
)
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


def test_top_level_exports_are_available():
    for name in ("train_model", "generate_completion", "load_model",
                 "LoadedModel", "build_language_model"):
        assert name in blocksmith_lm.__all__
        assert getattr(blocksmith_lm, name) is not None


def test_import_blocksmith_lm_does_not_eagerly_load_cli(tmp_path):
    # `import blocksmith_lm` must stay light: the heavy CLI module is loaded lazily.
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c",
         "import blocksmith_lm, sys; print('blocksmith_lm.llm' in sys.modules)"],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "False"


def test_train_model_runs_and_reduces_loss():
    torch.manual_seed(0)
    tok, tokens, vocab_size = _tiny_tokenizer_and_tokens()
    model = build_language_model(
        "plain", vocab_size=vocab_size, context_length=16, num_layers=1,
        num_loops=1, d_model=32, num_heads=2, d_ff=64, theta=10000.0,
        device=torch.device("cpu"), dtype=None,
    )

    losses = []
    returned_model, optimizer = train_model(
        model, tokens, max_iters=30, batch_size=4, context_length=16, device="cpu",
        lr_max=3e-3, lr_min=3e-4, warmup_iters=3, grad_clip=1.0, log_every=5,
        on_log=lambda it, loss, acc, lr: losses.append(loss),
    )

    assert returned_model is model
    assert optimizer is not None
    assert len(losses) >= 2 and all(np.isfinite(losses))
    assert losses[-1] < losses[0]  # the model learns something


def test_train_model_checkpoint_callback_fires(tmp_path):
    torch.manual_seed(0)
    _, tokens, vocab_size = _tiny_tokenizer_and_tokens()
    model = build_language_model(
        "plain", vocab_size=vocab_size, context_length=16, num_layers=1,
        num_loops=1, d_model=32, num_heads=2, d_ff=64, theta=10000.0,
        device=torch.device("cpu"), dtype=None,
    )
    seen = []
    train_model(
        model, tokens, max_iters=6, batch_size=4, context_length=16, device="cpu",
        ckpt_every=3, on_checkpoint=lambda it, m, opt: seen.append(it),
    )
    assert seen == [3, 6]


def test_generate_completion_returns_text():
    torch.manual_seed(0)
    tok, tokens, vocab_size = _tiny_tokenizer_and_tokens()
    model = build_language_model(
        "plain", vocab_size=vocab_size, context_length=16, num_layers=1,
        num_loops=1, d_model=32, num_heads=2, d_ff=64, theta=10000.0,
        device=torch.device("cpu"), dtype=None,
    )
    train_model(model, tokens, max_iters=5, batch_size=4, context_length=16, device="cpu")
    out = generate_completion(
        model, tok, "Once upon a time", max_new_tokens=8,
        context_length=16, device=torch.device("cpu"),
    )
    assert isinstance(out, str)
