import pytest
import torch

from blocksmith_lm.adamw import AdamW
from blocksmith_lm.checkpoint import load_checkpoint, save_checkpoint
from blocksmith_lm.cross_entropy_loss import cross_entropy_loss
from blocksmith_lm.data_loading import data_loading
from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.train_bpe import train_bpe
from blocksmith_lm.transformer_lm import TransformerLM
from tests.common import CORPUS_PATH, golden_vocab_and_merges, load_microstories_golden


@pytest.mark.slow
def test_smoke_train_and_checkpoint(tmp_path):
    golden = load_microstories_golden()
    vocab, merges = train_bpe(
        str(CORPUS_PATH / "microstories.txt"),
        vocab_size=min(128, golden["vocab_size"]),
        special_tokens=golden["special_tokens"],
        num_processes=1,
    )
    tok = Tokenizer(vocab, merges, golden["special_tokens"])
    text = (CORPUS_PATH / "microstories.txt").read_text(encoding="utf-8")[:500]
    token_ids = tok.encode(text)
    assert len(token_ids) > 20

    import numpy as np

    dataset = np.array(token_ids, dtype=np.int64)
    vocab_size = len(vocab)
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=16,
        num_layers=1,
        d_model=32,
        num_heads=2,
        d_ff=64,
        theta=10000.0,
    )
    optimizer = AdamW(model.parameters(), lr=1e-3)

    for step in range(3):
        x, y = data_loading(dataset, batch_size=2, context_length=8, device="cpu")
        optimizer.zero_grad()
        logits = model(x)
        loss = cross_entropy_loss(logits, y)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)

    ckpt = tmp_path / "smoke.pt"
    save_checkpoint(model, optimizer, 3, ckpt)

    restored = TransformerLM(
        vocab_size=vocab_size,
        context_length=16,
        num_layers=1,
        d_model=32,
        num_heads=2,
        d_ff=64,
        theta=10000.0,
    )
    restored_opt = AdamW(restored.parameters(), lr=1e-3)
    assert load_checkpoint(ckpt, restored, restored_opt) == 3
