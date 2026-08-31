import time

import pytest

from blocksmith_lm.train_bpe import train_bpe
from tests.common import CORPUS_PATH, golden_vocab_and_merges, load_microstories_golden


@pytest.mark.timeout(30)
def test_train_bpe_matches_golden():
    golden = load_microstories_golden()
    vocab, merges = train_bpe(
        str(CORPUS_PATH / "microstories.txt"),
        golden["vocab_size"],
        golden["special_tokens"],
        num_processes=1,
    )
    expected_vocab, expected_merges = golden_vocab_and_merges(golden)
    assert merges == expected_merges
    assert set(vocab.keys()) == set(expected_vocab.keys())
    assert set(vocab.values()) == set(expected_vocab.values())


@pytest.mark.slow
def test_train_bpe_speed():
    start = time.time()
    train_bpe(
        str(CORPUS_PATH / "microstories.txt"),
        vocab_size=256,
        special_tokens=["<|endoftext|>"],
        num_processes=1,
    )
    assert time.time() - start < 5.0


def test_train_bpe_special_token_not_merged():
    vocab, _ = train_bpe(
        str(CORPUS_PATH / "microstories.txt"),
        vocab_size=256,
        special_tokens=["<|endoftext|>"],
        num_processes=1,
    )
    non_special = [word for word in vocab.values() if word != b"<|endoftext|>"]
    for word in non_special:
        assert b"<|" not in word
