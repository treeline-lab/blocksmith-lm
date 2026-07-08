from blocksmith_lm.tokenizer import Tokenizer
from tests.common import CORPUS_PATH, golden_vocab_and_merges, load_microstories_golden


def _microstories_tokenizer() -> Tokenizer:
    golden = load_microstories_golden()
    vocab, merges = golden_vocab_and_merges(golden)
    return Tokenizer(vocab, merges, golden["special_tokens"])


def test_tokenizer_roundtrip_ascii():
    tok = _microstories_tokenizer()
    text = (CORPUS_PATH / "ascii.txt").read_text(encoding="utf-8")
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_tokenizer_roundtrip_unicode():
    tok = _microstories_tokenizer()
    text = (CORPUS_PATH / "unicode.txt").read_text(encoding="utf-8")
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_tokenizer_roundtrip_microstories():
    tok = _microstories_tokenizer()
    text = (CORPUS_PATH / "microstories.txt").read_text(encoding="utf-8")
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_tokenizer_special_tokens_preserved():
    tok = _microstories_tokenizer()
    text = (CORPUS_PATH / "special_tokens.txt").read_text(encoding="utf-8")
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert b"<|endoftext|>" in {tok.vocab[i] for i in ids}


def test_tokenizer_encode_iterable():
    tok = _microstories_tokenizer()
    parts = ["Once upon a time", " there was a fox."]
    streamed = list(tok.encode_iterable(parts))
    assert streamed == tok.encode("".join(parts))
