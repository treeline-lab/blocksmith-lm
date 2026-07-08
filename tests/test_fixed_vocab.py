from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.train_bpe import build_fixed_vocab


def test_build_fixed_vocab_roundtrip():
    spec = {"0": 0, "1": 1, "?": 2, "ACCEPT": 3, "REJECT": 4}
    vocab, merges, token_to_id, ordered = build_fixed_vocab(spec)
    assert merges == []
    tok = Tokenizer(vocab, merges, [], mode="fixed", fixed_vocab_tokens=ordered, fixed_vocab_map=token_to_id)
    text = "01?ACCEPT"
    assert tok.decode(tok.encode(text)) == text
