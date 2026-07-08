"""One-off helper: regenerate tests/testdata/bpe/microstories_golden.json."""

import json
from pathlib import Path

from blocksmith_lm.train_bpe import train_bpe

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/testdata/corpus/microstories.txt"
OUT = ROOT / "tests/testdata/bpe/microstories_golden.json"
VOCAB_SIZE = 512
SPECIAL = ["<|endoftext|>"]


def main() -> None:
    vocab, merges = train_bpe(str(CORPUS), VOCAB_SIZE, SPECIAL, num_processes=1)
    golden = {
        "vocab_size": VOCAB_SIZE,
        "special_tokens": SPECIAL,
        "corpus": "corpus/microstories.txt",
        "vocab": {str(k): list(v) for k, v in sorted(vocab.items())},
        "merges": [[list(a), list(b)] for a, b in merges],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(vocab)} vocab, {len(merges)} merges)")


if __name__ == "__main__":
    main()
