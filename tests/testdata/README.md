# Test data

Small, committed inputs for unit tests and smoke tests. Full training corpora belong in the gitignored `data/` directory at the repo root.

## Corpus files (`corpus/`)

| File | Description |
|---|---|
| `microstories.txt` | Four TinyStories-style excerpts (~4.5 KB), delimited by `<\|endoftext\|>`. Sliced from the public TinyStories validation split (CDLA-Sharing-1.0) for realistic BPE/training smoke tests. |
| `ascii.txt` | Short ASCII sample for tokenizer round-trip tests. |
| `unicode.txt` | Mixed Unicode sample (accents, CJK, emoji). |
| `special_tokens.txt` | Edge cases around the `<\|endoftext\|>` special token. |

## BPE goldens (`bpe/`)

| File | Description |
|---|---|
| `microstories_golden.json` | Expected vocab and merges from training BPE on `microstories.txt` with `vocab_size=512` and special token `<\|endoftext\|>`. |

Regenerate after changing BPE training or the corpus:

```sh
uv run python scripts/generate_bpe_golden.py
```

Golden vocab entries are stored as byte integer lists (e.g. `"195": [195]`) so raw bytes round-trip correctly through JSON.

## Full TinyStories (local only)

Download the full dataset to `data/` (gitignored):

```text
data/TinyStoriesV2-GPT4-train.txt
data/TinyStoriesV2-GPT4-valid.txt
```

Tests do not require these files. They are only needed for full `llm --train` runs.

## License of the test data

`corpus/microstories.txt` is an excerpt of TinyStories and stays under its license, [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). The repository's MIT license covers the code and the other files in this directory.
