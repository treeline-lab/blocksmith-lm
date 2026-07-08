# BlocksmithLM

BlocksmithLM is a small, from-scratch decoder-only transformer language model implementation in PyTorch.

It is intended as a readable research and experimentation codebase: the main model components are implemented directly, including embeddings, attention, RoPE, transformer blocks, normalization, optimization utilities, checkpointing, tokenization, and a basic training/inference CLI.

## Status

The core transformer implementation is stable and used by the `finite-automata-microscope` paper experiments. Additional tests, documentation, and CLI polish are ongoing.

## Package

The Python package is:

```python
import blocksmith_lm
```

The GitHub repository name uses a hyphen:

```text
blocksmith-lm
```

The Python import package uses an underscore:

```text
blocksmith_lm
```

## What Is Included

- Decoder-only transformer language model (`TransformerLM`)
- Looped variant with weight-shared depth (`LoopedTransformerLM`, CLI: `--model looped`)
- Attention-free per-position MLP language model (`MLPLM`, CLI: `--model mlp`)
- Multi-head self-attention with optional RoPE
- Transformer blocks with RMSNorm and SwiGLU
- BPE tokenizer utilities
- Cross-entropy loss and softmax utilities
- AdamW, learning-rate scheduling, and gradient clipping
- Checkpoint save/load helpers
- Data loading and training utilities
- Text decoding/inference helpers

## Development Setup

This project is intended to work with `uv`.

```sh
uv sync --group dev
```

After installation, check the CLI entry point with:

```sh
uv run python -m blocksmith_lm.llm --help
```

## Running Tests

Run the full suite:

```sh
uv run pytest
```

Run a single module:

```sh
uv run pytest tests/test_tokenizer.py
uv run pytest tests/test_train_bpe.py::test_train_bpe_matches_golden
```

Skip slow integration tests:

```sh
uv run pytest -m "not slow"
```

Test inputs live under `tests/testdata/` (including `corpus/microstories.txt`, a small committed excerpt for BPE and tokenizer tests).

## Local training data

Full corpora are **not** included in the repository. Download TinyStories (or any `.txt` corpus) into gitignored `data/`:

```text
data/TinyStoriesV2-GPT4-train.txt
data/TinyStoriesV2-GPT4-valid.txt
```

Then run the CLI with an explicit path (there is no default `-i`):

```sh
uv run python -m blocksmith_lm.llm --build-vocab --encode --train \
  -i data/TinyStoriesV2-GPT4-train.txt
```

To try the pipeline without downloading data:

```sh
./examples/smoke_train.sh
# equivalent to:
uv run python -m blocksmith_lm.llm --demo --build-vocab --encode --train --max-iters 50
```

Looped smoke test (shared block, four iterations; `--demo` skips validation):

```sh
uv run python -m blocksmith_lm.llm --demo --build-vocab --encode --train \
  --model looped --loops 4 --max-iters 50
```

The constant `DEFAULT_INPUT` in `blocksmith_lm.llm` remains the conventional TinyStories train path for documentation and path inference examples; it is not assumed to exist on clone.

## Model architectures

The training CLI supports three decoder layouts via `--model`:

| `--model` | Class | Depth flag | Notes |
|-----------|-------|------------|-------|
| `plain` (default) | `TransformerLM` | `--layers` | Stacked blocks, each with its own weights |
| `looped` | `LoopedTransformerLM` | `--loops` | One shared `TransformerBlock` applied repeatedly |
| `mlp` | `MLPLM` | `--layers` | Stacked per-position MLP blocks, no attention; `--heads`, `--theta`, and `--loops` are ignored |

Examples:

```sh
# Standard stacked transformer (default)
uv run python -m blocksmith_lm.llm --build-vocab --encode --train \
  -i data/TinyStoriesV2-GPT4-train.txt --layers 4

# Looped transformer (--layers is ignored)
uv run python -m blocksmith_lm.llm --build-vocab --encode --train \
  -i data/TinyStoriesV2-GPT4-train.txt --model looped --loops 12

# Per-position MLP, no attention (--heads and --theta are ignored)
uv run python -m blocksmith_lm.llm --build-vocab --encode --train \
  -i data/TinyStoriesV2-GPT4-train.txt --model mlp --layers 4
```

Each run writes `hyperparameters.json` with `model_type` and `num_loops`. Inference reloads the correct class from that file. Runs created before looped support omit `model_type` and load as `plain`.

Full CLI examples: `uv run python -m blocksmith_lm.llm --help`

## Example Imports

The main classes and utilities are re-exported from the top-level package:

```python
from blocksmith_lm import TransformerLM, LoopedTransformerLM, MLPLM, Tokenizer, AdamW
```

For a runnable end-to-end example that drives the library directly (no CLI) —
train a tiny tokenizer and model on the committed sample corpus, checkpoint, and
generate — see `examples/minimal_train.py`:

```sh
uv run python examples/minimal_train.py
```

The fully qualified module paths remain valid and unchanged, if you prefer them:

```python
from blocksmith_lm.transformer_lm import TransformerLM
from blocksmith_lm.looped_transformer_lm import LoopedTransformerLM
from blocksmith_lm.mlp_lm import MLPLM
from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.adamw import AdamW
```

## Repository Layout

Expected layout:

```text
blocksmith-lm/
  blocksmith_lm/        # Python package source
  tests/                # Package tests
  data/                 # Local datasets and tokenized corpora; ignored by Git
  runs/                 # Local training outputs and checkpoints; ignored by Git
  pyproject.toml        # Package metadata and dependencies
  README.md
```

`blocksmith_lm/` is the only importable package directory. It should contain reusable model, tokenizer, optimization, checkpointing, and training code.

`tests/` is used for package tests.

`data/` is for local corpora, vocabularies, merges, token encodings, and other generated or downloaded inputs. These files can be large and should not be committed.

`runs/` is for local experiment outputs: checkpoints, logs, plots, metrics, and generated samples. These files should also stay out of Git unless a small artifact is intentionally added for documentation.

## Repository Scope

BlocksmithLM is the general-purpose transformer package. Project-specific experiments, paper code, generated datasets, checkpoints, and run artifacts should live in separate repositories or ignored local directories.

Large artifacts such as model checkpoints, tokenized corpora, and training runs are intentionally excluded from the package repository.

## Roadmap

- Expose programmatic `train`/`generate` entry points (training and inference
  logic currently lives in the `blocksmith_lm.llm` CLI)
- Expand the example suite beyond the minimal training script
