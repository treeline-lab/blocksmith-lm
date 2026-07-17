# BlocksmithLM

BlocksmithLM is a small, from-scratch decoder-only transformer language model implementation in PyTorch.

It is intended as a readable research and experimentation codebase: the main model components are implemented directly, including embeddings, attention, RoPE, transformer blocks, normalization, optimization utilities, checkpointing, tokenization, and a basic training/inference CLI.

## Status

The core transformer implementation is stable and used by several research paper experiments. Additional tests, documentation, and CLI polish are ongoing.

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
- Activation taps for observing or rewriting intermediate tensors (`set_tap`, `TAP_SITES`)
- Transformer blocks with RMSNorm and SwiGLU
- BPE tokenizer utilities
- DFA task machinery: automata with exact per-position ground-truth state, generic builders (ends-with, no-pattern, mod-k counting), and balanced constrained samplers (`dfa.py`, `dfa_sampling.py`). Task catalogs and model vocabularies belong in the paper repositories.
- Cross-entropy loss and softmax utilities
- AdamW, learning-rate scheduling, and gradient clipping
- Checkpoint save/load helpers
- Data loading and training utilities
- Text decoding/inference helpers
- Programmatic `train_model` / `generate_completion` entry points (drive training and inference from Python, no CLI)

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

| `--model`         | Class                 | Depth flag | Notes                                                                                          |
| ----------------- | --------------------- | ---------- | ---------------------------------------------------------------------------------------------- |
| `plain` (default) | `TransformerLM`       | `--layers` | Stacked blocks, each with its own weights                                                      |
| `looped`          | `LoopedTransformerLM` | `--loops`  | One shared `TransformerBlock` applied repeatedly                                               |
| `mlp`             | `MLPLM`               | `--layers` | Stacked per-position MLP blocks, no attention; `--heads`, `--theta`, and `--loops` are ignored |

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

## Activation taps

Research code often needs to read or modify tensors that live inside the
forward pass — attention logits, softmax weights, post-RoPE queries — which
standard PyTorch forward hooks cannot reach because they only see module
inputs and outputs. The tap mechanism places named sites directly on those
tensors.

A tap is a callable `(site_name, tensor) -> tensor | None`. Returning a tensor
replaces the value at that site; returning `None` leaves it unchanged. With no
tap installed (the default), the forward pass is untouched.

```python
import torch
from blocksmith_lm import TransformerLM, set_tap, TAP_SITES

model = TransformerLM(...)

# Log the attention entropy of every layer.
def entropy_tap(site, value):
    if site == "softmax_output":
        entropy = -(value * value.clamp_min(1e-12).log()).sum(-1).mean()
        print(f"attention entropy: {entropy.item():.3f}")
    return None

set_tap(model, entropy_tap)          # install on every module that supports taps
logits = model(token_ids)
set_tap(model, None)                 # remove

# Or tap a single layer only:
model.layers[3].attn.tap = my_tap
```

`TAP_SITES` lists the available site names in forward-pass order:
`rope_cos`, `rope_sin`, `q_post_rope`, `k_post_rope`, `value_vectors`,
`attention_logits`, `softmax_output`, `attention_output`, `mlp_output`,
`residual_stream`. Site placement is documented in
`blocksmith_lm/activation_taps.py`. Taps carry no overhead when unset beyond a
`None` check per site, and gradients flow through replacement tensors, so taps
can be used during training as well as inference.

Current coverage is the RoPE attention path (`MultiheadSelfAttentionWithRoPE`)
plus `TransformerBlock`; the non-RoPE attention module only fires the shared
`attention_logits` / `softmax_output` sites if a tap is passed to
`scaled_dot_product_attention` directly.

## Programmatic training and inference

Training and generation are also exposed as argparse-free functions, so the library
can be driven directly from Python (the same core logic used by the `--train` CLI):

```python
import numpy as np, torch
from blocksmith_lm import build_language_model, train_model, generate_completion

model = build_language_model(
    "plain", vocab_size=vocab_size, context_length=128, num_layers=4, num_loops=1,
    d_model=256, num_heads=8, d_ff=1024, theta=10000.0,
    device=torch.device("cpu"), dtype=None,
)

# tokens: a flat 1-D numpy array of token ids
train_model(
    model, tokens, max_iters=1000, batch_size=32, context_length=128,
    lr_max=3e-3, warmup_iters=100, grad_clip=1.0,
    on_log=lambda it, loss, acc, lr: print(it, loss),
)

text = generate_completion(
    model, tokenizer, "Once upon a time",
    max_new_tokens=64, context_length=128, device=torch.device("cpu"),
)
```

`train_model` runs the same optimization loop as the CLI; file side effects (metrics,
checkpoints) are delegated to optional `on_log` / `on_checkpoint` callbacks. To reload
a trained run from disk for generation, use `load_model` / `LoadedModel`.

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

- Expand the example suite beyond the minimal training script
