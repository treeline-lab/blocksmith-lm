# BlocksmithLM

BlocksmithLM is a small, from-scratch language-model implementation in PyTorch, centered on a decoder-only transformer and related research architectures.

It is intended as a readable research and experimentation codebase: the main model components are implemented directly, including embeddings, attention (RoPE / ALiBi), transformer and looped / MLP layouts, delta-rule and LSTM recurrences with per-step state hooks, activation taps, normalization, optimization utilities, checkpointing, tokenization, and a basic training/inference CLI.

The repository ships a second package beside it, `blocksmith_dfa`: deterministic automata whose state after every prefix is exactly computable, with constrained samplers that keep both labels reachable at any length. A reference suite of 21 regular-language tasks is built on it, with deterministic dataset generation and loading. Formal-language tasks give a probe an exact target to decode, which is why they ship with the models and not inside any one experiment. See [DFA tasks](#dfa-tasks-blocksmith_dfa).

## Status

The core transformer implementation is stable and used by several research experiments. Additional tests, documentation, and CLI polish are ongoing.

## Package

One install provides two Python packages:

```python
import blocksmith_lm    # models, tokenizer, optimizers, training
import blocksmith_dfa   # automata, samplers, the task suite, datasets
```

`blocksmith_dfa` does not import `blocksmith_lm` or torch, so task and dataset
code loads on its own.

The GitHub repository name uses a hyphen:

```text
blocksmith-lm
```

The Python import packages use underscores:

```text
blocksmith_lm
blocksmith_dfa
```

## What Is Included

- Decoder-only transformer language model (`TransformerLM`)
- Looped variant with weight-shared depth (`LoopedTransformerLM`, CLI: `--model looped`)
- Attention-free per-position MLP language model (`MLPLM`, CLI: `--model mlp`)
- Delta-rule family language model (`DeltaRuleLM`, CLI: `--model delta`: DeltaNet / Gated DeltaNet / KDA, plus negative-eigenvalue and DeltaProduct variants)
- LSTM language model with explicit per-step state (`LSTMLM`, CLI: `--model lstm`)
- Multi-head self-attention with optional RoPE, learned absolute positions, or ALiBi bias
- Activation taps for observing or rewriting intermediate tensors (`set_tap`, `TAP_SITES`)
- Per-step state hooks on recurrent models (`StateHook` / `LSTMStateHook`) for probing or overwriting memory mid-sequence
- Transformer blocks with RMSNorm and SwiGLU
- BPE tokenizer utilities
- In `blocksmith_dfa`: automata with exact per-position ground-truth state, generic builders (ends-with, no-pattern, mod-k counting), and balanced constrained samplers (`dfa.py`, `sampling.py`)
- In `blocksmith_dfa`: a reference suite of 21 regular-language tasks with a shared vocabulary, and dataset generation and loading for it or for any other automaton (`suite.py`, `dataset.py`, `task_manifest.py`)
- Cross-entropy loss and softmax utilities, with optional `ignore_index` masking for padded, prompt-masked, or partially supervised batches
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

The training CLI supports five layouts via `--model`:

| `--model`         | Class                 | Depth flag | Notes                                                                                                       |
| ----------------- | --------------------- | ---------- | ----------------------------------------------------------------------------------------------------------- |
| `plain` (default) | `TransformerLM`       | `--layers` | Stacked blocks, each with its own weights                                                                   |
| `looped`          | `LoopedTransformerLM` | `--loops`  | One shared `TransformerBlock` applied repeatedly                                                            |
| `mlp`             | `MLPLM`               | `--layers` | Stacked per-position MLP blocks, no attention; `--heads`, `--theta`, and `--loops` are ignored              |
| `delta`           | `DeltaRuleLM`         | `--layers` | DeltaNet family; `--ctx` is a data window only; `--loops` and `--theta` are ignored                         |
| `lstm`            | `LSTMLM`              | `--layers` | Explicit `LSTMCell` stack; `--ctx` is a data window only; `--loops`, `--heads`, `--theta`, `--d-ff` ignored |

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

# Gated DeltaNet smoke test
uv run python -m blocksmith_lm.llm --demo --build-vocab --encode --train \
  --model delta --gate-mode scalar --layers 2 --max-iters 50

# LSTM smoke test
uv run python -m blocksmith_lm.llm --demo --build-vocab --encode --train \
  --model lstm --layers 2 --max-iters 50
```

Each run writes `hyperparameters.json` with `model_type` (and for delta: `gate_mode`, `beta_max`, `num_householder`, `use_short_conv`, `gate_quantization`). Inference reloads the correct class from that file. Runs created before looped support omit `model_type` and load as `plain`.

`TransformerLM` also accepts options not exposed on the CLI: `pos_encoding="rope"` (default) or `"learned"`, and `use_alibi=True` for ALiBi distance bias (Press et al., 2022) on the non-RoPE attention path. ALiBi is disabled by default.

Full CLI examples: `uv run python -m blocksmith_lm.llm --help`

### Recurrent models and state hooks

`DeltaRuleLM` and `LSTMLM` exist for state-dynamics experiments: the recurrence is run step by step so hooks can read or overwrite memory at any position. They train through the same CLI path as transformers; probing and causal substitution still use the library API.

`DeltaRuleAttention` gate modes (`--gate-mode` / `gate_mode=`):

| `gate_mode` | Architecture   | Notes                 |
| ----------- | -------------- | --------------------- |
| `"none"`    | DeltaNet       | No decay gate         |
| `"scalar"`  | Gated DeltaNet | Per-head scalar decay |
| `"channel"` | KDA            | Per-key-channel decay |

Additional knobs: `--beta-max 2.0` for the negative-eigenvalue regime, `--num-householder >1` for DeltaProduct, `--gate-quantization bfloat16` so saturated gates are reachable in training, and `--no-short-conv` to disable the depthwise causal short conv. There is no positional encoding. Order comes from the recurrence. Sequences are assumed unpadded (bucket by length upstream when not using the CLI windowed loader).

```python
import torch
from blocksmith_lm import DeltaRuleLM, LSTMLM

delta = DeltaRuleLM(
    vocab_size=256, num_layers=2, d_model=128, num_heads=4, d_ff=256,
    gate_mode="scalar",  # or "none" / "channel"
)
lstm = LSTMLM(vocab_size=256, num_layers=2, d_model=128)

# Optional: read or overwrite state at a position (same contract as activation taps,
# with the position made explicit). Return a replacement tensor/pair, or None.
def zero_memory(position, state):
    return torch.zeros_like(state) if position == 3 else None

logits = delta(token_ids, state_hooks={0: zero_memory})
logits, memories = delta(token_ids, store_states=True)  # one (B, H, T, d_k, d_v) per layer
```

`LSTMLM` uses the same `state_hooks` / `store_states` pattern; hooks receive and return `(h, c)` pairs.

## Example Imports

The main classes and utilities are re-exported from the top-level package:

```python
from blocksmith_lm import (
    TransformerLM, LoopedTransformerLM, MLPLM, DeltaRuleLM, LSTMLM,
    Tokenizer, AdamW,
)
```

See `examples/minimal_train.py` for a runnable end-to-end example that drives the
library directly, with no CLI: it trains a tiny tokenizer and model on the
committed sample corpus, checkpoints, and generates.

```sh
uv run python examples/minimal_train.py
```

The fully qualified module paths remain valid and unchanged, if you prefer them:

```python
from blocksmith_lm.transformer_lm import TransformerLM
from blocksmith_lm.looped_transformer_lm import LoopedTransformerLM
from blocksmith_lm.mlp_lm import MLPLM
from blocksmith_lm.delta_rule_lm import DeltaRuleLM
from blocksmith_lm.lstm_lm import LSTMLM
from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.adamw import AdamW
```

## Activation taps

Research code often needs to read or modify tensors that live inside the
forward pass, such as attention logits, softmax weights, and post-RoPE queries.
Standard PyTorch forward hooks cannot reach them, because a hook only sees a
module's inputs and outputs. The tap mechanism places named sites directly on those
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

For recurrent models, use `state_hooks` / `store_states` on `DeltaRuleLM` and
`LSTMLM` instead of activation taps. Those expose the memory tensors the
recurrence carries forward (see [Recurrent models and state hooks](#recurrent-models-and-state-hooks)).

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

## DFA tasks (`blocksmith_dfa`)

Formal-language tasks are useful for interpretability work because the ground
truth is exact. DFA state after every prefix is computable, so a linear probe
measures whether the state is decodable rather than how good the annotation was.
`blocksmith_dfa.dfa` holds the automaton and
the generic builders; `blocksmith_dfa.sampling` holds the samplers.

`DFA` is a frozen dataclass carrying an explicit transition table. `simulate`
returns the per-position state, a validity flag that goes to 0 once a reject
sink is entered, the final state, and the accept/reject label.

```python
import numpy as np
from blocksmith_dfa import (
    ends_with_dfa,
    generate_balanced_dataset,
    generate_sample,
    mod_k_dfa,
    no_pattern_dfa,
)

vocab = {"0": 0, "1": 1}
dfa = ends_with_dfa("101", symbol_to_token_id=vocab)

states, valid_so_far, final_state, label = dfa.simulate(list("11010"))

# One string of a chosen length and label, or a balanced dataset.
rng = np.random.default_rng(0)
sample = generate_sample(dfa, length=16, target_label="accept", rng=rng)
dataset = generate_balanced_dataset(dfa, count=2000, length_range=(4, 32), rng=rng)
```

Three generic builders cover the common shapes. `ends_with_dfa(pattern)` accepts
strings ending in `pattern`. `no_pattern_dfa(pattern)` accepts strings that never
contain it, using KMP match states with an absorbing reject sink.
`mod_k_dfa(k, alphabet=..., count_symbol=...)` accepts when the count of a symbol
is divisible by `k`; parity is `mod_k_dfa(2, alphabet=("0", "1"), count_symbol="1")`.
Anything they do not express is built by constructing `DFA` directly.

Balanced sampling is the reason the samplers exist. A uniform random walk over a
sink language is hopeless. It essentially never rejects `no_10110` at long
lengths, and essentially never accepts a contains-style language at short ones.
The samplers steer the walk per step, or plant the trigger outright, so both
labels stay reachable at every feasible length. When a length and label are
genuinely incompatible, `generate_sample` raises an exception rather than
returning a mislabelled string.

Samples are plain dicts and stay unpadded; batching, padding, and model
vocabularies are up to the caller. `pack_sample` produces the standard
shape (`tokens`, `states`, `valid_so_far`, `final_state`, `label`, `length`,
`task`, `symbols`), and `split_train_valid` handles the train/validation split.
`write_jsonl` and `load_jsonl` cover the on-disk round trip; both live in
`blocksmith_dfa.sampling`.

### Reference task suite

`blocksmith_dfa.suite` is a catalogue of 21 automata over one nine-token
vocabulary (`FSM_VOCAB`: `0 1 a b ? ACCEPT REJECT <PAD> <EOS>`). A model reads
the string followed by `?` and predicts `ACCEPT` or `REJECT`.

| Family | Tasks | Accepts |
|---|---|---|
| Suffix | `ends_with_1`, `_10`, `_101`, `_1010`, `_1000`, `_1011`, `_10101`, `_10010`, `_100010`, `_1000010` | strings ending in the pattern |
| Reject sink | `no_two_consecutive_ones`, `no_three_zeros`, `no_10110`, `no_10110100`, `no_101101001100` | strings that never contain the trigger |
| Accept sink | `contains_0010` | strings that contain `0010` |
| Counting | `parity`, `mod_3_count_a`, `mod_5_count_a`, `even_a_even_b` | a count divisible by 2, 3, 5; both counts even |
| First and last | `first_equals_last` | strings whose first and last symbols agree |

`TASK_DFAS` maps each name to its `DFA`. `default_manifest(task)` returns the
suite's `TaskManifest`: 50,000 training strings of length 4-32 with a tenth held
out for validation, and 5,000 test strings of length 33-128. The three
long-trigger sinks start training at lengths 9, 12 and 16. Any field can be
overridden by keyword.

`blocksmith_dfa.dataset` writes and reads the datasets:

```python
from pathlib import Path
from blocksmith_dfa import build_task_data, load_train_valid_test, task_dir

root = Path("data/fsm")
build_task_data("ends_with_101", root, seed=1337)
train, valid, test_short, test_long = load_train_valid_test(task_dir(root, "ends_with_101"))
```

```sh
uv run python -m blocksmith_dfa.dataset --task all --output-root data/fsm
```

Each task directory holds `train_metadata.jsonl`, `valid_metadata.jsonl` and
`test_metadata.jsonl` (one record per string: `tokens`, `states`, `label`,
`length`, `task`), the same strings as text in `train.txt`, `valid.txt` and
`test.txt`, the vocabulary, and `manifest.json`. `load_train_valid_test` splits
the test file into test-short (33-64) and test-long (65-128). `vocab.pickle` is
in the tokenizer format of `blocksmith_lm`, so writing it is the one step that
imports the model package.

Generation is deterministic in the seed, and the training pool, the validation
split and the test pool use separate generators. A test pins the output bytes,
so a dataset built by one version can be rebuilt by a later one.

`build_task_data` also takes your own automaton and vocabulary:

```python
from blocksmith_dfa import ends_with_dfa

vocab = {"0": 0, "1": 1, "?": 2}
dfa = ends_with_dfa("110", symbol_to_token_id=vocab)
build_task_data("ends_with_110", root, dfa=dfa, vocab=vocab,
                manifest_overrides={"train_lengths": [3, 16], "test_lengths": [17, 64]})
```

**Scope.** The automaton, the builders and the samplers work with any task and
any vocabulary. The suite is one catalogue that several projects share, so that
their datasets are the same byte for byte. A project with different tasks builds
its own `DFA` objects and passes them in. Training loops, batching and padding
stay with the project.

## Repository Layout

Expected layout:

```text
blocksmith-lm/
  blocksmith_lm/        # Model package: transformer and other language models, training
  blocksmith_dfa/       # Task package: automata, samplers, task suite, datasets
  tests/                # Package tests
  examples/             # Smoke scripts and minimal training examples
  data/                 # Local datasets and tokenized corpora; ignored by Git
  runs/                 # Local training outputs and checkpoints; ignored by Git
  pyproject.toml        # Package metadata and dependencies
  README.md
```

`blocksmith_lm/` and `blocksmith_dfa/` are the two importable package directories. `blocksmith_lm/` contains reusable models, tokenizers, optimizations, checkpointing, and training code. `blocksmith_dfa/` contains the automata, the task suite and dataset generation, and does not depend on the model package.

`tests/` is used for package tests.

`examples/` holds runnable demos (`smoke_train.sh`, `minimal_train.py`).

`data/` is for local corpora, vocabularies, merges, token encodings, and other generated or downloaded inputs. These files can be large and should not be committed.

`runs/` is for local experiment outputs: checkpoints, logs, plots, metrics, and generated samples. These files should also stay out of Git unless a small artifact is intentionally added for documentation.

## Repository Scope

BlocksmithLM is the general-purpose language-model package. Any project-specific experiments, research code, generated datasets, checkpoints, and run artifacts should live in separate repositories or ignored local directories. The reference task suite ships as code only. Its datasets are generated on demand and are not stored here.

Large artifacts such as model checkpoints, tokenized corpora, and training runs are intentionally excluded from the package repository.

## License

BlocksmithLM is licensed under the MIT License. See [LICENSE](LICENSE) for the
complete terms.
