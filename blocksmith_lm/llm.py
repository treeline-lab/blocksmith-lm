import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Callable, NamedTuple

from blocksmith_lm.train_bpe import (
    build_fixed_vocab,
    load_fixed_vocab_json,
    train_bpe,
)
from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.cross_entropy_loss import cross_entropy_loss
from blocksmith_lm.gradient_clipping import gradient_clipping
from blocksmith_lm.learning_rate_scheduler import get_lr_cosine_schedule
from blocksmith_lm.transformer_lm import TransformerLM
from blocksmith_lm.looped_transformer_lm import LoopedTransformerLM
from blocksmith_lm.mlp_lm import MLPLM
from blocksmith_lm.delta_rule_lm import DeltaRuleLM
from blocksmith_lm.lstm_lm import LSTMLM
from blocksmith_lm.adamw import AdamW
from blocksmith_lm.checkpoint import load_checkpoint, save_checkpoint
from blocksmith_lm.data_loading import data_loading
from blocksmith_lm.decode import decode_tokens
from blocksmith_lm.training_plots import loss_to_perplexity, write_training_plots
import numpy as np
import torch
import json

"""llm.py — build vocab, encode tokens, train a TransformerLM, and run inference."""

CLI_DESCRIPTION = (
    "Prepare data, train a language model, or generate text from a checkpoint. "
    "Pass one or more mode flags: --build-vocab, --encode, --train, --inference. "
    "Model: --model plain (stacked layers, default), --model looped (one shared "
    "block applied --loops times), --model mlp (per-position MLP stack, no "
    "attention), --model delta (DeltaNet family), or --model lstm (explicit "
    "LSTMCell stack). Tokenizer: default is BPE (trained merges); "
    "use --fixed-vocab for a user-supplied vocab with no merging."
)

CLI_EXAMPLES = """
examples:
  Show this help:
    python -m blocksmith_lm.llm --help

  --- Quick smoke test (committed sample corpus, small model) ---

  Build vocab, encode, and train on tests/testdata/corpus/microstories.txt:
    python -m blocksmith_lm.llm --demo --build-vocab --encode --train --max-iters 50

  Same corpus with explicit path (no --demo):
    python -m blocksmith_lm.llm --build-vocab --encode --train \\
        -i tests/testdata/corpus/microstories.txt --bpe-size 512 --ctx 64 --layers 2 \\
        --d-model 128 --heads 4 --batch 8 --iters 50 --no-valid

  --- Looped transformer (shared block, repeated depth) ---

  Smoke test with a looped model (--demo disables validation):
    python -m blocksmith_lm.llm --demo --build-vocab --encode --train \\
        --model looped --loops 4 --max-iters 50

  Full corpus; --layers is ignored when --model looped:
    python -m blocksmith_lm.llm --build-vocab --encode --train \\
        -i data/TinyStoriesV2-GPT4-train.txt --model looped --loops 12

  Load a looped run for inference (hyperparameters.json records model_type):
    python -m blocksmith_lm.llm --inference \\
        --ckpt microstories_2026-06-12_091213 --no-chat --prompt "Once upon a time"

  --- MLP language model (no attention) ---

  Smoke test with an MLP model (--heads and --theta are ignored):
    python -m blocksmith_lm.llm --demo --build-vocab --encode --train \\
        --model mlp --layers 2 --max-iters 50

  --- Delta-rule / LSTM (recurrent; --ctx is the training window only) ---

  Smoke test with Gated DeltaNet (--theta and --loops are ignored):
    python -m blocksmith_lm.llm --demo --build-vocab --encode --train \\
        --model delta --gate-mode scalar --layers 2 --max-iters 50

  Smoke test with LSTM (--heads, --theta, --d-ff, and --loops are ignored):
    python -m blocksmith_lm.llm --demo --build-vocab --encode --train \\
        --model lstm --layers 2 --max-iters 50

  --- BPE tokenizer (default): train merges from corpus ---

  Build BPE vocab (pass -i; no default corpus path):
    python -m blocksmith_lm.llm --build-vocab \\
        -i data/TinyStoriesV2-GPT4-train.txt --bpe-size 10000

  Encode corpus with BPE vocab (tokenizer mode read from -v pickle):
    python -m blocksmith_lm.llm --encode \\
        -i data/TinyStoriesV2-GPT4-train.txt

  Full BPE pipeline:
    python -m blocksmith_lm.llm --build-vocab --encode --train \\
        -i data/TinyStoriesV2-GPT4-train.txt

  --- Fixed vocab: no BPE training, no merges ---

  Fixed vocab from JSON mapping (token -> id):
    # my-vocab.json: {"a": 0, "b": 1, "<BOS>": 2, "<EOS>": 3}
    python -m blocksmith_lm.llm --build-vocab --fixed-vocab \\
        --fixed-vocab-json data/my-vocab.json -i data/my-task.txt

  Fixed vocab from ordered token list (ids 0, 1, 2, ...):
    python -m blocksmith_lm.llm --build-vocab --fixed-vocab \\
        --fixed-vocab-tokens '<BOS>' a b '?' '<EOS>' -i data/my-task.txt

  Full fixed-vocab pipeline (--vocab-size defaults to token count):
    python -m blocksmith_lm.llm --build-vocab --encode --train --fixed-vocab \\
        --fixed-vocab-json data/my-vocab.json -i data/my-task.txt \\
        --ctx 64 --layers 2 --d-model 128

  --- Training and inference ---

  Train on token file (--train-data or paths inferred from -i / -t):
    python -m blocksmith_lm.llm --train \\
        --train-data data/TinyStoriesV2-GPT4-train-token-encoding.bin

  Each training run writes to its own folder under runs/, e.g.:
    runs/TinyStoriesV2-GPT4-train_2026-06-03_143052/
      checkpoint.pt              (final)
      checkpoint_iter_1000.pt    (periodic)
      hyperparameters.json       (required for --inference)
      metrics.json
      loss.png                   (loss + perplexity subplots)
      accuracy.png               (token prediction accuracy)

  Generate text (--ckpt = run folder name under runs/; omit for latest run):
    python -m blocksmith_lm.llm --inference \\
        --ckpt TinyStoriesV2-GPT4-train_2026-06-03_170956

    python -m blocksmith_lm.llm --inference \\
        --no-chat --prompt "Once upon a time" --max-new-tokens 128

path inference from -i (when -v / -t omitted):
  foo-train.txt                  -> foo-train-vocab.pickle
  foo-train.txt                  -> foo-train-token-encoding.bin
  foo-train-token-encoding.bin   -> foo-valid-token-encoding.bin (validation)

model notes:
  - --model plain (default): stacked transformer blocks; depth set by --layers.
  - --model looped: one shared TransformerBlock applied --loops times; --layers
    is ignored. Checkpoints and hyperparameters.json store model_type and num_loops.
  - --model mlp: stacked per-position MLP blocks (no attention); depth set by
    --layers. --loops, --heads, and --theta are ignored.
  - --model delta: DeltaRuleLM (DeltaNet / Gated DeltaNet / KDA via --gate-mode).
    Depth by --layers. --ctx is the data/generation window only (no positional
    encoding). --loops and --theta are ignored. Extra knobs: --gate-mode,
    --beta-max, --num-householder, --gate-quantization, --short-conv/--no-short-conv.
  - --model lstm: LSTMLM with explicit LSTMCell stack; depth by --layers.
    --ctx is the data/generation window only. --loops, --heads, --theta, --d-ff,
    and delta-only flags are ignored.
  - Older runs without model_type in hyperparameters.json load as plain.

tokenizer notes:
  - Without --fixed-vocab: BPE is trained/used; --bpe-size controls vocab size.
  - With --fixed-vocab: merges are empty; provide --fixed-vocab-json or
    --fixed-vocab-tokens. Encoding splits left-to-right by longest vocab match
    (e.g. ababaaaa -> a b a b a a a a when a and b are single-character tokens).
  - Existing BPE pickles (no tokenizer_mode field) keep working unchanged.

validation notes:
  - --demo sets --no-valid by default; val_* fields in metrics.json are NaN.
  - Omit --demo and provide --valid-data (or an inferred *-valid*.bin) for val metrics.
"""

END_OF_TEXT = "<|endoftext|>"
CHAT_EXIT_COMMANDS = frozenset({"quit", "exit", "stop", "q", ":q"})
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = "data/TinyStoriesV2-GPT4-train.txt"
# Committed smoke corpus for --demo (not a CLI default; see -i / --demo).
DEMO_CORPUS = REPO_ROOT / "tests" / "testdata" / "corpus" / "microstories.txt"
RUNS_DIR_NAME = "runs"

# Training defaults for model, optimizer, and LR schedule in this CLI.
DEFAULTS: dict[str, int | float | str | bool] = {
    "bpe_size": 10_000,
    "vocab_size": 10_000,
    "context_length": 256,
    "num_layers": 4,
    "model_type": "plain",
    "num_loops": 1,
    "d_model": 512,
    "num_heads": 16,
    "theta": 10_000.0,
    # DeltaRuleLM-only (ignored by plain / looped / mlp / lstm)
    "gate_mode": "none",
    "beta_max": 1.0,
    "num_householder": 1,
    "use_short_conv": True,
    "gate_quantization": "none",
    "batch_size": 32,
    "max_iters": 10_000,
    "lr_max": 3e-4,
    "lr_min": 3e-5,
    "warmup_iters": 1000,
    "cosine_iters": 10_000, # ignored if cosine_iters is not set, max_iters is used so that cosine annealing is used for the entire training process
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "log_every": 100,
    "val_batches": 10,
    "ckpt_every": 1000,
}

# Architectures accepted by --model / build_language_model / load_model.
MODEL_TYPES = ("plain", "looped", "mlp", "delta", "lstm")


def system_memory_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        return None


def load_tokens_auto(
    path: str,
    *,
    dtype: np.dtype = np.uint16,
    max_ram_fraction: float = 0.60,
    max_ram_bytes: int | None = None,
) -> np.ndarray:
    """Load token ids into RAM when safe; otherwise use memmap."""
    path = str(resolve_user_path(path))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Token file not found: {path}\n"
            f"(cwd={Path.cwd()}, repo root={REPO_ROOT})\n"
            "Encode your corpus first, e.g. python -m llm --encode -i <corpus.txt>"
        )

    file_size = os.path.getsize(path)

    if max_ram_bytes is None:
        total_ram = system_memory_bytes()
        if total_ram is not None:
            max_ram_bytes = int(total_ram * max_ram_fraction)

    use_memmap = max_ram_bytes is not None and file_size > max_ram_bytes

    if use_memmap:
        token_ids = np.memmap(path, dtype=dtype, mode="r")
        print(
            f"Loaded tokens as memmap: {path} "
            f"({file_size / 2**30:.2f} GB > RAM budget {max_ram_bytes / 2**30:.2f} GB)"
        )
    else:
        token_ids = np.fromfile(path, dtype=dtype)
        if max_ram_bytes is None:
            print(f"Loaded tokens into RAM: {path} ({file_size / 2**30:.2f} GB)")
        else:
            print(
                f"Loaded tokens into RAM: {path} "
                f"({file_size / 2**30:.2f} GB <= RAM budget {max_ram_bytes / 2**30:.2f} GB)"
            )

    if token_ids.ndim != 1:
        raise ValueError(f"Expected 1D token-id file, got shape {token_ids.shape}")

    return token_ids


def build_language_model(
    model_type: str,
    *,
    vocab_size: int,
    context_length: int,
    num_layers: int,
    num_loops: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype | None,
    gate_mode: str = "none",
    beta_max: float = 1.0,
    num_householder: int = 1,
    use_short_conv: bool = True,
    gate_quantization: str = "none",
) -> torch.nn.Module:
    """Construct a language model from architecture hyperparameters.

    ``context_length`` is required by plain / looped / mlp constructors. For
    ``delta`` and ``lstm`` it is unused by the module itself (order comes from
    the recurrence) but callers still pass it for data windowing / generation.
    """
    if model_type == "plain":
        return TransformerLM(
            vocab_size=vocab_size,
            context_length=context_length,
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            theta=theta,
            device=device,
            dtype=dtype,
        )
    if model_type == "looped":
        return LoopedTransformerLM(
            vocab_size=vocab_size,
            context_length=context_length,
            num_loops=num_loops,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            theta=theta,
            device=device,
            dtype=dtype,
        )
    if model_type == "mlp":
        return MLPLM(
            vocab_size=vocab_size,
            context_length=context_length,
            num_layers=num_layers,
            d_model=d_model,
            d_ff=d_ff,
            device=device,
            dtype=dtype,
        )
    if model_type == "delta":
        return DeltaRuleLM(
            vocab_size=vocab_size,
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            gate_mode=gate_mode,
            beta_max=beta_max,
            num_householder=num_householder,
            use_short_conv=use_short_conv,
            gate_quantization=gate_quantization,
            device=device,
            dtype=dtype,
        )
    if model_type == "lstm":
        return LSTMLM(
            vocab_size=vocab_size,
            num_layers=num_layers,
            d_model=d_model,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"Invalid model type: {model_type}")


def default_d_ff(d_model: int, *, align: int = 64, round_up: bool = False) -> int:
    """FFN width from (8/3)*d_model, aligned to a multiple of align (floor by default)."""
    target = int((8 / 3) * d_model)
    target = max(target, align)
    if round_up:
        return ((target + align - 1) // align) * align
    return (target // align) * align


def resolve_user_path(path: str | Path) -> Path:
    """Resolve relative paths from the repository root; absolute paths unchanged."""
    path = Path(path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def replace_train_with_valid(path: str | Path) -> Path | None:
    """Infer a validation filename by replacing the last 'train' with 'valid'."""
    path = Path(path)
    name = path.name
    idx = name.rfind("train")
    if idx == -1:
        return None
    valid_name = name[:idx] + "valid" + name[idx + len("train") :]
    return path.with_name(valid_name)


def missing_input_help() -> str:
    return (
        "No input corpus given. Pass -i <path/to/corpus.txt>.\n\n"
        "TinyStories (full training): download to\n"
        f"  {DEFAULT_INPUT}\n"
        "See README.md (Local training data).\n\n"
        "Quick smoke test on the committed sample:\n"
        "  python -m blocksmith_lm.llm --demo --build-vocab --encode --train --max-iters 50\n"
        "  # or: -i tests/testdata/corpus/microstories.txt"
    )


def needs_input_chain(args: argparse.Namespace) -> bool:
    """True when -i (or --demo input) is required to infer vocab/tokens/train paths."""
    if args.build_vocab or args.encode:
        return True
    if not args.train:
        return False
    if args.path_sources.get("train_data") == "CLI":
        return False
    if args.path_sources.get("tokens") == "CLI":
        return False
    return True


def apply_demo_settings(args: argparse.Namespace) -> None:
    """Small-model defaults and microstories corpus; only overrides non-CLI options."""
    if not args.demo:
        return

    if args.input is None and args.path_sources.get("input") != "CLI":
        args.input = str(DEMO_CORPUS)
        args.path_sources["input"] = "demo"

    if args._cli_bpe_size is None:
        args.bpe_size = 512
    if args._cli_vocab_size is None:
        args.vocab_size = args.bpe_size
    if args._cli_context_length is None:
        args.context_length = 64
    if args._cli_num_layers is None:
        args.num_layers = 2
    if args._cli_d_model is None:
        args.d_model = 128
    if args._cli_num_heads is None:
        args.num_heads = 4
    if args._cli_batch_size is None:
        args.batch_size = 8
    if args._cli_max_iters is None:
        args.max_iters = 100
    if args._cli_log_every is None:
        args.log_every = 10
    if args._cli_warmup_iters is None:
        args.warmup_iters = 10
    if args._cli_cosine_iters is None:
        args.cosine_iters = args.max_iters
    if not args._cli_no_valid and not args._cli_valid_data:
        args.no_valid = True
        args.path_sources["valid_data"] = "demo (--no-valid)"


def validate_cli_paths(args: argparse.Namespace) -> None:
    """Fail fast with actionable errors when required paths are missing."""
    import sys

    if args.demo and not (args.build_vocab or args.encode or args.train):
        print(
            "Note: --demo only affects --build-vocab, --encode, and --train.",
            file=sys.stderr,
        )

    if needs_input_chain(args):
        if not args.input:
            raise SystemExit(missing_input_help())
        input_path = Path(args.input)
        if not input_path.is_file():
            raise SystemExit(
                f"Input corpus not found: {input_path}\n\n{missing_input_help()}"
            )

    if args.encode and not args.build_vocab:
        if not args.vocab:
            raise SystemExit(
                "No vocab pickle given. Pass -v <path> or run --build-vocab first."
            )
        if not Path(args.vocab).is_file():
            raise SystemExit(f"Vocab pickle not found: {args.vocab}")

    if args.train:
        if not args.train_data:
            raise SystemExit(
                "No training token file. Pass --train-data <tokens.bin>, "
                "or -t / -i to infer token paths."
            )
        # Same invocation: --encode writes args.tokens before --train reads train_data.
        tokens_created_by_encode = (
            args.encode
            and args.tokens is not None
            and Path(args.train_data).resolve() == Path(args.tokens).resolve()
        )
        if not tokens_created_by_encode and not Path(args.train_data).is_file():
            raise SystemExit(f"Training token file not found: {args.train_data}")

    if args.valid_data and not Path(args.valid_data).is_file():
        raise SystemExit(f"Validation token file not found: {args.valid_data}")


def infer_vocab_path(input_file: str | Path) -> str:
    """Infer a vocab/merges pickle path from a text input path."""
    path = Path(input_file)
    if path.suffix == ".pickle":
        return str(path)
    return str(path.with_suffix("").with_name(path.with_suffix("").name + "-vocab.pickle"))


def infer_tokens_path(input_file: str | Path) -> str:
    """Infer a uint16 token-id binary path from a text input path."""
    path = Path(input_file)
    if path.suffix == ".bin":
        return str(path)
    return str(
        path.with_suffix("").with_name(path.with_suffix("").name + "-token-encoding.bin")
    )


def _arg_source(
    cli_value,
    *,
    default=None,
    inferred_label: str | None = None,
) -> str:
    """Describe whether a value came from the CLI, a default, or path inference."""
    if cli_value is not None:
        return "CLI"
    if inferred_label is not None:
        return f"inferred ({inferred_label})"
    if default is not None and cli_value == default:
        return "default"
    return "default"


def print_config(title: str, fields: list[tuple[str, object, str]]) -> None:
    """Print a labeled block of name = value lines with a source tag."""
    print(f"\n=== {title} ===")
    width = max(len(name) for name, _, _ in fields) if fields else 0
    for name, value, source in fields:
        print(f"  {name:<{width}}  = {value!r}  [{source}]")


def print_vocab_config(args: argparse.Namespace) -> None:
    sources = args.path_sources
    fields = [
        ("input", args.input, sources["input"]),
        ("vocab_output", args.vocab, sources["vocab"]),
        ("fixed_vocab", args.fixed_vocab, _arg_source(args._cli_fixed_vocab)),
        ("bpe_size", args.bpe_size, _arg_source(args._cli_bpe_size)),
        ("special_tokens", args.special_tokens, _arg_source(args._cli_special_tokens, default=[END_OF_TEXT])),
        ("repo_root", str(REPO_ROOT), "fixed"),
        ("cwd", str(Path.cwd()), "fixed"),
    ]
    if args.fixed_vocab:
        fields.insert(
            3,
            (
                "fixed_vocab_json",
                args.fixed_vocab_json,
                _arg_source(args._cli_fixed_vocab_json),
            ),
        )
        fields.insert(
            4,
            (
                "fixed_vocab_tokens",
                args.fixed_vocab_tokens,
                _arg_source(args._cli_fixed_vocab_tokens),
            ),
        )
    print_config("Build vocab", fields)


def print_encode_config(args: argparse.Namespace) -> None:
    sources = args.path_sources
    fields = [
        ("input", args.input, sources["input"]),
        ("vocab", args.vocab, sources["vocab"]),
        ("tokens_output", args.tokens, sources["tokens"]),
        ("fixed_vocab", args.fixed_vocab, _arg_source(args._cli_fixed_vocab)),
        ("special_tokens", args.special_tokens, _arg_source(args._cli_special_tokens, default=[END_OF_TEXT])),
        ("procs", args.procs, _arg_source(args._cli_procs, default=os.cpu_count() or 1)),
        ("repo_root", str(REPO_ROOT), "fixed"),
        ("cwd", str(Path.cwd()), "fixed"),
    ]
    if args.fixed_vocab:
        fields.insert(
            4,
            (
                "fixed_vocab_json",
                args.fixed_vocab_json,
                _arg_source(args._cli_fixed_vocab_json),
            ),
        )
        fields.insert(
            5,
            (
                "fixed_vocab_tokens",
                args.fixed_vocab_tokens,
                _arg_source(args._cli_fixed_vocab_tokens),
            ),
        )
    print_config("Encode tokens", fields)


def _d_ff_config_source(args: argparse.Namespace) -> str:
    if args._cli_d_ff is not None:
        return "CLI"
    if getattr(args, "_d_ff_source", None):
        return args._d_ff_source
    return "default"


def _dtype_config_source(args: argparse.Namespace) -> str:
    if args._cli_dtype is not None:
        return "CLI"
    if getattr(args, "_dtype_source", None):
        return args._dtype_source
    return "default"


def print_train_config(
    args: argparse.Namespace,
    *,
    train_token_count: int | None = None,
    valid_token_count: int | None = None,
) -> None:
    sources = args.path_sources

    def num_source(cli_value, default=None):
        return "CLI" if cli_value is not None else "default"

    fields: list[tuple[str, object, str]] = [
        ("train_data", args.train_data, sources["train_data"]),
        ("valid_data", args.valid_data, sources["valid_data"]),
        ("no_valid", args.no_valid, "CLI" if args._cli_no_valid else "default"),
        ("device", args.device, _arg_source(args._cli_device)),
        ("dtype", args.dtype, _dtype_config_source(args)),
        ("seed", args.seed, num_source(args._cli_seed)),
        ("vocab_size", args.vocab_size, num_source(args._cli_vocab_size)),
        ("context_length", args.context_length, num_source(args._cli_context_length)),
        ("num_layers", args.num_layers, num_source(args._cli_num_layers)),
        ("num_loops", args.num_loops, num_source(args._cli_num_loops)),
        ("model_type", args.model_type, num_source(args._cli_model_type)),
        ("d_model", args.d_model, num_source(args._cli_d_model)),
        ("num_heads", args.num_heads, num_source(args._cli_num_heads)),
        ("d_ff", args.d_ff, _d_ff_config_source(args)),
        ("theta", args.theta, num_source(args._cli_theta)),
        ("gate_mode", args.gate_mode, num_source(args._cli_gate_mode)),
        ("beta_max", args.beta_max, num_source(args._cli_beta_max)),
        ("num_householder", args.num_householder, num_source(args._cli_num_householder)),
        ("use_short_conv", args.use_short_conv, num_source(args._cli_use_short_conv)),
        ("gate_quantization", args.gate_quantization, num_source(args._cli_gate_quantization)),
        ("batch_size", args.batch_size, num_source(args._cli_batch_size)),
        ("max_iters", args.max_iters, num_source(args._cli_max_iters)),
        ("lr_max", args.lr_max, num_source(args._cli_lr_max)),
        ("lr_min", args.lr_min, num_source(args._cli_lr_min)),
        ("warmup_iters", args.warmup_iters, num_source(args._cli_warmup_iters)),
        ("cosine_iters", args.cosine_iters, num_source(args._cli_cosine_iters)),
        ("beta1", args.beta1, num_source(args._cli_beta1)),
        ("beta2", args.beta2, num_source(args._cli_beta2)),
        ("eps", args.eps, num_source(args._cli_eps)),
        ("weight_decay", args.weight_decay, num_source(args._cli_weight_decay)),
        ("grad_clip", args.grad_clip, num_source(args._cli_grad_clip)),
        ("log_every", args.log_every, num_source(args._cli_log_every)),
        ("val_batches", args.val_batches, num_source(args._cli_val_batches)),
        ("ckpt_every", args.ckpt_every, num_source(args._cli_ckpt_every)),
        ("runs_dir", getattr(args, "runs_dir", RUNS_DIR_NAME), sources.get("runs_dir", "default")),
        ("run_dir", getattr(args, "run_dir", None), sources.get("run_dir", "pending")),
        ("ckpt_dir", getattr(args, "ckpt_dir", None), sources.get("ckpt_dir", "per-run (set at train start)")),
        ("ckpt", args.ckpt, sources["ckpt"]),
        ("final_ckpt", args.final_ckpt, sources["final_ckpt"]),
        ("resume", args.resume, sources["resume"]),
        ("save_final", args.save_final, "CLI" if args._cli_save_final is not None else "default"),
        ("repo_root", str(REPO_ROOT), "fixed"),
        ("cwd", str(Path.cwd()), "fixed"),
    ]
    if train_token_count is not None:
        fields.append(("train_token_count", train_token_count, "loaded"))
    if valid_token_count is not None:
        fields.append(("valid_token_count", valid_token_count, "loaded"))
    print_config("Train", fields)


def record_cli_overrides(args: argparse.Namespace, argv: list[str] | None = None) -> None:
    """Remember which options appeared on the command line (for config printing)."""
    if argv is None:
        import sys

        argv = sys.argv[1:]

    flags_seen = set()
    for token in argv:
        if token.startswith("-"):
            flags_seen.add(token.split("=")[0])

    def seen(*option_names: str) -> bool:
        return any(name in flags_seen for name in option_names)

    args._cli_bpe_size = args.bpe_size if seen("--bpe-size", "--vocab-build-size") else None
    args._cli_fixed_vocab = args.fixed_vocab if seen("--fixed-vocab") else None
    args._cli_fixed_vocab_json = (
        args.fixed_vocab_json if seen("--fixed-vocab-json") else None
    )
    args._cli_fixed_vocab_tokens = (
        args.fixed_vocab_tokens if seen("--fixed-vocab-tokens") else None
    )
    args._cli_special_tokens = args.special_tokens if seen("--special-tokens") else None
    args._cli_procs = args.procs if seen("--procs", "--num-processes") else None
    args._cli_no_valid = seen("--no-valid")
    args._cli_valid_data = seen("--valid-data")
    args._cli_demo = seen("--demo")
    args._cli_device = args.device if seen("--device") else None
    args._cli_dtype = args.dtype if seen("--dtype") else None
    args._cli_model_type = args.model_type if seen("--model","--model-type") else None
    args._cli_num_loops = args.num_loops if seen("--loops", "--num-loops") else None
    args._cli_seed = args.seed if seen("--seed") else None
    args._cli_vocab_size = args.vocab_size if seen("--vocab-size") else None
    args._cli_context_length = args.context_length if seen("--ctx", "--context-length") else None
    args._cli_num_layers = args.num_layers if seen("--layers", "--num-layers") else None
    args._cli_d_model = args.d_model if seen("--d-model") else None
    args._cli_num_heads = args.num_heads if seen("--heads", "--num-heads") else None
    args._cli_d_ff = args.d_ff if seen("--d-ff") else None
    args._cli_theta = args.theta if seen("--theta") else None
    args._cli_gate_mode = args.gate_mode if seen("--gate-mode") else None
    args._cli_beta_max = args.beta_max if seen("--beta-max") else None
    args._cli_num_householder = args.num_householder if seen("--num-householder") else None
    args._cli_use_short_conv = (
        args.use_short_conv if seen("--short-conv", "--no-short-conv") else None
    )
    args._cli_gate_quantization = (
        args.gate_quantization if seen("--gate-quantization") else None
    )
    args._cli_batch_size = args.batch_size if seen("--batch", "--batch-size") else None
    args._cli_max_iters = args.max_iters if seen("--iters", "--max-iters") else None
    args._cli_lr_max = args.lr_max if seen("--lr-max") else None
    args._cli_lr_min = args.lr_min if seen("--lr-min") else None
    args._cli_warmup_iters = args.warmup_iters if seen("--warmup", "--warmup-iters") else None
    args._cli_cosine_iters = args.cosine_iters if seen("--cosine-iters", "--cosine-cycle-iters") else None
    if args._cli_cosine_iters is None:
        args.cosine_iters = args.max_iters # default to max_iters if cosine_iters is not set so that cosine annealing is used for the entire training process
    args._cli_beta1 = args.beta1 if seen("--beta1") else None
    args._cli_beta2 = args.beta2 if seen("--beta2") else None
    args._cli_eps = args.eps if seen("--eps") else None
    args._cli_weight_decay = args.weight_decay if seen("--wd", "--weight-decay") else None
    args._cli_grad_clip = args.grad_clip if seen("--clip", "--grad-clip") else None
    args._cli_log_every = args.log_every if seen("--log-every", "--log-interval") else None
    args._cli_val_batches = args.val_batches if seen("--val-batches") else None
    args._cli_ckpt_every = args.ckpt_every if seen("--ckpt-every", "--checkpoint-interval") else None
    args._cli_save_final = args.save_final if seen("--save-final", "--no-save-final") else None

    args.path_sources = {
        "input": "CLI" if seen("-i", "--input", "--vocab-input-file", "--tokens-encoding-input-file") else "unset",
        "vocab": "CLI" if seen("-v", "--vocab", "--vocab-output-file", "--tokens-encoding-vocab-file") else "inferred",
        "tokens": "CLI" if seen("-t", "--tokens", "--tokens-encoding-output-file") else "inferred",
        "train_data": "CLI" if seen("--train-data") else "inferred",
        "valid_data": "CLI" if seen("--valid-data") else "inferred",
        "runs_dir": "CLI"
        if seen("--runs-dir", "--run-dir-root", "--ckpt-dir", "--checkpoint-dir")
        else "default",
        "ckpt": "CLI" if seen("--ckpt", "--checkpoint-path") else "inferred",
        "final_ckpt": "CLI" if seen("--final-ckpt", "--final-checkpoint-path") else "inferred",
        "resume": "CLI" if seen("--resume", "--resume-from") else "default",
    }


def train_data_stem(train_data: str | Path) -> str:
    """Short dataset label derived from a train token file path."""
    stem = Path(train_data).stem
    return stem.removesuffix("-token-encoding")


def format_run_dir_name(train_data: str | Path, started_at: datetime) -> str:
    """Build a run folder name from dataset stem and run start time."""
    return f"{train_data_stem(train_data)}_{started_at.strftime('%Y-%m-%d_%H%M%S')}"


def args_to_json_dict(args: argparse.Namespace) -> dict:
    """Convert argparse Namespace to a JSON-serializable dict."""
    payload: dict[str, object] = {}
    for key, value in vars(args).items():
        if key.startswith("_"):
            continue
        if isinstance(value, Path):
            payload[key] = str(value)
        else:
            payload[key] = value
    return payload


def setup_run_directory(args: argparse.Namespace) -> Path:
    """
    Put each training run in its own folder under the runs root.

    New runs: ``{runs_dir}/{dataset_stem}_{YYYY-MM-DD_HHMMSS}/``
    Resume: reuse the folder containing the checkpoint passed to ``--resume``.
    Explicit ``--runs-dir`` on the CLI is treated as the exact run folder.
    """
    if args.resume:
        run_dir = Path(args.resume).resolve().parent
        args.run_dir = str(run_dir)
        args.ckpt_dir = args.run_dir
        args.runs_dir = str(run_dir.parent)
        args.path_sources["run_dir"] = f"resume ({run_dir.name})"
        if args.path_sources["ckpt"] != "CLI":
            args.ckpt = str(run_dir / "checkpoint.pt")
            args.path_sources["ckpt"] = "inferred (run_dir)"
        if args.path_sources["final_ckpt"] != "CLI":
            args.final_ckpt = args.ckpt
            args.path_sources["final_ckpt"] = "inferred (run_dir)"
        return run_dir

    runs_root = Path(args.runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    if args.path_sources["runs_dir"] == "CLI":
        run_dir = runs_root
        args.path_sources["run_dir"] = "CLI (--runs-dir)"
    else:
        started_at = datetime.now()
        run_name = format_run_dir_name(args.train_data, started_at)
        run_dir = runs_root / run_name
        suffix = 2
        while run_dir.exists():
            run_dir = runs_root / f"{run_name}-{suffix}"
            suffix += 1
        args.path_sources["run_dir"] = f"auto ({run_dir.name})"

    run_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir = str(run_dir)
    args.ckpt_dir = args.run_dir

    if args.path_sources["ckpt"] != "CLI":
        args.ckpt = str(run_dir / "checkpoint.pt")
        args.path_sources["ckpt"] = "inferred (run_dir)"
    if args.path_sources["final_ckpt"] != "CLI":
        args.final_ckpt = args.ckpt
        args.path_sources["final_ckpt"] = "inferred (run_dir)"

    return run_dir


def infer_checkpoint_path(train_data: str | Path, runs_dir: str | Path = RUNS_DIR_NAME) -> str:
    """Placeholder final checkpoint path before ``setup_run_directory`` runs."""
    return str(Path(runs_dir) / train_data_stem(train_data) / "checkpoint.pt")


def resolve_fixed_vocab_spec(
    *,
    fixed_vocab_json: str | None,
    fixed_vocab_tokens: list[str] | None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]], dict[str, int], list[str]]:
    """Resolve a user-supplied fixed vocab from JSON file and/or CLI token list."""
    if fixed_vocab_json is not None:
        json_path = str(resolve_user_path(fixed_vocab_json))
        vocab, token_to_id, ordered_tokens = load_fixed_vocab_json(json_path)
        return vocab, [], token_to_id, ordered_tokens

    if fixed_vocab_tokens:
        return build_fixed_vocab(fixed_vocab_tokens)

    raise ValueError(
        "Fixed vocab mode requires --fixed-vocab-json <path> or --fixed-vocab-tokens <token...>"
    )


def build_vocab(
    filename: str,
    vocab_size: int,
    special_tokens: list[str],
    output_file: str | None = None,
    *,
    fixed_vocab: bool = False,
    fixed_vocab_json: str | None = None,
    fixed_vocab_tokens: list[str] | None = None,
) -> None:
    """Train BPE or build a fixed character-level vocab and serialize the pickle."""
    if output_file is None:
        output_file = infer_vocab_path(filename)

    from blocksmith_lm.train_bpe import save_vocab_merges

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    if fixed_vocab:
        vocab, merges, token_to_id, ordered_tokens = resolve_fixed_vocab_spec(
            fixed_vocab_json=fixed_vocab_json,
            fixed_vocab_tokens=fixed_vocab_tokens,
        )
        save_vocab_merges(
            vocab,
            merges,
            output_file,
            tokenizer_mode="fixed",
            fixed_vocab_tokens=ordered_tokens,
            fixed_vocab_map=token_to_id,
        )
        print(f"Saved fixed vocab ({len(ordered_tokens)} tokens): {output_file}")
        return

    vocab, merges = train_bpe(filename, vocab_size, special_tokens)
    save_vocab_merges(vocab, merges, output_file)
    print(f"Saved vocab/merges: {output_file}")


def encode_chunk(args) -> np.ndarray:
    from blocksmith_lm.tokenizer import Tokenizer

    input_file, start, end, vocab_filename, special_tokens = args
    tokenizer = Tokenizer.from_files(vocab_filename, special_tokens)

    with open(input_file, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8")

    chunk_ids = tokenizer.encode(chunk)
    return np.array(chunk_ids, dtype=np.uint16)


def build_token_encoding(
    input_file: str,
    vocab_filename: str,
    tokens_encoding_filename: str,
    special_tokens: list[str],
    num_processes: int = os.cpu_count() or 1,
) -> None:
    """Encode a text file to a flat uint16 token-id binary file."""
    special_tokens_bytes = [token.encode("utf-8") for token in special_tokens]

    with open(input_file, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_bytes)

    jobs = [
        (input_file, start, end, vocab_filename, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    Path(tokens_encoding_filename).parent.mkdir(parents=True, exist_ok=True)
    with open(tokens_encoding_filename, "wb") as encoding_file:
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            for chunk_ids in executor.map(encode_chunk, jobs):
                chunk_ids.tofile(encoding_file)
    print(f"Saved token encoding: {tokens_encoding_filename}")


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """
    Compute byte offsets that split a file into independently processable chunks.

    Interior boundaries are snapped forward to the start of the nearest special token
    so no chunk splits inside a special-token byte sequence.
    """
    for token in split_special_tokens:
        assert isinstance(token, bytes), "Must represent special tokens as bytes"

    desired_num_chunks = max(1, desired_num_chunks)
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if file_size == 0:
        return [0]

    chunk_size = max(1, file_size // desired_num_chunks)
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096
    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = min(chunk_boundaries[bi], file_size)
        file.seek(initial_position)

        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_boundary = False
            for token in split_special_tokens:
                found_at = mini_chunk.find(token)
                if found_at != -1:
                    chunk_boundaries[bi] = initial_position + found_at
                    found_boundary = True
                    break

            if found_boundary:
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def load_training_api():

    return {
        "data_loading": data_loading,
        "cross_entropy_loss": cross_entropy_loss,
        "gradient_clipping": gradient_clipping,
        "get_lr_cosine_schedule": get_lr_cosine_schedule,
        "TransformerLM": TransformerLM,
        "AdamW": AdamW,
        "save_checkpoint": save_checkpoint,
        "load_checkpoint": load_checkpoint,
    }


def load_memmap_tokens(path: str) -> np.memmap:
    """Memory-efficiently load a flat uint16 token-id file."""
    path = str(resolve_user_path(path))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Token file not found: {path}\n"
            f"(cwd={Path.cwd()}, repo root={REPO_ROOT})\n"
            "Encode your corpus first, e.g. python -m blocksmith_lm.llm --encode -i <corpus.txt>"
        )
    token_ids = np.memmap(path, dtype=np.uint16, mode="r")
    if token_ids.ndim != 1:
        raise ValueError(f"Expected 1D token-id file, got shape {token_ids.shape}")
    return token_ids


def checkpoint_path_for_iteration(args: argparse.Namespace, iteration: int) -> str:
    """Choose where periodic checkpoints should be written."""
    if args.ckpt_dir:
        Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
        return str(Path(args.ckpt_dir) / f"checkpoint_iter_{iteration}.pt")

    ckpt = Path(args.ckpt)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    return str(ckpt.with_name(f"{ckpt.stem}_iter_{iteration}{ckpt.suffix or '.pt'}"))


def set_optimizer_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def batch_token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fraction of next-token predictions that match the target."""
    predictions = logits.argmax(dim=-1)
    return float((predictions == targets).float().mean().item())


def evaluate(
    model: torch.nn.Module,
    valid_tokens: np.memmap,
    args: argparse.Namespace,
    api: dict,
) -> tuple[float, float]:
    """Estimate validation loss and token accuracy over random batches."""
    model.eval()
    losses: list[float] = []
    accuracies: list[float] = []
    with torch.inference_mode():
        for _ in range(args.val_batches):
            x, y = api["data_loading"](
                valid_tokens, args.batch_size, args.context_length, args.device
            )
            logits = model(x)
            loss = api["cross_entropy_loss"](logits, y)
            losses.append(float(loss.item()))
            accuracies.append(batch_token_accuracy(logits, y))
    model.train()
    if not losses:
        return float("nan"), float("nan")
    return float(np.mean(losses)), float(np.mean(accuracies))

class LoadedModel(NamedTuple):
    model: torch.nn.Module
    tokenizer: Tokenizer
    hyperparameters: dict
    iteration: int
    run_dir: Path
    checkpoint_path: Path


def inference_runs_root(runs_dir: str | Path) -> Path:
    """
    Top-level directory whose immediate children are training run folders.

    If ``runs_dir`` already points at a single run (contains hyperparameters.json),
    use its parent so sibling runs remain visible.
    """
    path = resolve_user_path(runs_dir)
    if (path / "hyperparameters.json").exists():
        return path.parent
    return path


def list_run_directories(runs_root: Path) -> list[Path]:
    """Immediate subdirectories of ``runs_root`` that represent training runs."""
    if not runs_root.is_dir():
        return []
    return sorted(p for p in runs_root.iterdir() if p.is_dir())


def latest_run_directory(runs_root: Path) -> Path:
    """Return the run folder under ``runs_root`` with the most recent modification time."""
    runs = list_run_directories(runs_root)
    if not runs:
        raise FileNotFoundError(
            f"No run folders found under {runs_root}. "
            "Train a model first or pass --ckpt <run-folder-name>."
        )
    return max(runs, key=lambda p: p.stat().st_mtime)


def resolve_inference_run_dir(
    run_name: str | None,
    *,
    runs_root: Path,
) -> Path:
    """
    Resolve which ``runs/<run-folder>/`` to use for inference.

    ``run_name`` is the folder name (or path) under ``runs_root``. When omitted,
    use the most recently modified run folder.
    """
    if run_name is None or not str(run_name).strip():
        run_dir = latest_run_directory(runs_root)
        print(f"No run folder specified; using most recent: {run_dir.name}")
        return run_dir

    raw = str(run_name).strip()
    direct = resolve_user_path(raw)

    if direct.is_file() and direct.suffix == ".pt":
        run_dir = direct.parent
        if not (run_dir / "hyperparameters.json").exists():
            raise FileNotFoundError(f"Missing hyperparameters.json in {run_dir}")
        return run_dir

    if direct.is_dir():
        if not (direct / "hyperparameters.json").exists():
            raise FileNotFoundError(f"Missing hyperparameters.json in {direct}")
        return direct

    folder_name = Path(raw).name
    candidate = runs_root / folder_name
    if candidate.is_dir():
        if not (candidate / "hyperparameters.json").exists():
            raise FileNotFoundError(f"Missing hyperparameters.json in {candidate}")
        return candidate

    raise FileNotFoundError(
        f"Run folder {run_name!r} not found under {runs_root}. "
        "Pass the folder name created under runs/ (e.g. Dataset_2026-06-03_170956)."
    )


def _checkpoint_iteration(path: Path) -> int:
    """Return the training iteration encoded in a checkpoint filename, or -1."""
    match = re.search(r"(\d+)\s*$", path.stem)
    return int(match.group(1)) if match else -1


def checkpoint_from_run_dir(run_dir: Path) -> Path:
    """Pick checkpoint.pt, or the highest-iteration checkpoint*.pt, in a run folder."""
    final_ckpt = run_dir / "checkpoint.pt"
    if final_ckpt.exists():
        return final_ckpt
    candidates = list(run_dir.glob("checkpoint*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint .pt file found in run directory: {run_dir}")
    return max(candidates, key=_checkpoint_iteration)


def resolve_inference_run_and_checkpoint(
    run_name: str | None,
    *,
    runs_root: Path,
) -> tuple[Path, Path]:
    """Resolve (run_dir, checkpoint_path) for inference from a run folder name."""
    run_dir = resolve_inference_run_dir(run_name, runs_root=runs_root)
    ckpt_path = checkpoint_from_run_dir(run_dir)
    return run_dir, ckpt_path


def load_model(
    run_name: str | None = None,
    *,
    runs_root: Path | None = None,
    device: str | None = None,
    dtype: str | None = None,
) -> LoadedModel:
    """
    Load a trained language model from a run folder under ``runs_root``.

    ``run_name`` is the subdirectory name under runs/ (e.g. Dataset_2026-06-03_170956).
    When omitted, the most recently updated run folder is used. hyperparameters.json,
    checkpoint.pt, and vocab paths all come from that folder.
    """
    if runs_root is None:
        runs_root = REPO_ROOT / RUNS_DIR_NAME
    run_dir, ckpt_path = resolve_inference_run_and_checkpoint(run_name, runs_root=runs_root)
    hyperparameters_path = run_dir / "hyperparameters.json"
    if not hyperparameters_path.exists():
        raise FileNotFoundError(f"Missing hyperparameters.json in {run_dir}")

    with open(hyperparameters_path) as f:
        hyperparameters = json.load(f)

    resolved_device = torch.device(device or hyperparameters.get("device", "cpu"))
    dtype_name = dtype if dtype is not None else hyperparameters.get("dtype")
    resolved_dtype = getattr(torch, dtype_name) if dtype_name else None

    d_ff = hyperparameters.get("d_ff")
    if d_ff is None:
        d_ff = default_d_ff(hyperparameters["d_model"])

    model_type = hyperparameters.get("model_type", DEFAULTS["model_type"])
    num_loops = hyperparameters.get("num_loops", DEFAULTS["num_loops"])

    model = build_language_model(
        model_type,
        vocab_size=hyperparameters["vocab_size"],
        context_length=hyperparameters["context_length"],
        num_layers=hyperparameters.get("num_layers", DEFAULTS["num_layers"]),
        num_loops=num_loops,
        d_model=hyperparameters["d_model"],
        num_heads=hyperparameters.get("num_heads", DEFAULTS["num_heads"]),
        d_ff=d_ff,
        theta=hyperparameters.get("theta", DEFAULTS["theta"]),
        device=resolved_device,
        dtype=resolved_dtype,
        gate_mode=hyperparameters.get("gate_mode", DEFAULTS["gate_mode"]),
        beta_max=hyperparameters.get("beta_max", DEFAULTS["beta_max"]),
        num_householder=hyperparameters.get("num_householder", DEFAULTS["num_householder"]),
        use_short_conv=hyperparameters.get("use_short_conv", DEFAULTS["use_short_conv"]),
        gate_quantization=hyperparameters.get(
            "gate_quantization", DEFAULTS["gate_quantization"]
        ),
    )
    optimizer = AdamW(
        model.parameters(),
        lr=hyperparameters["lr_max"],
        betas=(hyperparameters["beta1"], hyperparameters["beta2"]),
        eps=hyperparameters["eps"],
        weight_decay=hyperparameters["weight_decay"],
    )
    iteration = load_checkpoint(ckpt_path, model, optimizer)
    model.to(resolved_device)
    model.eval()

    vocab_path = hyperparameters.get("vocab")
    if vocab_path is None:
        train_data = hyperparameters.get("train_data")
        if train_data is None:
            raise ValueError(
                "hyperparameters.json must include 'vocab' or 'train_data' to load the tokenizer"
            )
        vocab_path = infer_vocab_path(train_data)
    vocab_path = str(resolve_user_path(vocab_path))
    special_tokens = hyperparameters.get("special_tokens", [END_OF_TEXT])
    tokenizer = Tokenizer.from_files(vocab_path, special_tokens)

    print(f"Loaded checkpoint from {ckpt_path} (iteration {iteration})")
    print(f"Loaded tokenizer from {vocab_path}")

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        hyperparameters=hyperparameters,
        iteration=iteration,
        run_dir=run_dir,
        checkpoint_path=ckpt_path,
    )


def generate_completion(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    context_length: int,
    device: torch.device,
) -> str:
    """Autoregressively extend ``prompt`` and return only the newly generated text."""
    token_ids = tokenizer.encode(prompt)
    prompt_len = len(token_ids)
    end_of_text_id = tokenizer.encode(END_OF_TEXT)[0]

    for _ in range(max_new_tokens):
        window = token_ids
        if len(window) >= context_length:
            window = window[-(context_length - 1) :]
        next_id = decode_tokens(window, model, device=device)
        if next_id == end_of_text_id:
            break
        token_ids.append(next_id)

    return tokenizer.decode(token_ids[prompt_len:]).strip()


def print_inference_setup(loaded: LoadedModel, *, max_new_tokens: int) -> None:
    print("\n=== Inference ===")
    print(f"  run_dir        = {loaded.run_dir!r}")
    print(f"  checkpoint     = {loaded.checkpoint_path!r}")
    print(f"  iteration      = {loaded.iteration}")
    print(f"  max_new_tokens = {max_new_tokens}")


def run_inference_chat(
    loaded: LoadedModel,
    *,
    max_new_tokens: int,
) -> None:
    """Interactive CLI chat: load once, then prompt repeatedly until the user exits."""
    model = loaded.model
    tokenizer = loaded.tokenizer
    context_length = loaded.hyperparameters["context_length"]
    device = next(model.parameters()).device

    print("\nHi! Ask me anything.")
    print("Type quit, stop, or exit when you are done.\n")

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in CHAT_EXIT_COMMANDS:
            print("Bye!")
            break

        response = generate_completion(
            model,
            tokenizer,
            user_input,
            max_new_tokens=max_new_tokens,
            context_length=context_length,
            device=device,
        )
        if response:
            print(response)
        else:
            print("(no response)")
        print()


def inference(args: argparse.Namespace) -> None:
    """Load a checkpoint and either run an interactive chat or a one-shot generation."""
    runs_root = inference_runs_root(args.runs_dir)
    run_name = args.ckpt if args.path_sources.get("ckpt") == "CLI" else None
    loaded = load_model(
        run_name,
        runs_root=runs_root,
        device=args.device,
        dtype=args.dtype,
    )

    print_inference_setup(loaded, max_new_tokens=args.max_new_tokens)

    if args.no_chat:
        print(f"  prompt         = {args.prompt!r}")
        device = next(loaded.model.parameters()).device
        generated = generate_completion(
            loaded.model,
            loaded.tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            context_length=loaded.hyperparameters["context_length"],
            device=device,
        )
        print(f"\n--- Generated text ---\n{generated}\n")
        return

    run_inference_chat(loaded, max_new_tokens=args.max_new_tokens)


def train_model(
    model: torch.nn.Module,
    train_tokens,
    *,
    max_iters: int,
    batch_size: int,
    context_length: int,
    device: str | torch.device = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
    lr_max: float = 1e-3,
    lr_min: float = 1e-4,
    warmup_iters: int = 0,
    cosine_iters: int | None = None,
    grad_clip: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    start_iteration: int = 0,
    log_every: int = 1,
    on_log: Callable[[int, float, float, float], None] | None = None,
    ckpt_every: int = 0,
    on_checkpoint: Callable[[int, torch.nn.Module, torch.optim.Optimizer], None] | None = None,
) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    """Run the core training loop programmatically (no argparse, no file I/O).

    Steps ``model`` for ``max_iters`` iterations of AdamW with a cosine learning-rate
    schedule and optional gradient clipping, sampling batches from the flat token
    array ``train_tokens``. All side effects are delegated to optional callbacks so
    this stays usable as a library entry point:

      - ``on_log(iteration, train_loss, train_accuracy, lr)`` is called on iteration 1
        and every ``log_every`` iterations.
      - ``on_checkpoint(iteration, model, optimizer)`` is called every ``ckpt_every``
        iterations when ``ckpt_every > 0``.

    If ``optimizer`` is None an :class:`AdamW` is created from ``lr_max``/``betas``/
    ``eps``/``weight_decay``; ``cosine_iters`` defaults to ``max_iters``. Returns
    ``(model, optimizer)``.
    """
    api = load_training_api()
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if cosine_iters is None:
        cosine_iters = max_iters
    if optimizer is None:
        optimizer = api["AdamW"](
            model.parameters(),
            lr=lr_max,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    model.train()
    for iteration in range(start_iteration + 1, max_iters + 1):
        lr = api["get_lr_cosine_schedule"](
            iteration, lr_max, lr_min, warmup_iters, cosine_iters
        )
        set_optimizer_lr(optimizer, lr)

        x, y = api["data_loading"](train_tokens, batch_size, context_length, str(device))
        optimizer.zero_grad()
        logits = model(x)
        loss = api["cross_entropy_loss"](logits, y)
        loss.backward()
        if grad_clip > 0:
            api["gradient_clipping"](model.parameters(), grad_clip)
        optimizer.step()

        if on_log is not None and (iteration == 1 or iteration % log_every == 0):
            on_log(iteration, float(loss.item()), batch_token_accuracy(logits, y), lr)

        if on_checkpoint is not None and ckpt_every > 0 and iteration % ckpt_every == 0:
            on_checkpoint(iteration, model, optimizer)

    return model, optimizer


def train(args: argparse.Namespace) -> None:
    """Run the training loop for the selected --model architecture."""
    run_dir = setup_run_directory(args)
    metrics_path = run_dir / "metrics.json"
    hyperparameters_path = run_dir / "hyperparameters.json"

    with open(hyperparameters_path, "w") as f:
        json.dump(args_to_json_dict(args), f, indent=2)

    metrics: dict[str, list] = {
        "iteration": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "train_perplexity": [],
        "val_perplexity": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    def log_metrics(
        iteration: int,
        train_loss: float,
        train_accuracy: float,
        val_loss: float | None = None,
        val_accuracy: float | None = None,
        lr: float | None = None,
    ) -> None:
        metrics["iteration"].append(iteration)
        metrics["lr"].append(lr)
        metrics["train_loss"].append(train_loss)
        metrics["train_perplexity"].append(loss_to_perplexity(train_loss))
        metrics["train_accuracy"].append(train_accuracy)
        if val_loss is not None:
            metrics["val_loss"].append(val_loss)
            metrics["val_perplexity"].append(loss_to_perplexity(val_loss))
        else:
            metrics["val_loss"].append(float("nan"))
            metrics["val_perplexity"].append(float("nan"))
        if val_accuracy is not None:
            metrics["val_accuracy"].append(val_accuracy)
        else:
            metrics["val_accuracy"].append(float("nan"))
        if val_loss is not None and val_accuracy is not None:
            print(
                f"iter={iteration} lr={lr:.6g} train_loss={train_loss:.4f} "
                f"train_ppl={loss_to_perplexity(train_loss):.2f} train_acc={train_accuracy:.4f} "
                f"val_loss={val_loss:.4f} val_ppl={loss_to_perplexity(val_loss):.2f} "
                f"val_acc={val_accuracy:.4f}"
            )
        else:
            print(
                f"iter={iteration} lr={lr:.6g} train_loss={train_loss:.4f} "
                f"train_ppl={loss_to_perplexity(train_loss):.2f} train_acc={train_accuracy:.4f}"
            )
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        write_training_plots(
            metrics,
            metrics_path,
            hyperparameters_path,
            announce=(iteration == 1),
        )

    api = load_training_api()
    print(f"Run directory: {run_dir.resolve()}")
    print(f"Metrics: {metrics_path.resolve()}")
    print(f"Plots:   {metrics_path.with_name('loss.png').resolve()}")
    print(f"         {metrics_path.with_name('accuracy.png').resolve()}")

    train_tokens = load_tokens_auto(args.train_data)
    valid_tokens = load_tokens_auto(args.valid_data) if args.valid_data and not args.no_valid else None

    if len(train_tokens) <= args.context_length:
        raise ValueError(
            f"train_data must contain more than context_length={args.context_length} tokens"
        )
    if valid_tokens is not None and len(valid_tokens) <= args.context_length:
        raise ValueError(
            f"valid_data must contain more than context_length={args.context_length} tokens"
        )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    dtype = getattr(torch, args.dtype) if args.dtype else None
    device = torch.device(args.device)

    model = build_language_model(
        args.model_type,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        num_loops=args.num_loops,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        theta=args.theta,
        device=device,
        dtype=dtype,
        gate_mode=args.gate_mode,
        beta_max=args.beta_max,
        num_householder=args.num_householder,
        use_short_conv=args.use_short_conv,
        gate_quantization=args.gate_quantization,
    )
    model.train()

    optimizer = api["AdamW"](
        model.parameters(),
        lr=args.lr_max,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    start_iteration = 0
    if args.resume:
        start_iteration = api["load_checkpoint"](args.resume, model, optimizer)
        print(f"Resumed from {args.resume} at iteration {start_iteration}")

    def _on_log(iteration, train_loss, train_accuracy, lr):
        if valid_tokens is not None and args.val_batches > 0:
            val_loss, val_accuracy = evaluate(model, valid_tokens, args, api)
            log_metrics(iteration, train_loss, train_accuracy, val_loss, val_accuracy, lr)
        else:
            log_metrics(iteration, train_loss, train_accuracy, lr=lr)

    def _on_checkpoint(iteration, ckpt_model, ckpt_optimizer):
        out_path = checkpoint_path_for_iteration(args, iteration)
        api["save_checkpoint"](ckpt_model, ckpt_optimizer, iteration, out_path)
        print(f"Saved checkpoint: {out_path}")

    train_model(
        model,
        train_tokens,
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        context_length=args.context_length,
        device=args.device,
        optimizer=optimizer,
        lr_max=args.lr_max,
        lr_min=args.lr_min,
        warmup_iters=args.warmup_iters,
        cosine_iters=args.cosine_iters,
        grad_clip=args.grad_clip,
        start_iteration=start_iteration,
        log_every=args.log_every,
        on_log=_on_log,
        ckpt_every=args.ckpt_every,
        on_checkpoint=_on_checkpoint,
    )

    if args.save_final:
        final_path = args.final_ckpt or args.ckpt
        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        api["save_checkpoint"](model, optimizer, args.max_iters, final_path)
        print(f"Saved final checkpoint: {final_path}")

    if metrics["iteration"]:
        write_training_plots(
            metrics,
            metrics_path,
            hyperparameters_path,
            announce=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=CLI_DESCRIPTION,
        epilog=CLI_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    modes = parser.add_argument_group("modes (pick at least one)")
    modes.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Smoke-run defaults: tests/testdata/corpus/microstories.txt, small model, "
            "--no-valid. Only overrides options not set on the CLI. "
            "Use with --build-vocab, --encode, and/or --train."
        ),
    )
    modes.add_argument(
        "--build-vocab",
        "--vocab-build",
        action="store_true",
        dest="build_vocab",
        help=(
            "Write a vocab pickle to -v. Default: train BPE from -i (--bpe-size). "
            "With --fixed-vocab: save a user-supplied vocab with no merges."
        ),
    )
    modes.add_argument(
        "--encode",
        "--token-encoding",
        action="store_true",
        dest="encode",
        help=(
            "Encode raw text from -i to a uint16 token-id .bin (-t) using the "
            "vocab pickle at -v (BPE or fixed, depending on how -v was built)."
        ),
    )
    modes.add_argument(
        "--train",
        action="store_true",
        help=(
            "Train on --train-data (--model plain, looped, mlp, delta, or lstm); "
            "writes a run under --runs-dir."
        ),
    )
    modes.add_argument(
        "--inference",
        action="store_true",
        help="Load a checkpoint and chat in the terminal (see --ckpt).",
    )

    inference = parser.add_argument_group("inference (with --inference)")
    inference.add_argument(
        "--no-chat",
        action="store_true",
        help="Generate once from --prompt instead of starting an interactive chat.",
    )
    inference.add_argument(
        "--prompt",
        default="Once upon a time",
        help="Starting text for --no-chat one-shot generation (default: %(default)r).",
    )
    inference.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        dest="max_new_tokens",
        help="Number of tokens to sample after the prompt (default: %(default)s).",
    )

    paths = parser.add_argument_group("paths (inferred from -i when omitted)")
    paths.add_argument(
        "-i",
        "--input",
        "--vocab-input-file",
        "--tokens-encoding-input-file",
        default=None,
        help=(
            "Corpus .txt or token .bin used to infer related paths. "
            "Required for --build-vocab and --encode; required for --train unless "
            "--train-data or -t is given. Typical full corpus: "
            f"{DEFAULT_INPUT}. Use --demo for the committed microstories sample."
        ),
    )
    paths.add_argument(
        "-v",
        "--vocab",
        "--vocab-output-file",
        "--tokens-encoding-vocab-file",
        default=None,
        help=(
            "Vocab pickle for --build-vocab (output) and --encode (input). "
            "Contains vocab + merges for BPE, or a fixed vocab spec when built "
            "with --fixed-vocab."
        ),
    )
    paths.add_argument(
        "-t",
        "--tokens",
        "--tokens-encoding-output-file",
        default=None,
        help="uint16 token-id binary from --encode; default train data for --train.",
    )
    paths.add_argument(
        "--train-data",
        default=None,
        help="Training token file for --train. Inferred from -i / -t when omitted.",
    )
    paths.add_argument(
        "--valid-data",
        default=None,
        help="Validation token file for --train. Inferred from --train-data when omitted.",
    )
    paths.add_argument(
        "--no-valid",
        action="store_true",
        help="Train without validation even if an inferred valid file exists.",
    )

    data_prep = parser.add_argument_group(
        "data preparation (--build-vocab, --encode)",
        "BPE (default) or fixed vocab (--fixed-vocab). Fixed mode skips merge "
        "training and requires --fixed-vocab-json and/or --fixed-vocab-tokens.",
    )
    data_prep.add_argument(
        "--bpe-size",
        "--vocab-build-size",
        type=int,
        default=DEFAULTS["bpe_size"],
        help=(
            "Target BPE vocabulary size for --build-vocab without --fixed-vocab "
            "(default: %(default)s). Ignored when --fixed-vocab is set."
        ),
    )
    data_prep.add_argument(
        "--fixed-vocab",
        action="store_true",
        help=(
            "Use a user-supplied fixed vocabulary instead of training BPE. "
            "No merge rules are created or applied. Requires --fixed-vocab-json "
            "and/or --fixed-vocab-tokens. Encoding scans left-to-right and "
            "matches the longest vocab token at each position."
        ),
    )
    data_prep.add_argument(
        "--fixed-vocab-json",
        default=None,
        help=(
            "JSON file for --fixed-vocab. Object with explicit IDs, e.g. "
            '{\"a\": 0, \"b\": 1, \"<BOS>\": 2}, or array with sequential IDs, '
            'e.g. [\"<BOS>\", \"a\", \"b\"].'
        ),
    )
    data_prep.add_argument(
        "--fixed-vocab-tokens",
        nargs="+",
        default=None,
        help=(
            "Ordered token strings for --fixed-vocab; assigned IDs 0, 1, 2, .... "
            "Alternative to --fixed-vocab-json."
        ),
    )
    data_prep.add_argument(
        "--special-tokens",
        nargs="+",
        default=[END_OF_TEXT],
        help=(
            "Atomic tokens for BPE training/encoding (default: %(default)s). "
            "Not used for --fixed-vocab; include those strings in the fixed vocab "
            "spec instead."
        ),
    )
    data_prep.add_argument(
        "--procs",
        "--num-processes",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes for parallel --encode (default: CPU count).",
    )

    runtime = parser.add_argument_group("runtime (--train, --inference)")
    runtime.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
        help="Torch device for training or inference (default: auto-detect).",
    )
    runtime.add_argument(
        "--dtype",
        default=None,
        choices=[None, "float32", "float16", "bfloat16"],
        help="Model dtype; if omitted, derived from --device (cuda/cpu: float32, mps: bfloat16 or float16).",
    )
    runtime.add_argument("--seed", type=int, default=1337, help="RNG seed for --train.")

    model = parser.add_argument_group("model (--train; loaded from hyperparameters.json for --inference)")
    model.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULTS["vocab_size"],
        help=(
            "Embedding / output vocabulary size for --train (default: %(default)s). "
            "With --fixed-vocab and no explicit override, derived from the number "
            "of tokens in --fixed-vocab-json or --fixed-vocab-tokens."
        ),
    )
    model.add_argument(
        "--ctx",
        "--context-length",
        type=int,
        default=DEFAULTS["context_length"],
        dest="context_length",
        help=(
            "Training/generation window length (default: %(default)s). "
            "Also the positional embedding size for plain/looped/mlp; for delta/lstm "
            "it is only a data window (no positional encoding)."
        ),
    )
    model.add_argument(
        "--model",
        "--model-type",
        default=DEFAULTS["model_type"],
        dest="model_type",
        choices=list(MODEL_TYPES),
        help=(
            "Architecture: stacked transformer (plain), shared block looped (looped), "
            "per-position MLP without attention (mlp), DeltaNet family (delta), or "
            "explicit LSTMCell stack (lstm)."
        ),
    )
    model.add_argument(
        "--loops",
        "--num-loops",
        type=int,
        default=DEFAULTS["num_loops"],
        dest="num_loops",
        help=(
            "Loop count for looped model (default: %(default)s). "
            "Ignored for plain, mlp, delta, and lstm."
        ),
    )
    model.add_argument(
        "--layers",
        "--num-layers",
        type=int,
        default=DEFAULTS["num_layers"],
        dest="num_layers",
        help=(
            "Stack depth for plain, mlp, delta, and lstm (default: %(default)s). "
            "Ignored for looped."
        ),
    )
    model.add_argument("--d-model", type=int, default=DEFAULTS["d_model"])
    model.add_argument(
        "--heads",
        "--num-heads",
        type=int,
        default=DEFAULTS["num_heads"],
        dest="num_heads",
        help="Attention/delta heads for plain, looped, and delta. Ignored for mlp and lstm.",
    )
    model.add_argument(
        "--d-ff",
        type=int,
        default=None,
        help=(
            "FFN width for plain, looped, mlp, and delta; default None uses "
            "floor((8/3)*d_model) aligned down to a multiple of 64. Ignored for lstm."
        ),
    )
    model.add_argument(
        "--theta",
        type=float,
        default=DEFAULTS["theta"],
        help="RoPE base frequency for plain and looped models. Ignored for mlp, delta, and lstm.",
    )
    model.add_argument(
        "--gate-mode",
        default=DEFAULTS["gate_mode"],
        choices=["none", "scalar", "channel"],
        help=(
            "Delta-rule decay gate: none=DeltaNet, scalar=Gated DeltaNet, channel=KDA "
            "(default: %(default)s). Ignored unless --model delta."
        ),
    )
    model.add_argument(
        "--beta-max",
        type=float,
        default=DEFAULTS["beta_max"],
        help=(
            "Delta-rule beta upper bound; 2.0 enables the negative-eigenvalue regime "
            "(default: %(default)s). Ignored unless --model delta."
        ),
    )
    model.add_argument(
        "--num-householder",
        type=int,
        default=DEFAULTS["num_householder"],
        help=(
            "Delta updates per token; >1 is DeltaProduct (default: %(default)s). "
            "Ignored unless --model delta."
        ),
    )
    model.add_argument(
        "--short-conv",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS["use_short_conv"],
        dest="use_short_conv",
        help=(
            "Depthwise causal short conv on q/k/v for --model delta "
            "(default: %(default)s). Ignored unless --model delta."
        ),
    )
    model.add_argument(
        "--gate-quantization",
        default=DEFAULTS["gate_quantization"],
        choices=["none", "bfloat16"],
        help=(
            "Round delta-rule gate sigmoids through bf16 so saturated gates are "
            "reachable in training (default: %(default)s). Ignored unless --model delta."
        ),
    )

    optim = parser.add_argument_group("optimizer and schedule (--train)")
    optim.add_argument("--batch", "--batch-size", type=int, default=DEFAULTS["batch_size"], dest="batch_size")
    optim.add_argument("--iters", "--max-iters", type=int, default=DEFAULTS["max_iters"], dest="max_iters")
    optim.add_argument("--lr-max", type=float, default=DEFAULTS["lr_max"])
    optim.add_argument("--lr-min", type=float, default=DEFAULTS["lr_min"])
    optim.add_argument("--warmup", "--warmup-iters", type=int, default=DEFAULTS["warmup_iters"], dest="warmup_iters")
    optim.add_argument("--cosine-iters", "--cosine-cycle-iters", type=int, default=DEFAULTS["cosine_iters"])
    optim.add_argument("--beta1", type=float, default=DEFAULTS["beta1"])
    optim.add_argument("--beta2", type=float, default=DEFAULTS["beta2"])
    optim.add_argument("--eps", type=float, default=DEFAULTS["eps"])
    optim.add_argument("--wd", "--weight-decay", type=float, default=DEFAULTS["weight_decay"], dest="weight_decay")
    optim.add_argument("--clip", "--grad-clip", type=float, default=DEFAULTS["grad_clip"], dest="grad_clip")

    checkpoints = parser.add_argument_group("checkpoints")
    checkpoints.add_argument("--log-every", "--log-interval", type=int, default=DEFAULTS["log_every"])
    checkpoints.add_argument("--val-batches", type=int, default=DEFAULTS["val_batches"])
    checkpoints.add_argument("--ckpt-every", "--checkpoint-interval", type=int, default=DEFAULTS["ckpt_every"])
    checkpoints.add_argument(
        "--runs-dir",
        "--run-dir-root",
        "--ckpt-dir",
        "--checkpoint-dir",
        default=RUNS_DIR_NAME,
        dest="runs_dir",
        help=(
            f"Top-level directory for training runs (default: {RUNS_DIR_NAME}/). "
            "Each new run creates a timestamped subfolder unless this path is "
            "passed explicitly on the CLI, in which case it is used as the run folder."
        ),
    )
    checkpoints.add_argument(
        "--ckpt",
        "--checkpoint-path",
        default=None,
        help=(
            "For --inference: run folder name under --runs-dir (e.g. Dataset_2026-06-03_170956); "
            "omit to use the most recently updated run. "
            "For --train: output checkpoint path (inferred from train data when omitted)."
        ),
    )
    checkpoints.add_argument("--final-ckpt", "--final-checkpoint-path", default=None)
    checkpoints.add_argument(
        "--resume",
        "--resume-from",
        default=None,
        help="Resume --train from an existing checkpoint path.",
    )
    checkpoints.add_argument(
        "--save-final",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write a final checkpoint.pt at the end of --train.",
    )

    args = parser.parse_args()
    record_cli_overrides(args)
    apply_demo_settings(args)
    resolve_inferred_paths(args)
    validate_cli_paths(args)
    resolve_derived_defaults(args)
    return args


def resolve_device_dtype_default(args: argparse.Namespace) -> None:
    """Pick a training dtype from --device when --dtype was not passed on the CLI."""
    if args._cli_dtype is not None:
        return

    device = args.device
    if device.startswith("cuda"):
        args.dtype = "float32"
        args._dtype_source = "derived (cuda default)"
    elif device == "mps" or device.startswith("mps"):
        if hasattr(torch.backends.mps, "is_bf16_supported") and torch.backends.mps.is_bf16_supported():
            args.dtype = "bfloat16"
            args._dtype_source = "derived (mps bf16 supported)"
        elif hasattr(torch.backends.mps, "is_macos_or_newer") and torch.backends.mps.is_macos_or_newer(14, 0):
            args.dtype = "bfloat16"
            args._dtype_source = "derived (mps macOS 14+)"
        else:
            args.dtype = "float16"
            args._dtype_source = "derived (mps float16 fallback)"
    else:
        args.dtype = "float32"
        args._dtype_source = "derived (cpu default)"


def resolve_derived_defaults(args: argparse.Namespace) -> None:
    """Fill in values derived from other options (e.g. d_ff from d_model)."""
    resolve_device_dtype_default(args)
    if args.fixed_vocab and args._cli_vocab_size is None:
        try:
            _, _, _, ordered_tokens = resolve_fixed_vocab_spec(
                fixed_vocab_json=args.fixed_vocab_json,
                fixed_vocab_tokens=args.fixed_vocab_tokens,
            )
            args.vocab_size = len(ordered_tokens)
            args._vocab_size_source = "derived (fixed vocab token count)"
        except ValueError:
            pass
    if args.d_ff is None:
        args.d_ff = default_d_ff(args.d_model)
        if args._cli_d_ff is None:
            args._d_ff_source = "derived (floor (8/3)*d_model to x64)"


def resolve_inferred_paths(args: argparse.Namespace) -> None:
    """Fill in omitted related filenames from the filenames the user did provide."""
    args.runs_dir = str(resolve_user_path(args.runs_dir))

    if needs_input_chain(args):
        if args.input is not None:
            args.input = str(resolve_user_path(args.input))
        if args.input is not None and args.vocab is None:
            args.vocab = infer_vocab_path(args.input)
            if args.path_sources["vocab"] == "inferred":
                args.path_sources["vocab"] = "inferred (from -i)"
        if args.input is not None and args.tokens is None:
            args.tokens = infer_tokens_path(args.input)
            if args.path_sources["tokens"] == "inferred":
                args.path_sources["tokens"] = "inferred (from -i)"
        if args.train and args.train_data is None and args.tokens is not None:
            args.train_data = args.tokens
            if args.path_sources["train_data"] == "inferred":
                args.path_sources["train_data"] = "inferred (from tokens / -i)"

    if args.train and args.path_sources.get("train_data") == "CLI" and args.train_data is not None:
        args.train_data = str(resolve_user_path(args.train_data))
    if args.path_sources.get("tokens") == "CLI" and args.tokens is not None:
        args.tokens = str(resolve_user_path(args.tokens))
        if args.train and args.train_data is None:
            args.train_data = args.tokens
            if args.path_sources["train_data"] == "inferred":
                args.path_sources["train_data"] = "inferred (from -t)"

    for attr in ("vocab", "tokens", "train_data"):
        value = getattr(args, attr)
        if value is not None:
            setattr(args, attr, str(resolve_user_path(value)))

    if args.valid_data is not None:
        args.valid_data = str(resolve_user_path(args.valid_data))

    if args.valid_data is None and not args.no_valid and args.train_data:
        inferred_valid = replace_train_with_valid(args.train_data)
        if inferred_valid is not None and inferred_valid.exists():
            args.valid_data = str(inferred_valid)
            if args.path_sources.get("valid_data") == "inferred":
                args.path_sources["valid_data"] = f"inferred ({inferred_valid.name})"
        elif inferred_valid is not None and args.train:
            print(
                f"No validation token file found at inferred path {inferred_valid}; "
                "training without validation."
            )
            args.valid_data = None
            args.path_sources["valid_data"] = "missing (skipped)"

    if args.no_valid:
        args.valid_data = None
        if args.path_sources.get("valid_data") == "inferred":
            args.path_sources["valid_data"] = "disabled (--no-valid)"

    if args.ckpt is None and not args.inference:
        if args.train_data:
            args.ckpt = infer_checkpoint_path(args.train_data, args.runs_dir)
            if args.path_sources["ckpt"] == "inferred":
                args.path_sources["ckpt"] = "inferred (from train_data)"
    if args.ckpt is not None and not args.inference:
        args.ckpt = str(resolve_user_path(args.ckpt))

    if args.final_ckpt is None:
        args.final_ckpt = args.ckpt
        if args.path_sources["final_ckpt"] == "inferred":
            args.path_sources["final_ckpt"] = "inferred (same as ckpt)"
    else:
        args.final_ckpt = str(resolve_user_path(args.final_ckpt))

    if args.resume is not None:
        args.resume = str(resolve_user_path(args.resume))


# spawn on macOS/Windows: guard the __main__ entry point
if __name__ == "__main__":

    args = parse_args()

    if args.build_vocab:
        if args.fixed_vocab and not args.fixed_vocab_json and not args.fixed_vocab_tokens:
            raise SystemExit(
                "--fixed-vocab requires --fixed-vocab-json <path> or --fixed-vocab-tokens <token...>"
            )
        print_vocab_config(args)
        build_vocab(
            args.input,
            args.bpe_size,
            args.special_tokens,
            args.vocab,
            fixed_vocab=args.fixed_vocab,
            fixed_vocab_json=args.fixed_vocab_json,
            fixed_vocab_tokens=args.fixed_vocab_tokens,
        )

    if args.encode:
        print_encode_config(args)
        build_token_encoding(
            args.input,
            args.vocab,
            args.tokens,
            args.special_tokens,
            args.procs,
        )

    if args.train:
        train(args)

    if args.inference:
        inference(args)

    if not (args.build_vocab or args.encode or args.train or args.inference):
        print("Nothing to do. Pass --build-vocab, --encode, --train, and/or --inference.\n")
        print(CLI_EXAMPLES.strip())
        print("\nFull option list: python -m blocksmith_lm.llm --help")