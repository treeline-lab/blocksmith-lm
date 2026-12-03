"""Generate, store and load DFA task datasets.

A dataset for one task is a directory:

    <root>/<task>/train_metadata.jsonl   one record per string
                  valid_metadata.jsonl
                  test_metadata.jsonl
                  train.txt, valid.txt, test.txt   the strings as text, each ending in "?"
                  vocab.json, vocab.pickle
                  manifest.json

Each record holds the unpadded token ids, the automaton state after every
symbol, the label, the length and the task name. Generation is deterministic
in the seed.

    python -m blocksmith_dfa.dataset --task all --output-root data/fsm
    python -m blocksmith_dfa.dataset --task parity ends_with_101 --output-root data/fsm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from blocksmith_dfa.dfa import DFA
from blocksmith_dfa.sampling import generate_sample, load_jsonl, split_train_valid
from blocksmith_dfa.suite import (
    FSM_VOCAB,
    TASK_DFAS,
    TEST_LONG_HI,
    TEST_LONG_LO,
    TEST_SHORT_HI,
    TEST_SHORT_LO,
    default_manifest,
)
from blocksmith_dfa.task_manifest import TaskManifest


def to_stored_sample(sample: dict) -> dict:
    """The on-disk form of a sample: unpadded tokens and states, upper-case label."""
    return {
        "tokens": sample["tokens"],
        "states": sample["states"],
        "label": sample["label"].upper(),
        "length": sample["length"],
        "task": sample["task"],
    }


def generate_dataset(
    dfa: DFA,
    manifest: TaskManifest,
    *,
    split: str,
    rng: np.random.Generator,
) -> list[dict]:
    """Draw the manifest's train or test pool for `dfa`.

    Lengths are uniform over the split's range and the label is drawn with
    `manifest.accept_fraction`. With `deduplicate` set, a repeated string is
    discarded and a new length and label are drawn.
    """
    if split == "train":
        lo, hi = manifest.train_lengths
        count = manifest.num_train_samples
    elif split == "test":
        lo, hi = manifest.test_lengths
        count = manifest.num_test_samples
    else:
        raise ValueError(f"unknown split: {split}")

    seen: set[tuple[str, ...]] = set()
    samples: list[dict] = []
    max_attempts = max(count * 50, 1000)
    attempts = 0
    while len(samples) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could only generate {len(samples)}/{count} unique samples for "
                f"{dfa.name} split={split} (deduplicate={manifest.deduplicate})"
            )
        for _ in range(100):
            length = int(rng.integers(lo, hi + 1))
            target = "accept" if rng.random() < manifest.accept_fraction else "reject"
            if dfa.length_feasible is not None and not dfa.length_feasible(length, target):
                continue
            sample = generate_sample(dfa, length, target, rng)
            key = tuple(sample["symbols"])
            if manifest.deduplicate and key in seen:
                break
            if manifest.deduplicate:
                seen.add(key)
            samples.append(sample)
            break
    return samples


def task_dir(output_root: Path, task: str) -> Path:
    return Path(output_root) / task


def write_vocab(task_path: Path, vocab: dict[str, int] = FSM_VOCAB) -> Path:
    """Write the fixed vocabulary as `vocab.pickle` (tokenizer form) and `vocab.json`."""
    # The pickle is the tokenizer format of blocksmith_lm. Importing it here
    # keeps the rest of this package free of the model code and of torch.
    from blocksmith_lm.train_bpe import build_fixed_vocab, save_vocab_merges

    vocab_path = task_path / "vocab.pickle"
    id_to_bytes, merges, token_to_id, ordered_tokens = build_fixed_vocab(vocab)
    save_vocab_merges(
        id_to_bytes,
        merges,
        str(vocab_path),
        tokenizer_mode="fixed",
        fixed_vocab_tokens=ordered_tokens,
        fixed_vocab_map=token_to_id,
    )
    with open(task_path / "vocab.json", "w") as f:
        json.dump(vocab, f, indent=2)
    return vocab_path


def write_stored_jsonl(path: Path, samples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for sample in samples:
            f.write(json.dumps(to_stored_sample(sample)) + "\n")


def write_model_text(path: Path, samples: list[dict]) -> None:
    """One line per sample: the symbols followed by `?`. The label is not written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for sample in samples:
            f.write("".join(sample["symbols"]) + "?\n")


def build_task_data(
    task: str,
    output_root: Path,
    *,
    seed: int = 1337,
    manifest_overrides: dict | None = None,
    dfa: DFA | None = None,
    vocab: dict[str, int] = FSM_VOCAB,
) -> TaskManifest:
    """Generate one task's train, validation and test sets under `output_root`.

    `task` names a suite automaton unless `dfa` is given. The training pool,
    the validation split and the test pool use separate generators seeded from
    `seed`, so changing one split's size leaves the others unchanged.
    """
    if dfa is None:
        dfa = TASK_DFAS[task]
        manifest = default_manifest(task, **(manifest_overrides or {}))
    else:
        fields = {
            "task": task,
            "model_name": f"model_{task}",
            "num_states": dfa.num_states,
            "alphabet": list(dfa.alphabet),
            "train_lengths": [4, 32],
            "test_lengths": [33, 128],
        }
        fields.update(manifest_overrides or {})
        manifest = TaskManifest(**fields)

    out = task_dir(output_root, task)
    out.mkdir(parents=True, exist_ok=True)

    pool = generate_dataset(dfa, manifest, split="train", rng=np.random.default_rng(seed))
    train, valid = split_train_valid(pool, manifest.val_fraction, np.random.default_rng(seed + 7))
    test = generate_dataset(dfa, manifest, split="test", rng=np.random.default_rng(seed + 1))

    write_vocab(out, vocab)
    for name, samples in (("train", train), ("valid", valid), ("test", test)):
        write_stored_jsonl(out / f"{name}_metadata.jsonl", samples)
        write_model_text(out / f"{name}.txt", samples)
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest.to_dict(), f, indent=2)
    return manifest


def load_train_valid_test(
    data_dir: Path,
    *,
    val_fraction: float = 0.1,
    seed: int = 1337,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Load train, validation, test-short (33-64) and test-long (65-128).

    A directory without `valid_metadata.jsonl` gets its validation set split
    off the training file with the generator `build_task_data` uses.
    """
    data_dir = Path(data_dir)
    train = load_jsonl(data_dir / "train_metadata.jsonl")
    valid_path = data_dir / "valid_metadata.jsonl"
    if valid_path.exists():
        valid = load_jsonl(valid_path)
    else:
        train, valid = split_train_valid(train, val_fraction, np.random.default_rng(seed + 7))
    test_path = data_dir / "test_metadata.jsonl"
    test_all = load_jsonl(test_path) if test_path.exists() else []
    test_short = [s for s in test_all if TEST_SHORT_LO <= s["length"] <= TEST_SHORT_HI]
    test_long = [s for s in test_all if TEST_LONG_LO <= s["length"] <= TEST_LONG_HI]
    return train, valid, test_short, test_long


def main() -> None:
    parser = argparse.ArgumentParser(description="Build datasets for the DFA task suite.")
    parser.add_argument("--task", nargs="+", default=["all"], help="Suite task names, or 'all'.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    tasks = list(TASK_DFAS) if args.task == ["all"] else args.task
    unknown = [t for t in tasks if t not in TASK_DFAS]
    if unknown:
        parser.error(f"unknown task(s): {', '.join(unknown)}. Choose from: {', '.join(TASK_DFAS)}")
    for task in tasks:
        manifest = build_task_data(task, args.output_root, seed=args.seed)
        print(f"[{task}] train lengths {manifest.train_lengths}, test lengths {manifest.test_lengths} "
              f"-> {task_dir(args.output_root, task)}")


if __name__ == "__main__":
    main()
