"""Constrained samplers and dataset generation for DFA tasks.

Balanced accept/reject sampling is not trivial for sink languages: a random
walk over no_10110 essentially never rejects at long lengths, and a random
walk over contains-style accept sinks essentially never accepts short ones.
The samplers here steer the walk per step (or plant the trigger outright) so
both labels are reachable at every feasible length.

Samples are plain dicts and stay unpadded; batching, padding, and model
vocabularies are the caller's business.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from blocksmith_dfa.dfa import DFA


def _candidate_symbols(
    dfa: DFA,
    state: int,
    *,
    want_accept: bool,
    is_last: bool,
) -> list[str]:
    """Symbols valid at the current step for the target label."""
    choices: list[str] = []
    for symbol in dfa.alphabet:
        next_state = dfa.step(state, symbol)
        if is_last and dfa.is_accept(next_state) != want_accept:
            continue
        if want_accept and next_state in dfa.reject_states:
            continue
        if not want_accept and next_state in dfa.accept_sink_states:
            # Generating a REJECT string: never fall into an absorbing accept.
            continue
        choices.append(symbol)
    return choices


def _sample_forward(
    dfa: DFA,
    length: int,
    want_accept: bool,
    rng: np.random.Generator,
) -> list[str] | None:
    """Greedy forward sampling with per-step constraints."""
    state = dfa.start_state
    symbols: list[str] = []
    for pos in range(length):
        is_last = pos == length - 1
        choices = _candidate_symbols(dfa, state, want_accept=want_accept, is_last=is_last)
        if not choices:
            return None
        symbol = rng.choice(choices)
        symbols.append(symbol)
        state = dfa.step(state, symbol)
    return symbols


def _sample_reject_with_sink(
    dfa: DFA,
    length: int,
    rng: np.random.Generator,
) -> list[str] | None:
    """
    For DFAs with reject sinks: build a string that ends in a reject state.

    The walk is unconstrained until it enters a sink (once there it stays);
    only the final symbol is restricted to land in a non-accept state. Returns
    None if the walk still ends in an accept state.
    """
    if not dfa.reject_states:
        return None

    state = dfa.start_state
    symbols: list[str] = []

    for pos in range(length):
        is_last = pos == length - 1
        choices: list[str] = []

        for symbol in dfa.alphabet:
            next_state = dfa.step(state, symbol)
            if is_last:
                if not dfa.is_accept(next_state):
                    choices.append(symbol)
            elif state in dfa.reject_states:
                if next_state in dfa.reject_states:
                    choices.append(symbol)
            elif next_state in dfa.reject_states:
                choices.append(symbol)
            else:
                choices.append(symbol)

        if not choices:
            return None
        symbol = rng.choice(choices)
        symbols.append(symbol)
        state = dfa.step(state, symbol)

    return symbols if not dfa.is_accept(state) else None


def _sample_reject_plant(
    dfa: DFA,
    length: int,
    rng: np.random.Generator,
) -> list[str] | None:
    """Build a REJECT string by planting the trigger into random filler.

    The reject sink is absorbing, so one occurrence of the trigger forces
    REJECT. The plant position is uniform, subject to ending by plant_max_end
    when set (this keeps the commit position inside the trained length range).
    """
    pattern = dfa.reject_plant_pattern
    if pattern is None:
        return None
    w = len(pattern)
    if length < w:
        return None
    hi = length - w
    if dfa.plant_max_end is not None:
        hi = min(hi, dfa.plant_max_end - w)
    if hi < 0:
        return None
    p = int(rng.integers(0, hi + 1))
    symbols = [str(rng.choice(dfa.alphabet)) for _ in range(length)]
    symbols[p : p + w] = list(pattern)
    return symbols


def pack_sample(dfa: DFA, symbols: list[str]) -> dict:
    """Simulate and bundle one string into the standard sample dict."""
    states, valid_so_far, final_state, label = dfa.simulate(symbols)
    return {
        "tokens": dfa.tokenize_symbols(symbols) if dfa.symbol_to_token_id else [],
        "states": states,
        "valid_so_far": valid_so_far,
        "final_state": final_state,
        "label": label,
        "length": len(symbols),
        "task": dfa.name,
        "symbols": symbols,
    }


def _sample_random_with_mutations(
    dfa: DFA,
    length: int,
    target_label: str,
    rng: np.random.Generator,
    *,
    mutations: int = 32,
) -> dict | None:
    """Fallback: random string plus local symbol resamples."""
    symbols = [rng.choice(dfa.alphabet) for _ in range(length)]
    sample = pack_sample(dfa, symbols)
    if sample["label"] == target_label:
        return sample

    for _ in range(mutations):
        pos = int(rng.integers(0, length))
        symbols[pos] = rng.choice(dfa.alphabet)
        sample = pack_sample(dfa, symbols)
        if sample["label"] == target_label:
            return sample
    return None


def generate_sample(
    dfa: DFA,
    length: int,
    target_label: str,
    rng: np.random.Generator,
    *,
    max_attempts: int = 500,
) -> dict:
    """Build one sample with balanced accept/reject control."""
    if length < 1:
        raise ValueError("length must be >= 1")

    want_accept = target_label == "accept"

    for _ in range(max_attempts):
        symbols: list[str] | None
        if not want_accept and dfa.reject_plant_pattern is not None:
            symbols = _sample_reject_plant(dfa, length, rng)
        elif not want_accept and dfa.reject_states:
            symbols = _sample_reject_with_sink(dfa, length, rng)
        else:
            symbols = _sample_forward(dfa, length, want_accept, rng)

        if symbols is not None:
            sample = pack_sample(dfa, symbols)
            if sample["label"] == target_label:
                return sample

        sample = _sample_random_with_mutations(dfa, length, target_label, rng)
        if sample is not None:
            return sample

    raise RuntimeError(
        f"Failed to generate {target_label} sample of length {length} for task {dfa.name}"
    )


def generate_balanced_dataset(
    dfa: DFA,
    count: int,
    length_range: tuple[int, int],
    rng: np.random.Generator,
    *,
    accept_fraction: float = 0.5,
    deduplicate: bool = True,
) -> list[dict]:
    """Draw `count` samples with uniform lengths and controlled label balance."""
    lo, hi = length_range
    seen: set[tuple[str, ...]] = set()
    samples: list[dict] = []
    max_attempts = max(count * 50, 1000)
    attempts = 0
    while len(samples) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could only generate {len(samples)}/{count} unique samples for "
                f"{dfa.name} lengths={length_range} (deduplicate={deduplicate})"
            )
        for _attempt in range(100):
            length = int(rng.integers(lo, hi + 1))
            target = "accept" if rng.random() < accept_fraction else "reject"
            if dfa.length_feasible is not None and not dfa.length_feasible(length, target):
                continue
            sample = generate_sample(dfa, length, target, rng)
            key = tuple(sample["symbols"])
            if deduplicate and key in seen:
                break
            if deduplicate:
                seen.add(key)
            samples.append(sample)
            break
    return samples


def split_train_valid(
    samples: list[dict],
    val_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict]]:
    """Hold out a validation subset by uniform random shuffle (not length-stratified)."""
    if not samples:
        return [], []
    order = np.arange(len(samples))
    rng.shuffle(order)
    n_valid = max(1, int(round(len(samples) * val_fraction)))
    valid_idx = set(order[:n_valid])
    train = [samples[i] for i in range(len(samples)) if i not in valid_idx]
    valid = [samples[i] for i in range(len(samples)) if i in valid_idx]
    return train, valid


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
