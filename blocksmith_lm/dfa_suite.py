"""A reference suite of regular-language classification tasks.

Twenty-one automata over a shared nine-token vocabulary: suffix tasks
(`ends_with_*`), absorbing-sink tasks (`no_*`, `contains_0010`), counting
tasks (`parity`, `mod_*`, `even_a_even_b`) and `first_equals_last`. A model
reads the string followed by `?` and predicts ACCEPT or REJECT.

The suite is one catalogue, not the only one. `blocksmith_lm.dfa` and
`blocksmith_lm.dfa_sampling` work with any automaton and any vocabulary.
"""

from __future__ import annotations

from blocksmith_lm.dfa import DFA, ends_with_dfa, mod_k_dfa, no_pattern_dfa
from blocksmith_lm.task_manifest import TaskManifest

FSM_VOCAB: dict[str, int] = {
    "0": 0,
    "1": 1,
    "a": 2,
    "b": 3,
    "?": 4,
    "ACCEPT": 5,
    "REJECT": 6,
    "<PAD>": 7,
    "<EOS>": 8,
}

ID_TO_TOKEN: dict[int, str] = {v: k for k, v in FSM_VOCAB.items()}

TOKEN_QUESTION = FSM_VOCAB["?"]
TOKEN_ACCEPT = FSM_VOCAB["ACCEPT"]
TOKEN_REJECT = FSM_VOCAB["REJECT"]
TOKEN_PAD = FSM_VOCAB["<PAD>"]
# Padding value for per-position state labels.
STATE_PAD = -1

# Default length split: train on [4, 32], test on [33, 128]. The test pool is
# read back as two bands.
TRAIN_LENGTHS = (4, 32)
TEST_LENGTHS = (33, 128)
TEST_SHORT_LO, TEST_SHORT_HI = 33, 64
TEST_LONG_LO, TEST_LONG_HI = 65, 128

_BINARY = {"0": FSM_VOCAB["0"], "1": FSM_VOCAB["1"]}
_AB = {"a": FSM_VOCAB["a"], "b": FSM_VOCAB["b"]}

# A sink task with a long trigger trains on lengths of at least the trigger
# length plus 4, so that both classes exist at every training length.
TASK_TRAIN_MIN_LEN: dict[str, int] = {
    "no_10110": 9,
    "no_10110100": 12,
    "no_101101001100": 16,
}


def _contains_0010_feasible(length: int, label: str) -> bool:
    return length >= 4 if label == "accept" else True


def _even_ab_feasible(length: int, label: str) -> bool:
    # Both counts are even only when the length is even.
    return length % 2 == 0 if label == "accept" else True


def _first_equals_last_feasible(length: int, label: str) -> bool:
    # A one-symbol string always has first == last.
    return length >= 2 if label == "reject" else True


def _build_task_dfas() -> dict[str, DFA]:
    parity = DFA(
        name="parity",
        alphabet=("0", "1"),
        num_states=2,
        start_state=0,
        accept_states=frozenset({0}),
        transitions={
            (0, "0"): 0,
            (0, "1"): 1,
            (1, "0"): 1,
            (1, "1"): 0,
        },
        symbol_to_token_id=_BINARY,
    )

    # Written out by hand; it is the same automaton ends_with_dfa("1011") builds.
    ends_with_1011 = DFA(
        name="ends_with_1011",
        alphabet=("0", "1"),
        num_states=5,
        start_state=0,
        accept_states=frozenset({4}),
        transitions={
            (0, "0"): 0,
            (0, "1"): 1,
            (1, "0"): 2,
            (1, "1"): 1,
            (2, "0"): 0,
            (2, "1"): 3,
            (3, "0"): 2,
            (3, "1"): 4,
            (4, "0"): 2,
            (4, "1"): 1,
        },
        symbol_to_token_id=_BINARY,
    )

    no_three_zeros = DFA(
        name="no_three_zeros",
        alphabet=("0", "1"),
        num_states=4,
        start_state=0,
        accept_states=frozenset({0, 1, 2}),
        reject_states=frozenset({3}),
        transitions={
            (0, "0"): 1,
            (0, "1"): 0,
            (1, "0"): 2,
            (1, "1"): 0,
            (2, "0"): 3,
            (2, "1"): 0,
            (3, "0"): 3,
            (3, "1"): 3,
        },
        symbol_to_token_id=_BINARY,
    )

    # State 4 is an absorbing accept: once 0010 has been read the string is
    # accepted whatever follows.
    contains_0010 = DFA(
        name="contains_0010",
        alphabet=("0", "1"),
        num_states=5,
        start_state=0,
        accept_states=frozenset({4}),
        accept_sink_states=frozenset({4}),
        transitions={
            (0, "0"): 1,
            (0, "1"): 0,
            (1, "0"): 2,
            (1, "1"): 0,
            (2, "0"): 2,
            (2, "1"): 3,
            (3, "0"): 4,
            (3, "1"): 0,
            (4, "0"): 4,
            (4, "1"): 4,
        },
        symbol_to_token_id=_BINARY,
        length_feasible=_contains_0010_feasible,
    )

    no_two_consecutive_ones = DFA(
        name="no_two_consecutive_ones",
        alphabet=("0", "1"),
        num_states=3,
        start_state=0,
        accept_states=frozenset({0, 1}),
        reject_states=frozenset({2}),
        transitions={
            (0, "0"): 0,
            (0, "1"): 1,
            (1, "0"): 0,
            (1, "1"): 2,
            (2, "0"): 2,
            (2, "1"): 2,
        },
        symbol_to_token_id=_BINARY,
    )

    even_a_even_b = DFA(
        name="even_a_even_b",
        alphabet=("a", "b"),
        num_states=4,
        start_state=0,
        accept_states=frozenset({0}),
        transitions={
            (0, "a"): 2,
            (0, "b"): 1,
            (1, "a"): 3,
            (1, "b"): 0,
            (2, "a"): 0,
            (2, "b"): 3,
            (3, "a"): 1,
            (3, "b"): 2,
        },
        symbol_to_token_id=_AB,
        length_feasible=_even_ab_feasible,
    )

    # Accept when the first and last symbols agree. State 0 is the start and
    # the other four track (first symbol, current symbol). No prefix fixes the
    # label, although the first symbol is read at position 1.
    first_equals_last = DFA(
        name="first_equals_last",
        alphabet=("0", "1"),
        num_states=5,
        start_state=0,
        accept_states=frozenset({1, 4}),
        transitions={
            (0, "0"): 1,
            (0, "1"): 4,
            (1, "0"): 1,
            (1, "1"): 2,
            (2, "0"): 1,
            (2, "1"): 2,
            (3, "0"): 3,
            (3, "1"): 4,
            (4, "0"): 3,
            (4, "1"): 4,
        },
        symbol_to_token_id=_BINARY,
        length_feasible=_first_equals_last_feasible,
    )

    def suffix(pattern: str) -> DFA:
        return ends_with_dfa(pattern, symbol_to_token_id=_BINARY)

    def sink(pattern: str) -> DFA:
        return no_pattern_dfa(pattern, plant_max_end=32, symbol_to_token_id=_BINARY)

    return {
        "parity": parity,
        "mod_3_count_a": mod_k_dfa(3, symbol_to_token_id=_AB),
        "mod_5_count_a": mod_k_dfa(5, symbol_to_token_id=_AB),
        "ends_with_1011": ends_with_1011,
        "ends_with_1": suffix("1"),
        "ends_with_10": suffix("10"),
        "ends_with_101": suffix("101"),
        "ends_with_1010": suffix("1010"),
        "ends_with_1000": suffix("1000"),
        "ends_with_10101": suffix("10101"),
        "ends_with_10010": suffix("10010"),
        "ends_with_100010": suffix("100010"),
        "ends_with_1000010": suffix("1000010"),
        "no_three_zeros": no_three_zeros,
        "no_two_consecutive_ones": no_two_consecutive_ones,
        "no_10110": sink("10110"),
        "no_10110100": sink("10110100"),
        "no_101101001100": sink("101101001100"),
        "contains_0010": contains_0010,
        "even_a_even_b": even_a_even_b,
        "first_equals_last": first_equals_last,
    }


TASK_DFAS: dict[str, DFA] = _build_task_dfas()

# Directory and model name for each task.
TASK_MODEL_NAMES: dict[str, str] = {task: f"model_{task}" for task in TASK_DFAS}


def default_manifest(task: str, **overrides) -> TaskManifest:
    """The suite's standard manifest for `task`, with any field overridden."""
    dfa = TASK_DFAS[task]
    manifest = TaskManifest(
        task=task,
        model_name=TASK_MODEL_NAMES[task],
        num_states=dfa.num_states,
        alphabet=list(dfa.alphabet),
        train_lengths=[TASK_TRAIN_MIN_LEN.get(task, TRAIN_LENGTHS[0]), TRAIN_LENGTHS[1]],
        test_lengths=list(TEST_LENGTHS),
    )
    for key, value in overrides.items():
        if not hasattr(manifest, key):
            raise TypeError(f"TaskManifest has no field {key!r}")
        setattr(manifest, key, value)
    return manifest
