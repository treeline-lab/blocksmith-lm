"""Deterministic finite automata with exact per-position ground-truth state.

The DFA is the task substrate for formal-language experiments: the state after
every prefix is exactly computable, so linear probes measure decodability
rather than annotation quality. Task catalogs (which DFAs a paper trains on,
with which vocabularies) belong in the paper repositories; this module holds
only the machinery and the generic builders.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DFA:
    """Deterministic finite automaton with explicit transition table."""

    name: str
    alphabet: tuple[str, ...]
    num_states: int
    start_state: int
    accept_states: frozenset[int]
    transitions: dict[tuple[int, str], int]
    reject_states: frozenset[int] = frozenset()
    # Absorbing-accept ("accept sink") states: once entered, the string is
    # accepted forever. Used to steer REJECT sampling away from the sink, the
    # dual of reject_states for ACCEPT sampling.
    accept_sink_states: frozenset[int] = frozenset()
    symbol_to_token_id: dict[str, int] = field(default_factory=dict)
    # Optional filter: return False when (length, label) cannot be realized.
    length_feasible: Callable[[int, str], bool] | None = None
    # For long triggers, REJECT strings plant the pattern rather than random-walk
    # into the sink; the plant must end by plant_max_end (see _sample_reject_plant).
    reject_plant_pattern: str | None = None
    plant_max_end: int | None = None

    def step(self, state: int, symbol: str) -> int:
        return self.transitions[(state, symbol)]

    def is_accept(self, state: int) -> bool:
        return state in self.accept_states

    def simulate(self, symbols: list[str]) -> tuple[list[int], list[int], int, str]:
        """
        Run the DFA on a symbol string.

        Returns:
            states: DFA state after each symbol
            valid_so_far: 1 while prefix has not entered a reject sink
            final_state: state after the full string
            label: "accept" or "reject"
        """
        state = self.start_state
        states: list[int] = []
        valid_so_far: list[int] = []

        for symbol in symbols:
            state = self.step(state, symbol)
            states.append(state)
            valid_so_far.append(0 if state in self.reject_states else 1)

        label = "accept" if self.is_accept(state) else "reject"
        return states, valid_so_far, state, label

    def tokenize_symbols(self, symbols: list[str]) -> list[int]:
        return [self.symbol_to_token_id[s] for s in symbols]


def _suffix_overlap_len(pattern: str, text: str) -> int:
    """Length of the longest prefix of `pattern` that is a suffix of `text`."""
    max_len = min(len(pattern), len(text))
    for length in range(max_len, 0, -1):
        if pattern[:length] == text[-length:]:
            return length
    return 0


def ends_with_dfa(pattern: str, *, symbol_to_token_id: dict[str, int] | None = None) -> DFA:
    """
    Minimal DFA for strings that end with `pattern` over {0, 1}.

    State i tracks how many characters of `pattern` match the current suffix
    (i in 0..len(pattern); state len(pattern) is accepting).
    """
    if not pattern:
        raise ValueError("ends-with pattern must be non-empty")
    if any(symbol not in ("0", "1") for symbol in pattern):
        raise ValueError(f"ends-with pattern must use alphabet {{0,1}}, got {pattern!r}")

    num_states = len(pattern) + 1
    transitions: dict[tuple[int, str], int] = {}
    for state in range(num_states):
        prefix = pattern[:state]
        for symbol in ("0", "1"):
            next_state = _suffix_overlap_len(pattern, prefix + symbol)
            transitions[(state, symbol)] = next_state

    min_accept_length = len(pattern)

    def length_feasible(length: int, label: str) -> bool:
        if label == "accept":
            return length >= min_accept_length
        return True

    return DFA(
        name=f"ends_with_{pattern}",
        alphabet=("0", "1"),
        num_states=num_states,
        start_state=0,
        accept_states=frozenset({len(pattern)}),
        transitions=transitions,
        symbol_to_token_id=symbol_to_token_id or {},
        length_feasible=length_feasible,
    )


def no_pattern_dfa(
    pattern: str,
    *,
    plant_max_end: int = 32,
    symbol_to_token_id: dict[str, int] | None = None,
) -> DFA:
    """Minimal DFA for strings that do NOT contain `pattern` over {0, 1}.

    KMP match states 0..len(pattern)-1 are accepting; a full match enters an
    absorbing REJECT sink. REJECT data comes from the plant sampler in
    dfa_sampling, which places one occurrence of the trigger into random filler.
    """
    if not pattern or any(symbol not in ("0", "1") for symbol in pattern):
        raise ValueError(f"trigger pattern must be non-empty over {{0,1}}, got {pattern!r}")
    w = len(pattern)
    sink = w
    transitions: dict[tuple[int, str], int] = {}
    for state in range(w):
        prefix = pattern[:state]
        for symbol in ("0", "1"):
            nxt = _suffix_overlap_len(pattern, prefix + symbol)
            transitions[(state, symbol)] = sink if nxt == w else nxt
    transitions[(sink, "0")] = sink
    transitions[(sink, "1")] = sink

    def length_feasible(length: int, label: str) -> bool:
        if label == "reject":
            return length >= w
        return True

    return DFA(
        name=f"no_{pattern}",
        alphabet=("0", "1"),
        num_states=w + 1,
        start_state=0,
        accept_states=frozenset(range(w)),
        transitions=transitions,
        reject_states=frozenset({sink}),
        symbol_to_token_id=symbol_to_token_id or {},
        length_feasible=length_feasible,
        reject_plant_pattern=pattern,
        plant_max_end=plant_max_end,
    )


def mod_k_dfa(
    k: int,
    *,
    alphabet: tuple[str, str] = ("a", "b"),
    count_symbol: str | None = None,
    symbol_to_token_id: dict[str, int] | None = None,
) -> DFA:
    """Counting DFA: state = occurrences of `count_symbol` mod k; state 0 accepts.

    Default counts "a" over {a, b}. parity is mod_k_dfa(2, alphabet=("0", "1"),
    count_symbol="1").
    """
    if k < 2:
        raise ValueError("mod-k counter needs k >= 2")
    counted = count_symbol if count_symbol is not None else alphabet[0]
    if counted not in alphabet:
        raise ValueError(f"count symbol {counted!r} not in alphabet {alphabet}")
    transitions: dict[tuple[int, str], int] = {}
    for state in range(k):
        for symbol in alphabet:
            transitions[(state, symbol)] = (state + 1) % k if symbol == counted else state
    return DFA(
        name=f"mod_{k}_count_{counted}",
        alphabet=alphabet,
        num_states=k,
        start_state=0,
        accept_states=frozenset({0}),
        transitions=transitions,
        symbol_to_token_id=symbol_to_token_id or {},
    )
