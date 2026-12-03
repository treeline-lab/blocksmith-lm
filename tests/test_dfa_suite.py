import itertools

import pytest

from blocksmith_lm.dfa import ends_with_dfa
from blocksmith_lm.dfa_suite import (
    FSM_VOCAB,
    ID_TO_TOKEN,
    TASK_DFAS,
    TASK_MODEL_NAMES,
    TASK_TRAIN_MIN_LEN,
    default_manifest,
)


def _reference_label(task: str, s: str) -> bool:
    """Each language written the obvious way, to check the transition tables."""
    if task == "parity":
        return s.count("1") % 2 == 0
    if task == "mod_3_count_a":
        return s.count("a") % 3 == 0
    if task == "mod_5_count_a":
        return s.count("a") % 5 == 0
    if task == "even_a_even_b":
        return s.count("a") % 2 == 0 and s.count("b") % 2 == 0
    if task == "first_equals_last":
        return s[0] == s[-1]
    if task == "no_three_zeros":
        return "000" not in s
    if task == "no_two_consecutive_ones":
        return "11" not in s
    if task == "contains_0010":
        return "0010" in s
    if task.startswith("ends_with_"):
        return s.endswith(task.removeprefix("ends_with_"))
    if task.startswith("no_"):
        return task.removeprefix("no_") not in s
    raise AssertionError(task)


def test_suite_has_twenty_one_tasks():
    assert len(TASK_DFAS) == 21
    assert set(TASK_MODEL_NAMES) == set(TASK_DFAS)
    assert set(TASK_TRAIN_MIN_LEN) <= set(TASK_DFAS)
    for task, dfa in TASK_DFAS.items():
        assert dfa.name == task


def test_vocab_ids_are_dense_and_invertible():
    assert sorted(FSM_VOCAB.values()) == list(range(len(FSM_VOCAB)))
    assert {ID_TO_TOKEN[i] for i in range(len(FSM_VOCAB))} == set(FSM_VOCAB)


@pytest.mark.parametrize("task", sorted(TASK_DFAS))
def test_transition_table_is_total(task):
    dfa = TASK_DFAS[task]
    for state in range(dfa.num_states):
        for symbol in dfa.alphabet:
            assert 0 <= dfa.transitions[(state, symbol)] < dfa.num_states
    assert set(dfa.symbol_to_token_id) == set(dfa.alphabet)


@pytest.mark.parametrize("task", sorted(TASK_DFAS))
def test_automaton_matches_its_language(task):
    dfa = TASK_DFAS[task]
    # Exhaustive up to length 10, which reaches every state of every table
    # except the longest sink trigger; that one gets planted strings below.
    for length in range(1, 11):
        for symbols in itertools.product(dfa.alphabet, repeat=length):
            s = "".join(symbols)
            *_, label = dfa.simulate(list(symbols))
            assert (label == "accept") == _reference_label(task, s), (task, s)


def test_long_trigger_sink_rejects_planted_strings():
    dfa = TASK_DFAS["no_101101001100"]
    trigger = "101101001100"
    for prefix, suffix in (("", ""), ("0", "1"), ("1011", "0000"), ("110", "101101")):
        *_, label = dfa.simulate(list(prefix + trigger + suffix))
        assert label == "reject"
    *_, label = dfa.simulate(list(trigger[:-1] + "1"))
    assert label == "accept"


def test_reject_sinks_are_absorbing():
    for task in ("no_three_zeros", "no_two_consecutive_ones", "no_10110"):
        dfa = TASK_DFAS[task]
        for sink in dfa.reject_states:
            assert all(dfa.step(sink, a) == sink for a in dfa.alphabet)
    dfa = TASK_DFAS["contains_0010"]
    for sink in dfa.accept_sink_states:
        assert all(dfa.step(sink, a) == sink for a in dfa.alphabet)


def test_hand_written_suffix_table_matches_builder():
    built = ends_with_dfa("1011", symbol_to_token_id={"0": 0, "1": 1})
    by_hand = TASK_DFAS["ends_with_1011"]
    assert by_hand.transitions == built.transitions
    assert by_hand.accept_states == built.accept_states
    assert by_hand.start_state == built.start_state


def test_default_manifest_lengths_and_overrides():
    m = default_manifest("ends_with_101")
    assert m.train_lengths == [4, 32] and m.test_lengths == [33, 128]
    assert m.num_states == 4 and m.alphabet == ["0", "1"]
    assert default_manifest("no_10110100").train_lengths == [12, 32]

    m = default_manifest("parity", train_lengths=[4, 16], num_train_samples=100)
    assert m.train_lengths == [4, 16] and m.num_train_samples == 100
    # The override must not leak into the next call.
    assert default_manifest("parity").train_lengths == [4, 32]

    with pytest.raises(TypeError):
        default_manifest("parity", train_length=[4, 16])
