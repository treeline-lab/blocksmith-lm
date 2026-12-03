import numpy as np

from blocksmith_dfa.dfa import ends_with_dfa, mod_k_dfa, no_pattern_dfa


def random_binary_strings(rng, count=200, max_len=24):
    strings = []
    for _ in range(count):
        length = int(rng.integers(1, max_len + 1))
        strings.append("".join(rng.choice(["0", "1"], size=length)))
    return strings


def test_ends_with_dfa_matches_string_semantics():
    rng = np.random.default_rng(0)
    dfa = ends_with_dfa("1011")
    for s in random_binary_strings(rng):
        _, _, _, label = dfa.simulate(list(s))
        assert (label == "accept") == s.endswith("1011"), s


def test_no_pattern_dfa_matches_substring_semantics():
    rng = np.random.default_rng(1)
    dfa = no_pattern_dfa("10110")
    for s in random_binary_strings(rng):
        _, _, _, label = dfa.simulate(list(s))
        assert (label == "accept") == ("10110" not in s), s


def test_no_pattern_dfa_sink_is_absorbing():
    dfa = no_pattern_dfa("101")
    states, valid, final_state, label = dfa.simulate(list("101000"))
    sink = dfa.num_states - 1
    assert final_state == sink
    assert label == "reject"
    # Once the trigger completes, every later state is the sink and valid drops to 0.
    first_hit = states.index(sink)
    assert all(s == sink for s in states[first_hit:])
    assert all(v == 0 for v in valid[first_hit:])


def test_mod_k_dfa_states_track_running_count():
    rng = np.random.default_rng(2)
    dfa = mod_k_dfa(8)
    for _ in range(100):
        length = int(rng.integers(1, 40))
        symbols = list(rng.choice(["a", "b"], size=length))
        states, _, final_state, label = dfa.simulate(symbols)
        count = 0
        for symbol, state in zip(symbols, states):
            if symbol == "a":
                count += 1
            assert state == count % 8
        assert final_state == symbols.count("a") % 8
        assert (label == "accept") == (final_state == 0)


def test_mod_k_dfa_parity_form():
    dfa = mod_k_dfa(2, alphabet=("0", "1"), count_symbol="1")
    _, _, final_state, label = dfa.simulate(list("10110"))
    assert final_state == 1
    assert label == "reject"


def test_tokenize_symbols_uses_provided_map():
    dfa = mod_k_dfa(3, symbol_to_token_id={"a": 5, "b": 9})
    assert dfa.tokenize_symbols(["a", "b", "a"]) == [5, 9, 5]
