import numpy as np

from blocksmith_lm.dfa import ends_with_dfa, mod_k_dfa, no_pattern_dfa
from blocksmith_lm.dfa_sampling import (
    generate_balanced_dataset,
    generate_sample,
    load_jsonl,
    split_train_valid,
    write_jsonl,
)


def test_generate_sample_honors_label_and_length():
    rng = np.random.default_rng(0)
    dfa = ends_with_dfa("101")
    for target in ("accept", "reject"):
        for length in (3, 8, 20):
            sample = generate_sample(dfa, length, target, rng)
            assert sample["label"] == target
            assert sample["length"] == length


def test_generate_sample_plants_trigger_for_sink_rejects():
    rng = np.random.default_rng(1)
    dfa = no_pattern_dfa("10110", plant_max_end=16)
    for _ in range(20):
        sample = generate_sample(dfa, 24, "reject", rng)
        s = "".join(sample["symbols"])
        assert "10110" in s
        # The plant must finish inside the plant_max_end window.
        assert s.index("10110") + 5 <= 16


def test_generate_balanced_dataset_balance_and_dedup():
    rng = np.random.default_rng(2)
    dfa = mod_k_dfa(5)
    samples = generate_balanced_dataset(dfa, 300, (4, 16), rng)
    assert len(samples) == 300
    keys = {tuple(s["symbols"]) for s in samples}
    assert len(keys) == 300
    accept_share = sum(s["label"] == "accept" for s in samples) / 300
    assert 0.4 < accept_share < 0.6
    assert all(4 <= s["length"] <= 16 for s in samples)


def test_split_train_valid_fraction_and_disjointness():
    rng = np.random.default_rng(3)
    dfa = mod_k_dfa(3)
    samples = generate_balanced_dataset(dfa, 100, (4, 12), rng)
    train, valid = split_train_valid(samples, 0.1, rng)
    assert len(valid) == 10
    assert len(train) == 90
    train_keys = {tuple(s["symbols"]) for s in train}
    valid_keys = {tuple(s["symbols"]) for s in valid}
    assert not train_keys & valid_keys


def test_jsonl_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    dfa = mod_k_dfa(3, symbol_to_token_id={"a": 0, "b": 1})
    samples = generate_balanced_dataset(dfa, 20, (4, 8), rng)
    path = tmp_path / "samples.jsonl"
    write_jsonl(path, samples)
    loaded = load_jsonl(path)
    assert loaded == samples
