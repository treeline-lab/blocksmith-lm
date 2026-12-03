import hashlib
import json

import numpy as np
import pytest

from blocksmith_lm.dfa_dataset import (
    build_task_data,
    generate_dataset,
    load_train_valid_test,
    task_dir,
    to_stored_sample,
)
from blocksmith_lm.dfa_sampling import load_jsonl
from blocksmith_lm.dfa_suite import FSM_VOCAB, TASK_DFAS, default_manifest

SMALL = {"num_train_samples": 400, "num_test_samples": 300}


def test_generate_dataset_respects_manifest():
    dfa = TASK_DFAS["no_three_zeros"]
    manifest = default_manifest("no_three_zeros", **SMALL)
    train = generate_dataset(dfa, manifest, split="train", rng=np.random.default_rng(0))
    test = generate_dataset(dfa, manifest, split="test", rng=np.random.default_rng(1))
    assert len(train) == 400 and len(test) == 300
    assert all(4 <= s["length"] <= 32 for s in train)
    assert all(33 <= s["length"] <= 128 for s in test)
    assert len({tuple(s["symbols"]) for s in train}) == 400
    accept = sum(s["label"] == "accept" for s in train) / len(train)
    assert 0.4 < accept < 0.6
    with pytest.raises(ValueError):
        generate_dataset(dfa, manifest, split="valid", rng=np.random.default_rng(0))


def test_states_are_the_automaton_states():
    dfa = TASK_DFAS["ends_with_101"]
    manifest = default_manifest("ends_with_101", num_train_samples=50)
    for sample in generate_dataset(dfa, manifest, split="train", rng=np.random.default_rng(3)):
        states, _, final_state, label = dfa.simulate(sample["symbols"])
        assert sample["states"] == states
        assert sample["final_state"] == final_state
        assert sample["label"] == label
        assert sample["tokens"] == [FSM_VOCAB[c] for c in sample["symbols"]]


def test_to_stored_sample_keeps_five_fields():
    dfa = TASK_DFAS["parity"]
    manifest = default_manifest("parity", num_train_samples=5)
    sample = generate_dataset(dfa, manifest, split="train", rng=np.random.default_rng(0))[0]
    stored = to_stored_sample(sample)
    assert list(stored) == ["tokens", "states", "label", "length", "task"]
    assert stored["label"] in ("ACCEPT", "REJECT")


def test_build_and_load_round_trip(tmp_path):
    manifest = build_task_data("ends_with_101", tmp_path, manifest_overrides=SMALL)
    out = task_dir(tmp_path, "ends_with_101")
    for name in ("train_metadata.jsonl", "valid_metadata.jsonl", "test_metadata.jsonl",
                 "train.txt", "valid.txt", "test.txt", "vocab.json", "vocab.pickle", "manifest.json"):
        assert (out / name).exists(), name
    assert json.loads((out / "manifest.json").read_text()) == manifest.to_dict()
    assert json.loads((out / "vocab.json").read_text()) == FSM_VOCAB

    train, valid, test_short, test_long = load_train_valid_test(out)
    assert len(train) + len(valid) == 400
    assert len(valid) == 40
    assert len(test_short) + len(test_long) == 300
    assert all(33 <= s["length"] <= 64 for s in test_short)
    assert all(65 <= s["length"] <= 128 for s in test_long)

    lines = (out / "train.txt").read_text().splitlines()
    assert len(lines) == len(train)
    id_to_symbol = {v: k for k, v in FSM_VOCAB.items()}
    assert lines[0] == "".join(id_to_symbol[t] for t in train[0]["tokens"]) + "?"


def test_validation_split_is_rebuilt_when_the_file_is_missing(tmp_path):
    build_task_data("parity", tmp_path, manifest_overrides=SMALL)
    out = task_dir(tmp_path, "parity")
    _, valid, *_ = load_train_valid_test(out)
    assert len(load_jsonl(out / "train_metadata.jsonl")) == 360

    (out / "valid_metadata.jsonl").unlink()
    _, valid_again, *_ = load_train_valid_test(out)
    assert len(valid_again) == 36  # 10% of the 360 strings left in the training file
    assert valid_again != valid


def test_same_seed_same_bytes(tmp_path):
    build_task_data("no_10110", tmp_path / "a", seed=7, manifest_overrides=SMALL)
    build_task_data("no_10110", tmp_path / "b", seed=7, manifest_overrides=SMALL)
    build_task_data("no_10110", tmp_path / "c", seed=8, manifest_overrides=SMALL)

    def read(d):
        return (task_dir(tmp_path / d, "no_10110") / "train_metadata.jsonl").read_bytes()

    assert read("a") == read("b")
    assert read("a") != read("c")


def test_changing_the_test_size_leaves_training_data_alone(tmp_path):
    build_task_data("parity", tmp_path / "a", manifest_overrides=SMALL)
    build_task_data("parity", tmp_path / "b", manifest_overrides={**SMALL, "num_test_samples": 50})

    def read(d, f):
        return (task_dir(tmp_path / d, "parity") / f).read_bytes()

    assert read("a", "train_metadata.jsonl") == read("b", "train_metadata.jsonl")
    assert read("a", "valid_metadata.jsonl") == read("b", "valid_metadata.jsonl")


def test_custom_automaton(tmp_path):
    from blocksmith_lm.dfa import ends_with_dfa

    dfa = ends_with_dfa("110", symbol_to_token_id={"0": 0, "1": 1})
    manifest = build_task_data("my_suffix", tmp_path, dfa=dfa, vocab={"0": 0, "1": 1, "?": 2},
                               manifest_overrides={"num_train_samples": 60, "num_test_samples": 20,
                                                   "train_lengths": [3, 12], "test_lengths": [13, 20]})
    assert manifest.model_name == "model_my_suffix" and manifest.train_lengths == [3, 12]
    records = load_jsonl(task_dir(tmp_path, "my_suffix") / "test_metadata.jsonl")
    assert len(records) == 20 and all(13 <= r["length"] <= 20 for r in records)


# sha256 of train_metadata.jsonl for seed 1337 at the SMALL sizes. A change
# here means datasets built by earlier versions can no longer be regenerated.
PINNED = {
    "ends_with_101": "22cb498e456c313fae202b71ab9fab7b3dd4ac9ca699726125a83dbc974a5469",
    "no_three_zeros": "a7c0151fe4e4b783f50c8aa0e0342f77ec6fda5109badf40ba86df7be941b33d",
    "mod_3_count_a": "60103ee87c044954da802ae976961d6f315dd771472b58fd24be55b34394d03f",
}


@pytest.mark.parametrize("task", sorted(PINNED))
def test_generation_is_pinned(tmp_path, task):
    build_task_data(task, tmp_path, manifest_overrides=SMALL)
    digest = hashlib.sha256((task_dir(tmp_path, task) / "train_metadata.jsonl").read_bytes()).hexdigest()
    assert digest == PINNED[task]
