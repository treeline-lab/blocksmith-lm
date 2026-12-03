from blocksmith_dfa.task_manifest import TaskManifest


def test_defaults_and_dict_order():
    manifest = TaskManifest(
        task="parity",
        model_name="model_parity",
        num_states=2,
        alphabet=["0", "1"],
        train_lengths=[4, 32],
        test_lengths=[33, 128],
    )
    d = manifest.to_dict()
    assert list(d) == [
        "task", "model_name", "num_states", "alphabet", "train_lengths", "test_lengths",
        "mode", "num_train_samples", "num_test_samples", "accept_fraction", "val_fraction",
        "deduplicate",
    ]
    assert d["num_train_samples"] == 50_000
    assert d["num_test_samples"] == 5_000
    assert d["accept_fraction"] == 0.5
    assert d["deduplicate"] is True


def test_to_dict_does_not_alias_lists():
    manifest = TaskManifest("t", "model_t", 2, ["0", "1"], [4, 32], [33, 128])
    manifest.to_dict()["train_lengths"].append(99)
    assert manifest.train_lengths == [4, 32]
