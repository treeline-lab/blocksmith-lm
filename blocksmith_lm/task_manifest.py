"""The settings one DFA task dataset was generated with."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TaskManifest:
    """Length ranges, sample counts and sampling options for one task.

    `train_lengths` and `test_lengths` are inclusive `[lo, hi]` pairs. The
    manifest is written beside the data as `manifest.json`, so a dataset on
    disk records how it was made.
    """

    task: str
    model_name: str
    num_states: int
    alphabet: list[str]
    train_lengths: list[int]
    test_lengths: list[int]
    mode: str = "classification"
    num_train_samples: int = 50_000
    num_test_samples: int = 5_000
    accept_fraction: float = 0.5
    val_fraction: float = 0.1
    deduplicate: bool = True

    def to_dict(self) -> dict:
        return asdict(self)
