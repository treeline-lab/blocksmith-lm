"""DFA tasks for sequence models: automata, samplers, a reference task suite
and dataset generation.

The package sits beside ``blocksmith_lm`` in the same distribution and does
not import it, so the task code loads without torch. The one exception is
``blocksmith_dfa.dataset.write_vocab``, which writes the tokenizer-format
vocabulary file and imports the model package when it runs.
"""

import importlib.metadata

try:
    __version__ = importlib.metadata.version("blocksmith-lm")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"

from blocksmith_dfa.dataset import build_task_data, generate_dataset, load_train_valid_test, task_dir
from blocksmith_dfa.dfa import DFA, ends_with_dfa, mod_k_dfa, no_pattern_dfa
from blocksmith_dfa.sampling import (
    generate_balanced_dataset,
    generate_sample,
    pack_sample,
    split_train_valid,
)
from blocksmith_dfa.suite import FSM_VOCAB, TASK_DFAS, default_manifest
from blocksmith_dfa.task_manifest import TaskManifest

__all__ = [
    "__version__",
    # Automata
    "DFA",
    "ends_with_dfa",
    "mod_k_dfa",
    "no_pattern_dfa",
    # Sampling
    "generate_balanced_dataset",
    "generate_sample",
    "pack_sample",
    "split_train_valid",
    # Reference suite
    "FSM_VOCAB",
    "TASK_DFAS",
    "TaskManifest",
    "default_manifest",
    # Datasets
    "build_task_data",
    "generate_dataset",
    "load_train_valid_test",
    "task_dir",
]
