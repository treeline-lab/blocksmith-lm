import math
from collections import Counter

import numpy as np
import pytest

from blocksmith_lm.data_loading import data_loading


def test_data_loading_shapes_and_shift():
    dataset = np.arange(100)
    context_length = 7
    batch_size = 16

    x, y = data_loading(dataset, batch_size, context_length, "cpu")
    assert x.shape == (batch_size, context_length)
    assert y.shape == (batch_size, context_length)
    np.testing.assert_allclose((x + 1).detach().numpy(), y.detach().numpy())


def test_data_loading_sampling_coverage():
    dataset = np.arange(100)
    context_length = 7
    batch_size = 32
    num_iters = 500
    starting_indices = Counter()

    for _ in range(num_iters):
        x, _, = data_loading(dataset, batch_size, context_length, "cpu")
        starting_indices.update(x[:, 0].tolist())

    num_starts = len(dataset) - context_length
    assert min(starting_indices) == 0
    assert max(starting_indices) == num_starts - 1

    expected = (num_iters * batch_size) / num_starts
    std = math.sqrt((num_iters * batch_size) * (1 / num_starts) * (1 - 1 / num_starts))
    lower = expected - 5 * std
    upper = expected + 5 * std
    for idx, count in starting_indices.items():
        assert lower <= count <= upper, f"start index {idx} seen {count} times"


def test_data_loading_invalid_device():
    dataset = np.arange(20)
    with pytest.raises((RuntimeError, AssertionError)):
        data_loading(dataset, batch_size=2, context_length=4, device="cuda:99")
