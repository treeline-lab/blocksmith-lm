import numpy as np
import pytest
import torch

from blocksmith_lm.data_loading import data_loading


def test_shapes_dtype_and_next_token_shift():
    torch.manual_seed(0)
    dataset = np.arange(100, dtype=np.int64)
    batch_size, context_length = 16, 7

    x, y = data_loading(dataset, batch_size, context_length, "cpu")

    assert x.shape == (batch_size, context_length)
    assert y.shape == (batch_size, context_length)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert x.device.type == "cpu" and y.device.type == "cpu"
    torch.testing.assert_close(x + 1, y)


def test_windows_are_slices_of_the_dataset():
    torch.manual_seed(1)
    # Non-identity values so a bare x+1 check is not enough.
    dataset = np.array([4, 8, 15, 16, 23, 42, 99, 1, 2, 3], dtype=np.int64)
    context_length = 3
    x, y = data_loading(dataset, batch_size=32, context_length=context_length, device="cpu")

    for row in range(x.shape[0]):
        start = None
        want_x = x[row].tolist()
        want_y = y[row].tolist()
        for s in range(len(dataset) - context_length):
            if (
                dataset[s : s + context_length].tolist() == want_x
                and dataset[s + 1 : s + context_length + 1].tolist() == want_y
            ):
                start = s
                break
        assert start is not None
        assert 0 <= start < len(dataset) - context_length


def test_start_indices_stay_in_range():
    torch.manual_seed(2)
    dataset = np.arange(50, dtype=np.int64)
    context_length = 8
    x, _ = data_loading(dataset, batch_size=64, context_length=context_length, device="cpu")
    starts = x[:, 0]
    assert int(starts.min()) >= 0
    assert int(starts.max()) <= len(dataset) - context_length - 1


def test_seeded_sampling_is_reproducible():
    dataset = np.arange(80, dtype=np.int64)
    torch.manual_seed(7)
    a = data_loading(dataset, 4, 5, "cpu")
    torch.manual_seed(7)
    b = data_loading(dataset, 4, 5, "cpu")
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_too_short_dataset_raises():
    dataset = np.arange(5, dtype=np.int64)
    with pytest.raises(ValueError, match="too short"):
        data_loading(dataset, batch_size=2, context_length=5, device="cpu")


def test_invalid_device_raises():
    dataset = np.arange(20, dtype=np.int64)
    with pytest.raises((RuntimeError, AssertionError)):
        data_loading(dataset, batch_size=2, context_length=4, device="cuda:99")
