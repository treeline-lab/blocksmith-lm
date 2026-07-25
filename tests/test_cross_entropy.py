import numpy
import pytest
import torch
import torch.nn.functional as F

from blocksmith_lm.cross_entropy_loss import cross_entropy_loss


def test_cross_entropy_matches_pytorch():
    logits = torch.tensor(
        [
            [
                [0.1088, 0.1060, 0.6683, 0.5131, 0.0645],
                [0.4538, 0.6852, 0.2520, 0.3792, 0.2675],
                [0.4578, 0.3357, 0.6384, 0.0481, 0.5612],
                [0.9639, 0.8864, 0.1585, 0.3038, 0.0350],
            ],
            [
                [0.3356, 0.9013, 0.7052, 0.8294, 0.8334],
                [0.6333, 0.4434, 0.1428, 0.5739, 0.3810],
                [0.9476, 0.5917, 0.7037, 0.2987, 0.6208],
                [0.8541, 0.1803, 0.2054, 0.4775, 0.8199],
            ],
        ]
    )
    targets = torch.tensor([[1, 0, 2, 2], [4, 1, 4, 0]])
    flat_logits = logits.view(-1, logits.size(-1))
    flat_targets = targets.view(-1)
    expected = F.cross_entropy(flat_logits, flat_targets)
    actual = cross_entropy_loss(logits, targets)
    numpy.testing.assert_allclose(actual.detach().numpy(), expected.detach().numpy(), atol=1e-4)

    large_logits = 1000.0 * logits
    large_expected = F.cross_entropy(large_logits.view(-1, large_logits.size(-1)), flat_targets)
    large_actual = cross_entropy_loss(large_logits, targets)
    numpy.testing.assert_allclose(large_actual.detach().numpy(), large_expected.detach().numpy(), atol=1e-4)


def _example_batch():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 5, 7, generator=generator)
    targets = torch.randint(0, 7, (3, 5), generator=generator)
    return logits, targets


def test_ignore_index_matches_pytorch():
    logits, targets = _example_batch()
    targets[0, 1] = -100
    targets[2, 4] = -100
    expected = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
    actual = cross_entropy_loss(logits, targets, ignore_index=-100)
    numpy.testing.assert_allclose(actual.detach().numpy(), expected.detach().numpy(), atol=1e-6)


def test_ignore_index_averages_over_supervised_positions_only():
    """The masked loss equals the dense loss over just the kept positions."""
    logits, targets = _example_batch()
    keep = torch.ones_like(targets, dtype=torch.bool)
    keep[0, 1] = False
    keep[2, 4] = False
    masked_targets = targets.masked_fill(~keep, -100)

    kept_only = F.cross_entropy(logits[keep], targets[keep])
    actual = cross_entropy_loss(logits, masked_targets, ignore_index=-100)
    numpy.testing.assert_allclose(actual.detach().numpy(), kept_only.detach().numpy(), atol=1e-6)


def test_ignored_positions_get_no_gradient():
    logits, targets = _example_batch()
    logits = logits.requires_grad_(True)
    targets[1, 3] = -100
    cross_entropy_loss(logits, targets, ignore_index=-100).backward()
    assert torch.count_nonzero(logits.grad[1, 3]) == 0
    assert torch.count_nonzero(logits.grad[1, 2]) > 0


def test_default_is_unchanged_by_the_new_argument():
    """No ignore_index means every position is supervised, as before."""
    logits, targets = _example_batch()
    numpy.testing.assert_allclose(
        cross_entropy_loss(logits, targets).detach().numpy(),
        cross_entropy_loss(logits, targets, ignore_index=-100).detach().numpy(),
        atol=1e-6,
    )


def test_all_positions_ignored_raises():
    logits, targets = _example_batch()
    with pytest.raises(ValueError, match="ignore_index"):
        cross_entropy_loss(logits, torch.full_like(targets, -100), ignore_index=-100)
