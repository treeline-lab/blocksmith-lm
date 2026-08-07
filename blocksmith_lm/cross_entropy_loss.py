import torch
from jaxtyping import Float
from torch import Tensor
import torch.nn.functional as F
from jaxtyping import Int

def cross_entropy_loss(
    logits: Float[Tensor, " batch_size sequence_length vocab_size"],
    targets: Int[Tensor, " batch_size sequence_length"],
    *,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Cross-entropy loss for a sequence of logits and targets.

    With ignore_index, positions whose target equals that value contribute
    nothing to the loss and the mean is taken over the remaining positions.
    Use it for padded batches, prompt tokens that should not be trained on, or
    any run that supervises a subset of positions. The usual sentinel is -100,
    matching torch.nn.functional.cross_entropy. Leaving it unset supervises
    every position, which is the default.

    Both arguments are flattened over batch and sequence before the call --
    logits (batch, seq, vocab) -> (batch*seq, vocab), targets (batch, seq) ->
    (batch*seq,) -- and the return is a scalar.
    """
    flat_targets = targets.reshape(-1)
    if ignore_index is None:
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), flat_targets)

    # An all-ignored batch makes F.cross_entropy return a silent nan, which
    # then poisons the optimizer state. Fail loudly instead.
    if not (flat_targets != ignore_index).any():
        raise ValueError(f"every target position equals ignore_index ({ignore_index}); nothing to train on")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        flat_targets,
        ignore_index=ignore_index,
    )
