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
    """
    # Shape checkpoint:
    # logits:            (batch, seq_len, vocab_size)
    # targets:           (batch, seq_len)
    # after max:         (batch, seq_len, vocab_size)
    # after gather:      (batch, seq_len, 1)
    # after squeeze:     (batch, seq_len)
    # after log:         (batch, seq_len)
    #ℓ𝑖 = − log (softmax(𝑜𝑖)[𝑥𝑖+1]) for 0 ≤ 𝑖 < 𝑁 − 1, and ℓ𝑖 = 0 for 𝑖 = 𝑁 − 1.
    #so log (softmax(x)) = log(exp(x)) - log(sum(exp(x))) = x - log(sum(exp(x)))
    #so log (softmax(x)[i]) = x[i] - log(sum(exp(x)))
    #loss per position = −x[target] + log(Σ exp(x))
    
    # F.cross_entropy expects (N, C) logits and (N,) class indices.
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

    # original implementation to compute the cross-entropy loss -- for learning purposes
    # normalized_logits = logits - logits.max(dim=-1, keepdim=True)[0] # (batch, seq_len, vocab_size) -> (batch, seq_len, vocab_size)

    # targets_array = - torch.gather(normalized_logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1) # (batch, seq_len, vocab_size) -> (batch, seq_len, 1) -> (batch, seq_len)

    # loss = targets_array + torch.log(torch.exp(normalized_logits).sum(dim=-1))

    # mean_loss = loss.mean() # (batch, seq_len) -> (batch) -> average loss over all examples in the batch
    # return mean_loss