import torch
from jaxtyping import Float
from torch import Tensor
from jaxtyping import Int

def cross_entropy_loss(logits: Float[Tensor, " batch_size sequence_length vocab_size"], targets: Int[Tensor, " batch_size sequence_length"]) -> torch.Tensor:
    """Cross-entropy loss for a sequence of logits and targets."""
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
    
    normalized_logits = logits - logits.max(dim=-1, keepdim=True)[0] # (batch, seq_len, vocab_size) -> (batch, seq_len, vocab_size)

    targets_array = - torch.gather(normalized_logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1) # (batch, seq_len, vocab_size) -> (batch, seq_len, 1) -> (batch, seq_len)

    loss = targets_array + torch.log(torch.exp(normalized_logits).sum(dim=-1))

    mean_loss = loss.mean() # (batch, seq_len) -> (batch) -> average loss over all examples in the batch
    return mean_loss