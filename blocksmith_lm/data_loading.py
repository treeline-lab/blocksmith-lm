import torch
import numpy as np


def data_loading(
    token_ids: np.ndarray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random (input, target) LM batches from a flat 1D token array.

    x and y are both shape (batch_size, context_length); y is x shifted by one token.
    """
    n = int(token_ids.shape[0])
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if context_length < 1:
        raise ValueError(f"context_length must be positive, got {context_length}")

    # Exclusive upper bound: each start needs context_length inputs plus one target token.
    high = n - context_length
    if high <= 0:
        raise ValueError(
            f"token_ids length {n} is too short for context_length {context_length}"
        )

    # Sample starts on CPU so we can index the numpy array, then place the batch on device.
    starts = torch.randint(0, high, (batch_size,)).numpy()   # (batch_size,)
    offsets = np.arange(context_length)                      # (context_length,)
    # starts[:, None] + offsets broadcasts to (batch_size, context_length) index
    # matrix; gathering with it lifts the flat token array to a batch of windows.
    x = torch.as_tensor(token_ids[starts[:, None] + offsets], dtype=torch.long, device=device)
    y = torch.as_tensor(token_ids[starts[:, None] + offsets + 1], dtype=torch.long, device=device)
    return x, y
