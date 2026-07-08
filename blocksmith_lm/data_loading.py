import torch
import numpy as np

def data_loading(token_ids: np.ndarray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random (input, target) LM batches from a flat 1D token array.

    x and y are both shape (batch_size, context_length); y is x shifted by one token.
    """
    # Shape checkpoint:
    # token_ids:         (num_examples)
    # after randint:     (batch_size)
    # after stack:       (batch_size, context_length)
    
    num_examples = len(token_ids)
    indices = torch.randint(0, num_examples - context_length, (batch_size,), device=device)
    x = torch.stack(
        [
            torch.tensor(token_ids[i : i + context_length], device=device, dtype=torch.long)
            for i in indices
        ]
    )
    y = torch.stack(
        [
            torch.tensor(token_ids[i + 1 : i + context_length + 1], device=device, dtype=torch.long)
            for i in indices
        ]
    )
    return x, y
