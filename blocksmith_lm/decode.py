import torch
import torch.nn as nn


def decode_tokens(
    token_ids: list[int],
    transformer: nn.Module,
    device: torch.device | None = None,
) -> int:
    if device is None:
        device = next(transformer.parameters()).device
    tokens_tensor = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    transformer.eval()
    with torch.inference_mode():
        logits = transformer(tokens_tensor)
        return int(logits[0, -1].argmax().item())

    