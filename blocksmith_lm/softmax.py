import torch

def softmax(x: torch.Tensor, dim: int, tau: float =1.0) -> torch.Tensor:
    # softmax is defined as 
    #   softmax(x) = exp(x) / sum(exp(x))
    # Expanded form with temperature tau:
    #   softmax(x, tau) = exp(x / tau) / sum(exp(x / tau))
    #   assume x is the vocab
    assert tau > 0, "Temperature must be positive in softmax"

    scaled = x / tau
    scaled = scaled - scaled.max(dim=dim, keepdim=True).values
    exp = torch.exp(scaled)
    return exp / exp.sum(dim=dim, keepdim=True)