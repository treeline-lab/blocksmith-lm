import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the RMSNorm module."""
        
        # math:
        # RMSNorm(x) = x * weight / sqrt(1/N * sum(x^2) + eps)
        in_dtype = x.dtype
        x = x.to(torch.float32)
        sum_of_squares = torch.sum(x**2, dim=-1, keepdim=True, dtype=torch.float32)
        rms_norm = torch.sqrt((1/(x.shape[-1])) * sum_of_squares + self.eps).to(torch.float32)
        normalized = x * self.weight.to(torch.float32) /  rms_norm
        return normalized.to(in_dtype)