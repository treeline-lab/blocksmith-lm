import torch
import torch.nn as nn
import math
from einops import einsum

class Linear(nn.Module):

    def __init__(self, in_features: int, out_features: int, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        sigma = math.sqrt(2 / (in_features + out_features))
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3.0*sigma, b=3.0*sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the Linear module."""
        # Shape checkpoint:
        # x:                (batch, seq, d_in)
        # after einsum:     (batch, seq, d_out)
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")

