import torch
import torch.nn as nn
from blocksmith_lm.linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int = None, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()
        if d_ff is None:
            d_ff = int((8 / 3) * d_model)
            d_ff = max(d_ff, 64)
            d_ff = (d_ff + 63) // 64 * 64
        self.d_ff = d_ff
        self.w1 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, self.d_ff, device=device, dtype=dtype)

    @staticmethod
    def silu(x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.silu(self.w1(x)) * self.w3(x))
