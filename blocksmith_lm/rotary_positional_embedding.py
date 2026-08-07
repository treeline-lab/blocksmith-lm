import math
import torch
import torch.nn as nn
from blocksmith_lm.activation_taps import apply_tap

class RotaryPositionalEmbedding(nn.Module):

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        self.tap = None  # see blocksmith_lm.activation_taps
        self.cos_cache = torch.zeros(max_seq_len, d_k//2, device=device, dtype=torch.float32)
        self.sin_cache = torch.zeros(max_seq_len, d_k//2, device=device, dtype=torch.float32)
        for i in range(max_seq_len):
            for k in range(d_k//2):
                full_position = i / (theta ** (((2 * k) / d_k)))
                self.cos_cache[i, k] = math.cos(full_position)
                self.sin_cache[i, k] = math.sin(full_position)
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent pairs of the last dimension by the cached angles.

        Called per head from the attention modules, so x is (..., seq, d_k) with
        d_k even -- typically (batch, num_heads, seq, d_k). token_positions is
        (seq,). The output keeps x's shape.
        """
        # Flatten to pairs so the swap is a flip, then restore: (..., seq, d_k) -> (N, 2) -> (..., seq, d_k)
        x_prime = x.reshape(-1, 2).flip(-1)
        x_prime = x_prime * torch.tensor([-1, 1], device=x.device, dtype=x.dtype)
        x_prime = x_prime.reshape(x.shape)
        # Cache rows are (seq, d_k/2); interleaving pairs each angle with both halves -> (seq, d_k),
        # which broadcasts over the leading batch and head dimensions.
        cos = torch.repeat_interleave(self.cos_cache[token_positions, :], 2, dim=-1).to(x.dtype)
        sin = torch.repeat_interleave(self.sin_cache[token_positions, :], 2, dim=-1).to(x.dtype)
        cos = apply_tap(self.tap, "rope_cos", cos)
        sin = apply_tap(self.tap, "rope_sin", sin)
        x_prime = x * cos + x_prime * sin
        return x_prime.reshape(x.shape)