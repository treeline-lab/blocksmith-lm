import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from einops import rearrange
from blocksmith_lm.scaled_dot_product_attention import scaled_dot_product_attention
from blocksmith_lm.linear import Linear

class MultiheadSelfAttention(nn.Module):

    def __init__(self, d_model: int, num_heads: int, device: torch.device = None, dtype: torch.dtype = None, use_alibi: bool = False):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.device = device
        self.dtype = dtype
        self.use_alibi = use_alibi
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, in_features: Float[Tensor, " ... seq_len d_model"]) -> Float[Tensor, " ... seq_len d_model"]:
        """Forward pass for the MultiheadSelfAttention module."""
        # Shape checkpoint:
        # in_features:          (batch, seq, d_model)
        # after q_proj:         (batch, seq, d_model)
        # after k_proj:         (batch, seq, d_model)
        # after v_proj:         (batch, seq, d_model)
        # after output_proj:    (batch, seq, d_model)
        # after head split:     (batch, num_heads, seq, d_k)
        # after attention:      (batch, num_heads, seq, d_k)
        # after concat:         (batch, seq, d_model) 
        # after output_proj:    (batch, seq, d_model)
        
        # Get the input features to the query, key, and value matrices (batch, seq, d_model)
        Q = self.q_proj(in_features)
        K = self.k_proj(in_features)
        V = self.v_proj(in_features)

        # Rearrange the query, key, and value matrices to the head dimension
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)

        # only apply attention to the valid positions
        mask = torch.tril(torch.ones(Q.shape[-2], Q.shape[-2], device=Q.device, dtype=Q.dtype), diagonal=0)
        mask = mask.bool()

        # ALiBi (Press et al., 2022): per-head linear distance penalty on the
        # attention scores, slopes m_h = 2^(-8h/H), bias[h, i, j] = -m_h * (i - j)
        bias = None
        if self.use_alibi:
            heads = torch.arange(1, self.num_heads + 1, device=Q.device, dtype=Q.dtype)
            slopes = torch.pow(2.0, -8.0 * heads / self.num_heads)
            positions = torch.arange(Q.shape[-2], device=Q.device, dtype=Q.dtype)
            distances = positions.unsqueeze(1) - positions.unsqueeze(0)
            bias = -slopes.unsqueeze(-1).unsqueeze(-1) * distances

        # Apply the scaled dot product attention
        O = scaled_dot_product_attention(Q, K, V, mask=mask, bias=bias) # [..., num_heads, seq_len, d_k]

        # Rearrange the output features to the sequence length dimension
        O = rearrange(O, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)") # after: (batch, seq_len, d_model)

        # Project the output features to the output dimension
        O = self.output_proj(O) # after: ..., seq_len, d_model)

        return O