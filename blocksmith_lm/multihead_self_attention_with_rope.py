import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from einops import rearrange
from blocksmith_lm.scaled_dot_product_attention import scaled_dot_product_attention
from blocksmith_lm.rotary_positional_embedding import RotaryPositionalEmbedding
from jaxtyping import Bool, Int
from blocksmith_lm.linear import Linear
from blocksmith_lm.activation_taps import apply_tap

class MultiheadSelfAttentionWithRoPE(nn.Module):

    def __init__(self, d_model: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.device = device
        self.dtype = dtype
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.RoPE = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)
        self.tap = None  # see blocksmith_lm.activation_taps

    def forward(
        self,
        in_features: Float[Tensor, " ... seq_len d_model"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
        attention_mask: Bool[Tensor, " batch seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len d_model"]:
        """Forward pass for the MultiheadSelfAttentionWithRoPE module."""
        # Shape checkpoint:
        # in_features:       (batch, seq, d_model)
        # after q_proj:     (batch, seq, d_model)
        # after k_proj:     (batch, seq, d_model)
        # after v_proj:     (batch, seq, d_model)
        # after output_proj: (batch, seq, d_model)
        # after head split:  (batch, num_heads, seq, d_k)
        # after attention:   (batch, num_heads, seq, d_k)
        # after concat:      (batch, seq, d_model)
        # after output proj: (batch, seq, d_model)  

        final_token_positions = token_positions if token_positions is not None else torch.arange(in_features.shape[-2], device=in_features.device, dtype=torch.int32)
        
        # Get the input features to the query, key, and value matrices (batch, seq, d_model)
        Q = self.q_proj(in_features)
        K = self.k_proj(in_features)
        V = self.v_proj(in_features)

        # Rearrange the query, key, and value matrices to the head dimension
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)

        # Apply RoPE to the query matrix
        Q = self.RoPE(Q, final_token_positions)
        K = self.RoPE(K, final_token_positions)

        # Tapped before the padding mask so padded positions stay zero.
        Q = apply_tap(self.tap, "q_post_rope", Q)
        K = apply_tap(self.tap, "k_post_rope", K)
        V = apply_tap(self.tap, "value_vectors", V)

        if attention_mask is not None:
            pad = attention_mask.unsqueeze(1).unsqueeze(-1)
            Q = Q.masked_fill(~pad, 0.0)
            K = K.masked_fill(~pad, 0.0)
            V = V.masked_fill(~pad, 0.0)

        # Causal mask, optionally combined with padding mask (batch, seq).
        causal = torch.tril(
            torch.ones(Q.shape[-2], Q.shape[-2], device=Q.device, dtype=torch.bool),
            diagonal=0,
        )
        if attention_mask is not None:
            key_valid = attention_mask.unsqueeze(1).unsqueeze(2)
            query_valid = attention_mask.unsqueeze(1).unsqueeze(3)
            pad_mask = key_valid & query_valid
            mask = causal.unsqueeze(0) & pad_mask
        else:
            mask = causal

        O = scaled_dot_product_attention(Q, K, V, mask=mask, tap=self.tap)

        # Rearrange the output features to the sequence length dimension
        O = rearrange(O, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)") # after: (batch, seq_len, d_model)

        # Project the output features to the output dimension
        O = self.output_proj(O) # after: ..., seq_len, d_model)

        O = apply_tap(self.tap, "attention_output", O)

        return O
