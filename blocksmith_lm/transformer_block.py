import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from einops import einsum, rearrange
from blocksmith_lm.multihead_self_attention_with_rope import MultiheadSelfAttentionWithRoPE
from blocksmith_lm.multihead_self_attention import MultiheadSelfAttention
from jaxtyping import Bool, Int
from blocksmith_lm.rmsnorm import RMSNorm
from blocksmith_lm.swiglu import SwiGLU
from blocksmith_lm.activation_taps import apply_tap

class TransformerBlock(nn.Module):

    def __init__(self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device: torch.device = None,
        dtype: torch.dtype = None,
        pos_encoding: str = "rope",
        use_alibi: bool = False,
    ):

        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.d_ff = d_ff
        self.pos_encoding = pos_encoding
        self.use_alibi = use_alibi
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        if pos_encoding == "rope":
            self.attn = MultiheadSelfAttentionWithRoPE(d_model, num_heads, max_seq_len, theta, device=device, dtype=dtype)
        else:
            self.attn = MultiheadSelfAttention(d_model, num_heads, device=device, dtype=dtype, use_alibi=use_alibi)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.tap = None  # see blocksmith_lm.activation_taps

    def forward(
        self,
        in_features: Float[Tensor, " ... seq_len d_model"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
        attention_mask: Bool[Tensor, " batch seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len d_model"]:

        # y = x + Attn(Norm1(x))
        normalized_features = self.ln1(in_features)
        if self.pos_encoding == "rope":
            attended_features = self.attn(normalized_features, token_positions, attention_mask)
        else:
            attended_features = self.attn(normalized_features)
        residual_features = in_features + attended_features

        # z = y + FFN(Norm2(y))
        normalized_features = self.ln2(residual_features)
        feedforward_features = self.ffn(normalized_features)
        feedforward_features = apply_tap(self.tap, "mlp_output", feedforward_features)
        output_features = residual_features + feedforward_features
        output_features = apply_tap(self.tap, "residual_stream", output_features)

        return output_features