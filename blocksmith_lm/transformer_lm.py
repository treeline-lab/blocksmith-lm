import torch
import torch.nn as nn
from blocksmith_lm.embedding import Embedding
from blocksmith_lm.transformer_block import TransformerBlock
from blocksmith_lm.rmsnorm import RMSNorm
from blocksmith_lm.linear import Linear
from jaxtyping import Bool, Int, Float
from torch import Tensor

class TransformerLM(nn.Module):

    def __init__(self, vocab_size: int, context_length: int, num_layers: int, d_model: int, num_heads: int, d_ff: int, theta: float, device: torch.device = None, dtype: torch.dtype = None, pos_encoding: str = "rope", use_alibi: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.pos_encoding = pos_encoding
        self.use_alibi = use_alibi
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        if pos_encoding == "learned":
            self.position_embeddings = nn.Embedding(context_length, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, context_length, theta, device=device, dtype=dtype, pos_encoding=pos_encoding, use_alibi=use_alibi) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def _apply_padding_mask(
        self,
        x: Float[Tensor, " batch_size sequence_length d_model"],
        attention_mask: Bool[Tensor, " batch_size sequence_length"] | None,
    ) -> Float[Tensor, " batch_size sequence_length d_model"]:
        """Apply mask to ensure padding positions are not attended to"""
        if attention_mask is None:
            return x
        return x.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        in_indices: Int[Tensor, " batch_size sequence_length"],
        token_positions: Int[Tensor, " batch_size sequence_length"] | None = None,
        attention_mask: Bool[Tensor, " batch_size sequence_length"] | None = None,
    ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
        x = self.token_embeddings(in_indices)
        if self.pos_encoding == "learned":
            positions = torch.arange(in_indices.shape[-1], device=in_indices.device, dtype=torch.long)
            x = x + self.position_embeddings(positions)
        x = self._apply_padding_mask(x, attention_mask)
        for layer in self.layers:
            x = layer(x, token_positions, attention_mask)
            x = self._apply_padding_mask(x, attention_mask)
        x = self.ln_final(x)
        x = self._apply_padding_mask(x, attention_mask)
        return self.lm_head(x)