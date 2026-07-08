import torch
import torch.nn as nn
from blocksmith_lm.embedding import Embedding
from blocksmith_lm.swiglu import SwiGLU
from blocksmith_lm.rmsnorm import RMSNorm
from blocksmith_lm.linear import Linear
from jaxtyping import Bool, Int, Float
from torch import Tensor

class MLPLM(nn.Module):

    def __init__(self, vocab_size: int, context_length: int, num_layers: int, d_model: int, d_ff: int, device: torch.device = None, dtype: torch.dtype = None):
        """ MLP Language Model (Multi-Layer Perceptron) with position embeddings and padding mask -- no attention; Each position is independent through the MLP stack """
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.position_embeddings = nn.Embedding(context_length, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([MLPBlock(d_model, d_ff, device=device, dtype=dtype) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def _apply_padding_mask(
        self,
        x: Float[Tensor, " batch_size sequence_length d_model"],
        attention_mask: Bool[Tensor, " batch_size sequence_length"] | None,
    ) -> Float[Tensor, " batch_size sequence_length d_model"]:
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
        positions = torch.arange(in_indices.shape[-1], device=in_indices.device, dtype=torch.long)
        x = x + self.position_embeddings(positions)
        x = self._apply_padding_mask(x, attention_mask)
        for layer in self.layers:
            x = layer(x)
            x = self._apply_padding_mask(x, attention_mask)
        x = self.ln_final(x)
        x = self._apply_padding_mask(x, attention_mask)
        return self.lm_head(x)

class MLPBlock(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.ln = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Float[Tensor, " batch_size sequence_length d_model"]):
        return x + self.ffn(self.ln(x))