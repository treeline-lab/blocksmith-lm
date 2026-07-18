"""LSTM language model with per-step state access.

The control architecture for the state-dynamics experiments. Runs LSTMCells in
an explicit time loop instead of nn.LSTM so that hidden and cell states are
available for probing and can be overwritten mid-sequence, matching the state
hook contract of DeltaRuleAttention (here the hook receives and returns the
(h, c) pair for one layer).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from jaxtyping import Int
from torch import Tensor

from blocksmith_lm.embedding import Embedding
from blocksmith_lm.linear import Linear

# Called with (position, (h, c)) after the update at that position; h and c
# have shape (batch, d_model). Return a replacement pair or None.
LSTMStateHook = Callable[[int, tuple[Tensor, Tensor]], tuple[Tensor, Tensor] | None]


class LSTMLM(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        d_model: int,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.d_model = d_model
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.cells = nn.ModuleList([
            nn.LSTMCell(d_model, d_model, device=device, dtype=dtype) for _ in range(num_layers)
        ])
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(
        self,
        in_indices: Int[Tensor, " batch seq"],
        state_hooks: dict[int, LSTMStateHook] | None = None,
        store_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """With store_states, returns (logits, hiddens) where hiddens is one
        (batch, seq, d_model) tensor of h states per layer."""
        batch, seq = in_indices.shape
        x = self.token_embeddings(in_indices)
        h = [x.new_zeros(batch, self.d_model) for _ in self.cells]
        c = [x.new_zeros(batch, self.d_model) for _ in self.cells]
        outputs = []
        hiddens = [[] for _ in self.cells] if store_states else None
        for i in range(seq):
            step_input = x[:, i]
            for layer, cell in enumerate(self.cells):
                h[layer], c[layer] = cell(step_input, (h[layer], c[layer]))
                hook = state_hooks.get(layer) if state_hooks else None
                if hook is not None:
                    replacement = hook(i, (h[layer], c[layer]))
                    if replacement is not None:
                        h[layer], c[layer] = replacement
                if store_states:
                    hiddens[layer].append(h[layer])
                step_input = h[layer]
            outputs.append(step_input)
        logits = self.lm_head(torch.stack(outputs, dim=1))
        if store_states:
            return logits, [torch.stack(layer_hiddens, dim=1) for layer_hiddens in hiddens]
        return logits
