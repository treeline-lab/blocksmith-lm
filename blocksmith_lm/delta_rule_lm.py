"""Decoder-only language model over delta-rule attention blocks.

Covers DeltaNet (gate_mode="none"), Gated DeltaNet ("scalar"), and KDA
("channel"); beta_max=2.0 gives the negative-eigenvalue variants and
num_householder>1 gives DeltaProduct. No positional encoding: order comes from
the recurrence itself. Sequences are assumed unpadded — bucket by length
upstream rather than masking.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Int
from torch import Tensor

from blocksmith_lm.delta_rule_attention import StateHook
from blocksmith_lm.delta_rule_block import DeltaRuleBlock
from blocksmith_lm.embedding import Embedding
from blocksmith_lm.linear import Linear
from blocksmith_lm.rmsnorm import RMSNorm


class DeltaRuleLM(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        gate_mode: str = "none",
        beta_max: float = 1.0,
        num_householder: int = 1,
        use_short_conv: bool = True,
        gate_quantization: str = "none",
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.gate_mode = gate_mode
        self.beta_max = beta_max
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            DeltaRuleBlock(
                d_model, num_heads, d_ff,
                gate_mode=gate_mode, beta_max=beta_max, num_householder=num_householder,
                use_short_conv=use_short_conv, gate_quantization=gate_quantization,
                device=device, dtype=dtype,
            )
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(
        self,
        in_indices: Int[Tensor, " batch seq"],
        state_hooks: dict[int, StateHook] | None = None,
        store_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """state_hooks maps layer index -> hook; see DeltaRuleAttention.StateHook.

        With store_states, returns (logits, memories) where memories is one
        (batch, heads, seq, d_k, d_v) tensor per layer.
        """
        x = self.token_embeddings(in_indices)
        all_states = [] if store_states else None
        for index, layer in enumerate(self.layers):
            hook = state_hooks.get(index) if state_hooks else None
            result = layer(x, state_hook=hook, store_states=store_states)
            if store_states:
                x, states = result
                all_states.append(states)
            else:
                x = result
        logits = self.lm_head(self.ln_final(x))
        if store_states:
            return logits, all_states
        return logits
