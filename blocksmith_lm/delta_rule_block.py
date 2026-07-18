"""Pre-norm residual block around DeltaRuleAttention, mirroring TransformerBlock."""

from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from blocksmith_lm.activation_taps import apply_tap
from blocksmith_lm.delta_rule_attention import DeltaRuleAttention, StateHook
from blocksmith_lm.rmsnorm import RMSNorm
from blocksmith_lm.swiglu import SwiGLU


class DeltaRuleBlock(nn.Module):

    def __init__(
        self,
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
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = DeltaRuleAttention(
            d_model, num_heads,
            gate_mode=gate_mode, beta_max=beta_max, num_householder=num_householder,
            use_short_conv=use_short_conv, gate_quantization=gate_quantization,
            device=device, dtype=dtype,
        )
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        self.tap = None  # see blocksmith_lm.activation_taps

    def forward(
        self,
        in_features: Float[Tensor, " batch seq d_model"],
        state_hook: StateHook | None = None,
        store_states: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """With store_states, returns (features, memories); otherwise features alone."""
        attended = self.attn(self.ln1(in_features), state_hook=state_hook, store_states=store_states)
        attended, states = attended if store_states else (attended, None)
        residual = in_features + attended

        feedforward = self.ffn(self.ln2(residual))
        feedforward = apply_tap(self.tap, "mlp_output", feedforward)
        out = residual + feedforward
        out = apply_tap(self.tap, "residual_stream", out)
        if store_states:
            return out, states
        return out
