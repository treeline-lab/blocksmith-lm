"""Sequential delta-rule attention with configurable decay gating.

One module covers the DeltaNet family used in the state-dynamics experiments,
so the architectures differ only in the gate configuration, never in code path:

    gate_mode="none"     DeltaNet        S_t = (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T
    gate_mode="scalar"   Gated DeltaNet  S_t = (I - b_t k_t k_t^T) a_t S_{t-1} + b_t k_t v_t^T
    gate_mode="channel"  KDA             a_t in (0,1)^{d_k}, one decay per key channel

``beta_max=2.0`` widens b_t to (0,2), which puts the eigenvalues of
(I - b k k^T) in (-1, 1] for unit-norm k (the Grazzi et al. negative-eigenvalue
regime). ``num_householder=n`` applies n delta updates per token (DeltaProduct).

The recurrence runs step by step on purpose so a state hook can read or
overwrite S_t at every position, which is what the probing and
causal-substitution experiments need. Use the chunked kernels in
flash-linear-attention when you want throughput instead of access.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor

from blocksmith_lm.linear import Linear

# Called with (position, memory) after the write at that position; memory has
# shape (batch, heads, d_k, d_v). Return a replacement tensor to overwrite the
# state the model carries forward, or None to leave it untouched. Same contract
# shape as blocksmith_lm.activation_taps, but with the position made explicit
# because interventions are position-targeted.
StateHook = Callable[[int, Tensor], Tensor | None]

# Decay gates start at sigmoid(4) ~ 0.982: memory is near-persistent at init
# and training has to opt in to forgetting.
_GATE_BIAS_INIT = 4.0


def delta_rule_scan(
    q: Float[Tensor, " batch heads seq d_k"],
    k: Float[Tensor, " batch heads seq householders d_k"],
    v: Float[Tensor, " batch heads seq householders d_v"],
    beta: Float[Tensor, " batch heads seq householders"],
    alpha: Tensor | None = None,
    state_hook: StateHook | None = None,
    store_states: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run the gated delta-rule recurrence and read it out with q.

    alpha is None (no decay), (batch, heads, seq) for a scalar gate, or
    (batch, heads, seq, d_k) for a channel-wise gate. Decay is applied once per
    position, before the first delta update. Returns outputs of shape
    (batch, heads, seq, d_v); with store_states, also the post-write memories
    stacked to (batch, heads, seq, d_k, d_v).
    """
    batch, heads, seq, householders, d_k = k.shape
    d_v = v.shape[-1]
    S = k.new_zeros(batch, heads, d_k, d_v)
    outputs = []
    states = [] if store_states else None
    for i in range(seq):
        if alpha is not None:
            decay = alpha[:, :, i]
            if decay.dim() == 2:  # scalar gate -> broadcast over key channels
                decay = decay[..., None]
            S = S * decay[..., None]
        for j in range(householders):
            k_ij = k[:, :, i, j]
            v_ij = v[:, :, i, j]
            b_ij = beta[:, :, i, j, None]
            prediction = einsum(S, k_ij, "b h dk dv, b h dk -> b h dv")
            S = S + einsum(k_ij, b_ij * (v_ij - prediction), "b h dk, b h dv -> b h dk dv")
        if state_hook is not None:
            replacement = state_hook(i, S)
            if replacement is not None:
                S = replacement
        if store_states:
            states.append(S)
        outputs.append(einsum(S, q[:, :, i], "b h dk dv, b h dk -> b h dv"))
    out = torch.stack(outputs, dim=2)
    if store_states:
        return out, torch.stack(states, dim=2)
    return out


class DeltaRuleAttention(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        gate_mode: str = "none",
        beta_max: float = 1.0,
        num_householder: int = 1,
        use_short_conv: bool = True,
        conv_size: int = 4,
        gate_quantization: str = "none",
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        if gate_mode not in ("none", "scalar", "channel"):
            raise ValueError(f"unknown gate_mode {gate_mode!r}")
        if gate_quantization not in ("none", "bfloat16", "snap"):
            raise ValueError(f"unknown gate_quantization {gate_quantization!r}")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.gate_mode = gate_mode
        self.beta_max = beta_max
        self.num_householder = num_householder
        self.use_short_conv = use_short_conv
        self.gate_quantization = gate_quantization

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, num_householder * d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, num_householder * d_model, device=device, dtype=dtype)
        self.beta_proj = Linear(d_model, num_householder * num_heads, device=device, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        if gate_mode == "scalar":
            self.alpha_proj = Linear(d_model, num_heads, device=device, dtype=dtype)
            self.alpha_bias = nn.Parameter(torch.full((num_heads,), _GATE_BIAS_INIT, device=device, dtype=dtype))
        elif gate_mode == "channel":
            self.alpha_proj = Linear(d_model, d_model, device=device, dtype=dtype)
            self.alpha_bias = nn.Parameter(torch.full((d_model,), _GATE_BIAS_INIT, device=device, dtype=dtype))

        if use_short_conv:
            self.q_conv = self._make_conv(d_model, conv_size, device, dtype)
            self.k_conv = self._make_conv(num_householder * d_model, conv_size, device, dtype)
            self.v_conv = self._make_conv(num_householder * d_model, conv_size, device, dtype)

    @staticmethod
    def _make_conv(channels: int, conv_size: int, device, dtype) -> nn.Conv1d:
        # Depthwise causal conv; the left padding is trimmed in _feature below.
        return nn.Conv1d(
            channels, channels, conv_size,
            groups=channels, padding=conv_size - 1, bias=False,
            device=device, dtype=dtype,
        )

    def _feature(self, x: Tensor, conv: nn.Conv1d | None) -> Tensor:
        seq_len = x.shape[1]
        if conv is not None:
            x = conv(x.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        return F.silu(x)

    # Snap threshold: sigmoid(5.3) ~ 0.995, the logit region trained gates
    # actually reach before the loss gradient dies.
    _SNAP_THRESHOLD = 0.995

    def _gate(self, raw: Tensor) -> Tensor:
        """Sigmoid with optional saturation handling.

        In fp32 a sigmoid saturates to exactly 1 only near logit 17, which
        gradient descent does not reach once the training lengths are fit; the
        eigenvalue-(-1) constructions (beta = 2) are then only approached and
        the state decays over long rollouts. "bfloat16" rounds the gate
        through bf16 (saturation near logit 6, the finite-precision
        convention of the expressivity results). "snap" clamps any gate above
        0.995 to exactly 1 with a straight-through gradient, so saturation is
        reachable at the logits trained models do attain. Both are
        gradient-transparent.
        """
        gate = torch.sigmoid(raw)
        if self.gate_quantization == "bfloat16":
            gate = gate.to(torch.bfloat16).to(raw.dtype)
        elif self.gate_quantization == "snap":
            snapped = torch.where(gate > self._SNAP_THRESHOLD, torch.ones_like(gate), gate)
            gate = gate + (snapped - gate).detach()
        return gate

    def forward(
        self,
        x: Float[Tensor, " batch seq d_model"],
        state_hook: StateHook | None = None,
        store_states: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """With store_states, returns (output, memories); otherwise output alone.

        Memories come back as (batch, heads, seq, d_k, d_v) — at seq 2048 and
        head_dim 64 that is 16 MB per batch element and head, so probe with
        small batches.
        """
        q = self._feature(self.q_proj(x), self.q_conv if self.use_short_conv else None)
        k = self._feature(self.k_proj(x), self.k_conv if self.use_short_conv else None)
        v = self._feature(self.v_proj(x), self.v_conv if self.use_short_conv else None)

        q = F.normalize(rearrange(q, "b t (h d) -> b h t d", h=self.num_heads), dim=-1)
        k = F.normalize(rearrange(k, "b t (n h d) -> b h t n d", n=self.num_householder, h=self.num_heads), dim=-1)
        v = rearrange(v, "b t (n h d) -> b h t n d", n=self.num_householder, h=self.num_heads)
        beta = self.beta_max * self._gate(
            rearrange(self.beta_proj(x), "b t (n h) -> b h t n", n=self.num_householder)
        )

        if self.gate_mode == "scalar":
            alpha = rearrange(self._gate(self.alpha_proj(x) + self.alpha_bias), "b t h -> b h t")
        elif self.gate_mode == "channel":
            alpha = rearrange(self._gate(self.alpha_proj(x) + self.alpha_bias), "b t (h d) -> b h t d", h=self.num_heads)
        else:
            alpha = None

        scanned = delta_rule_scan(q, k, v, beta, alpha, state_hook=state_hook, store_states=store_states)
        out, states = scanned if store_states else (scanned, None)
        out = self.out_proj(rearrange(out, "b h t d -> b t (h d)"))
        if store_states:
            return out, states
        return out
