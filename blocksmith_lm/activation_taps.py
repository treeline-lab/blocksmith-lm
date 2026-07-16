"""Optional taps for observing or rewriting intermediate activations.

A tap is a callable that receives a site name and the tensor produced at that
site, and returns either a replacement tensor or None to leave the value
untouched. Modules that support tapping expose a ``tap`` attribute (default
None); when it is unset the forward pass is unchanged.

Taps exist so research code built on this library (precision perturbation,
noise injection, activation logging) can reach intermediate tensors without
forking the model code. Sites are placed on the tensors themselves, not on
module boundaries, so they cover values that PyTorch forward hooks cannot see
(attention logits, softmax weights, the RoPE tables).
"""

import torch
import torch.nn as nn
from typing import Callable

Tap = Callable[[str, torch.Tensor], torch.Tensor | None]

# Every site name emitted by the model code, in forward-pass order.
TAP_SITES = (
    "rope_cos",           # cos table rows gathered for this call, RotaryPositionalEmbedding
    "rope_sin",           # sin table rows gathered for this call, RotaryPositionalEmbedding
    "q_post_rope",        # per-head queries after RoPE, MultiheadSelfAttentionWithRoPE
    "k_post_rope",        # per-head keys after RoPE, MultiheadSelfAttentionWithRoPE
    "value_vectors",      # per-head values, MultiheadSelfAttentionWithRoPE
    "attention_logits",   # scaled (and bias-added) QK^T before masking, scaled_dot_product_attention
    "softmax_output",     # normalized attention weights, scaled_dot_product_attention
    "attention_output",   # attention result after the output projection
    "mlp_output",         # feedforward result before the residual add, TransformerBlock
    "residual_stream",    # block output after the second residual add, TransformerBlock
)


def apply_tap(tap: Tap | None, site: str, value: torch.Tensor) -> torch.Tensor:
    """Run ``tap`` at ``site`` if one is installed; otherwise return ``value`` unchanged."""
    if tap is None:
        return value
    result = tap(site, value)
    return value if result is None else result


def set_tap(model: nn.Module, tap: Tap | None) -> None:
    """Install ``tap`` on every submodule of ``model`` that supports tapping.

    Pass None to remove previously installed taps. To tap a subset of layers,
    set the ``tap`` attribute on the individual modules instead.
    """
    for module in model.modules():
        if hasattr(module, "tap"):
            module.tap = tap
