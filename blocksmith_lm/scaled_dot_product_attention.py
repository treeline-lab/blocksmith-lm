import torch
from jaxtyping import Float, Bool
from torch import Tensor
from einops import einsum
from blocksmith_lm.activation_taps import Tap, apply_tap

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
    bias: Float[Tensor, " ... queries keys"] | None = None,
    tap: Tap | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """Attention(Q,K,V) = softmax(QK^T / sqrt(d_k) + bias) V with optional boolean mask."""

    QK = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys")
    d_k = Q.shape[-1]
    QK = QK / torch.sqrt(torch.tensor(d_k, device=Q.device, dtype=Q.dtype))

    if bias is not None:
        QK = QK + bias

    # Tapped before masking so the mask fill value is never rewritten.
    QK = apply_tap(tap, "attention_logits", QK)

    row_valid = None
    if mask is not None:
        # -1e4 not -inf: all-masked rows stay differentiable
        QK = QK.masked_fill(~mask, -1e4)
        row_valid = mask.any(dim=-1, keepdim=True)

    # Stable softmax (equivalent to F.softmax when rows have at least one valid key).
    QK = QK - QK.max(dim=-1, keepdim=True).values
    weights = torch.exp(QK)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Tapped before row_valid so fully masked rows stay zero.
    weights = apply_tap(tap, "softmax_output", weights)

    if row_valid is not None:
        weights = weights * row_valid

    out = einsum(weights, V, "... queries keys, ... keys d_v -> ... queries d_v")
    if row_valid is not None:
        out = out * row_valid
    return out
