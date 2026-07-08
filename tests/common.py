from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

TESTDATA_PATH = (pathlib.Path(__file__).resolve().parent) / "testdata"
CORPUS_PATH = TESTDATA_PATH / "corpus"
BPE_PATH = TESTDATA_PATH / "bpe"


def assert_tensors_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(),
        expected.detach().cpu().numpy(),
        atol=atol,
        rtol=rtol,
    )


def load_microstories_golden() -> dict[str, Any]:
    path = BPE_PATH / "microstories_golden.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _token_bytes(value: str | list[int]) -> bytes:
    if isinstance(value, list):
        return bytes(value)
    return value.encode("utf-8")


def golden_vocab_and_merges(golden: dict[str, Any]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab = {int(k): _token_bytes(v) for k, v in golden["vocab"].items()}
    merges = [(_token_bytes(a), _token_bytes(b)) for a, b in golden["merges"]]
    return vocab, merges


def pytorch_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight)


def pytorch_embedding(token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.embedding(token_ids, weight)


def pytorch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    d_model = weight.shape[0]
    layer = nn.RMSNorm(d_model, eps=eps)
    layer.weight.data = weight
    return layer(x)


def pytorch_sdpa_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Reference causal SDPA using torch.nn.functional.scaled_dot_product_attention."""
    if q.ndim == 3:
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return out.squeeze(1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def pytorch_multihead_self_attention(
    in_features: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    q = F.linear(in_features, q_weight)
    k = F.linear(in_features, k_weight)
    v = F.linear(in_features, v_weight)
    q = rearrange(q, "b s (h d) -> b h s d", h=num_heads)
    k = rearrange(k, "b s (h d) -> b h s d", h=num_heads)
    v = rearrange(v, "b s (h d) -> b h s d", h=num_heads)
    attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attended = rearrange(attended, "b h s d -> b s (h d)")
    return F.linear(attended, o_weight)
