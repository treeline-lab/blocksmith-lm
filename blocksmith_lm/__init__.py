"""BlocksmithLM: a small, from-scratch decoder-only transformer language model.

This module re-exports the stable, public surface of the package so callers can
write, e.g. ``from blocksmith_lm import TransformerLM`` instead of reaching into
internal module paths. The deep module paths (e.g.
``from blocksmith_lm.transformer_lm import TransformerLM``) remain valid and
unchanged; these re-exports are purely additive.
"""

import importlib.metadata

try:
    __version__ = importlib.metadata.version("blocksmith-lm")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"

# Models
from blocksmith_lm.transformer_lm import TransformerLM
from blocksmith_lm.looped_transformer_lm import LoopedTransformerLM
from blocksmith_lm.mlp_lm import MLPLM

# Activation taps
from blocksmith_lm.activation_taps import TAP_SITES, apply_tap, set_tap

# Model components
from blocksmith_lm.transformer_block import TransformerBlock
from blocksmith_lm.multihead_self_attention import MultiheadSelfAttention
from blocksmith_lm.multihead_self_attention_with_rope import MultiheadSelfAttentionWithRoPE
from blocksmith_lm.rotary_positional_embedding import RotaryPositionalEmbedding
from blocksmith_lm.scaled_dot_product_attention import scaled_dot_product_attention
from blocksmith_lm.embedding import Embedding
from blocksmith_lm.linear import Linear
from blocksmith_lm.rmsnorm import RMSNorm
from blocksmith_lm.swiglu import SwiGLU
from blocksmith_lm.softmax import softmax

# Tokenization
from blocksmith_lm.tokenizer import Tokenizer
from blocksmith_lm.train_bpe import train_bpe

# DFA task machinery
from blocksmith_lm.dfa import DFA, ends_with_dfa, mod_k_dfa, no_pattern_dfa
from blocksmith_lm.dfa_sampling import (
    generate_balanced_dataset,
    generate_sample,
    pack_sample,
    split_train_valid,
)

# Optimization and training utilities
from blocksmith_lm.adamw import AdamW
from blocksmith_lm.sgd import SGD
from blocksmith_lm.learning_rate_scheduler import get_lr_cosine_schedule
from blocksmith_lm.gradient_clipping import gradient_clipping
from blocksmith_lm.cross_entropy_loss import cross_entropy_loss
from blocksmith_lm.data_loading import data_loading

# Checkpointing
from blocksmith_lm.checkpoint import save_checkpoint, load_checkpoint

# Inference
from blocksmith_lm.decode import decode_tokens

# Programmatic training / inference entry points live in the (heavy) CLI module
# blocksmith_lm.llm. They are imported lazily via module __getattr__ below so that
# `import blocksmith_lm` stays light and running `python -m blocksmith_lm.llm`
# doesn't trigger the package to re-import that module before it executes as main.
_LAZY_LLM_EXPORTS = frozenset({
    "build_language_model",
    "train_model",
    "generate_completion",
    "load_model",
    "LoadedModel",
})


def __getattr__(name):
    if name in _LAZY_LLM_EXPORTS:
        import blocksmith_lm.llm as _llm

        return getattr(_llm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_LLM_EXPORTS))

__all__ = [
    "__version__",
    # Models
    "TransformerLM",
    "LoopedTransformerLM",
    "MLPLM",
    # Activation taps
    "TAP_SITES",
    "apply_tap",
    "set_tap",
    # Model components
    "TransformerBlock",
    "MultiheadSelfAttention",
    "MultiheadSelfAttentionWithRoPE",
    "RotaryPositionalEmbedding",
    "scaled_dot_product_attention",
    "Embedding",
    "Linear",
    "RMSNorm",
    "SwiGLU",
    "softmax",
    # Tokenization
    "Tokenizer",
    "train_bpe",
    # Optimization and training utilities
    "AdamW",
    "SGD",
    "get_lr_cosine_schedule",
    "gradient_clipping",
    "cross_entropy_loss",
    "data_loading",
    # Checkpointing
    "save_checkpoint",
    "load_checkpoint",
    # Inference
    "decode_tokens",
    # Programmatic entry points
    "build_language_model",
    "train_model",
    "generate_completion",
    "load_model",
    "LoadedModel",
]
