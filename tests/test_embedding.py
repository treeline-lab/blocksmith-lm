import torch

from blocksmith_lm.embedding import Embedding
from tests.common import assert_tensors_close, pytorch_embedding


def test_embedding_matches_pytorch():
    vocab_size, d_model = 20, 8
    token_ids = torch.tensor([[1, 5, 3], [0, 2, 7]])
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(vocab_size, d_model, generator=generator)
    layer = Embedding(vocab_size, d_model)
    layer.weight.data = weight
    assert_tensors_close(layer(token_ids), pytorch_embedding(token_ids, weight))
