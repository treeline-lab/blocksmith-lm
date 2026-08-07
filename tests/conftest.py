import pytest
import torch


@pytest.fixture(autouse=True)
def torch_seed():
    torch.manual_seed(0)


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def d_model():
    return 32


@pytest.fixture
def n_heads():
    return 2


@pytest.fixture
def d_head(d_model, n_heads):
    return d_model // n_heads


@pytest.fixture
def d_ff():
    return 64


@pytest.fixture
def batch_size():
    return 2


@pytest.fixture
def seq_len():
    return 8


@pytest.fixture
def vocab_size():
    return 128


@pytest.fixture
def context_length():
    return 16


@pytest.fixture
def theta():
    return 10000.0


@pytest.fixture
def in_features(batch_size, seq_len, d_model):
    return torch.randn(
        batch_size, seq_len, d_model, generator=torch.Generator().manual_seed(0)
    )


@pytest.fixture
def token_ids(batch_size, seq_len, vocab_size):
    return torch.randint(
        0, vocab_size, (batch_size, seq_len), generator=torch.Generator().manual_seed(1)
    )


@pytest.fixture
def q(batch_size, seq_len, d_model):
    return torch.randn(
        batch_size, seq_len, d_model, generator=torch.Generator().manual_seed(2)
    )


@pytest.fixture
def k(batch_size, seq_len, d_model):
    return torch.randn(
        batch_size, seq_len, d_model, generator=torch.Generator().manual_seed(3)
    )


@pytest.fixture
def v(batch_size, seq_len, d_model):
    return torch.randn(
        batch_size, seq_len, d_model, generator=torch.Generator().manual_seed(4)
    )


@pytest.fixture
def causal_mask(seq_len):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))


@pytest.fixture
def pos_ids(seq_len):
    return torch.arange(seq_len, dtype=torch.long)
