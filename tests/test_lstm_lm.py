import torch

from blocksmith_lm.lstm_lm import LSTMLM
from tests.common import assert_tensors_close


def _make_model():
    torch.manual_seed(2)
    return LSTMLM(vocab_size=9, num_layers=2, d_model=16)


def test_forward_shapes_and_stored_hiddens():
    model = _make_model()
    tokens = torch.randint(0, 9, (3, 6))
    logits, hiddens = model(tokens, store_states=True)
    assert logits.shape == (3, 6, 9)
    assert len(hiddens) == 2
    for layer_hiddens in hiddens:
        assert layer_hiddens.shape == (3, 6, 16)


def test_matches_cudnn_lstm():
    # The explicit LSTMCell loop must agree with nn.LSTM given shared weights;
    # the loop only exists to expose per-step state.
    model = _make_model()
    reference = torch.nn.LSTM(16, 16, num_layers=2, batch_first=True)
    for layer, cell in enumerate(model.cells):
        getattr(reference, f"weight_ih_l{layer}").data = cell.weight_ih.data.clone()
        getattr(reference, f"weight_hh_l{layer}").data = cell.weight_hh.data.clone()
        getattr(reference, f"bias_ih_l{layer}").data = cell.bias_ih.data.clone()
        getattr(reference, f"bias_hh_l{layer}").data = cell.bias_hh.data.clone()
    tokens = torch.randint(0, 9, (2, 5))
    embedded = model.token_embeddings(tokens)
    expected, _ = reference(embedded)
    _, hiddens = model(tokens, store_states=True)
    assert_tensors_close(hiddens[-1], expected, atol=1e-5)


def test_state_hook_transplant_determines_suffix_behavior():
    model = _make_model()
    generator = torch.Generator().manual_seed(4)
    prefix_a = torch.randint(0, 9, (2, 4), generator=generator)
    prefix_b = torch.randint(0, 9, (2, 4), generator=generator)
    suffix = torch.randint(0, 9, (2, 4), generator=generator)
    p = 3
    transplant_h = torch.randn(2, 16, generator=generator)
    transplant_c = torch.randn(2, 16, generator=generator)

    def hook(position, state):
        return (transplant_h, transplant_c) if position == p else None

    hooks = {layer: hook for layer in range(2)}
    logits_a = model(torch.cat([prefix_a, suffix], dim=1), state_hooks=hooks)
    logits_b = model(torch.cat([prefix_b, suffix], dim=1), state_hooks=hooks)
    assert_tensors_close(logits_a[:, p + 1 :], logits_b[:, p + 1 :], atol=1e-5)
