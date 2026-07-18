import torch

from blocksmith_lm.delta_rule_lm import DeltaRuleLM
from tests.common import assert_tensors_close


def _make_model(gate_mode="channel", **overrides):
    torch.manual_seed(3)
    config = dict(vocab_size=11, num_layers=2, d_model=16, num_heads=2, d_ff=32,
                  gate_mode=gate_mode, beta_max=1.0)
    config.update(overrides)
    return DeltaRuleLM(**config)


def test_forward_shapes_and_determinism():
    model = _make_model()
    tokens = torch.randint(0, 11, (4, 9), generator=torch.Generator().manual_seed(5))
    logits = model(tokens)
    assert logits.shape == (4, 9, 11)
    assert_tensors_close(logits, model(tokens), atol=0.0)


def test_store_states_returns_one_tensor_per_layer():
    model = _make_model()
    tokens = torch.randint(0, 11, (2, 7))
    logits, states = model(tokens, store_states=True)
    assert logits.shape == (2, 7, 11)
    assert len(states) == 2
    for layer_states in states:
        assert layer_states.shape == (2, 2, 7, 8, 8)


def test_state_hook_changes_downstream_logits_only():
    model = _make_model()
    tokens = torch.randint(0, 11, (2, 8))
    baseline = model(tokens)
    p = 4

    def zero_state(position, state):
        return torch.zeros_like(state) if position == p else None

    intervened = model(tokens, state_hooks={0: zero_state})
    assert_tensors_close(intervened[:, :p], baseline[:, :p], atol=1e-6)
    assert not torch.allclose(intervened[:, p:], baseline[:, p:])


def test_training_step_reduces_loss():
    model = _make_model(gate_mode="scalar")
    tokens = torch.randint(0, 11, (8, 10), generator=torch.Generator().manual_seed(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        logits = model(tokens[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, model.vocab_size), tokens[:, 1:].reshape(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
