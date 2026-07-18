import torch

from blocksmith_lm.delta_rule_attention import DeltaRuleAttention, delta_rule_scan
from tests.common import assert_tensors_close


def _naive_reference(q, k, v, beta, alpha=None):
    """Recurrence written with explicit transition matrices, float64, no batching tricks."""
    batch, heads, seq, householders, d_k = k.shape
    d_v = v.shape[-1]
    outputs = torch.zeros(batch, heads, seq, d_v, dtype=torch.float64)
    states = torch.zeros(batch, heads, seq, d_k, d_v, dtype=torch.float64)
    identity = torch.eye(d_k, dtype=torch.float64)
    for b in range(batch):
        for h in range(heads):
            S = torch.zeros(d_k, d_v, dtype=torch.float64)
            for t in range(seq):
                if alpha is not None:
                    a = alpha[b, h, t]
                    decay = torch.diag(a.expand(d_k) if a.dim() == 0 else a).to(torch.float64)
                    S = decay @ S
                for j in range(householders):
                    k_t = k[b, h, t, j].to(torch.float64)
                    v_t = v[b, h, t, j].to(torch.float64)
                    b_t = beta[b, h, t, j].to(torch.float64)
                    S = (identity - b_t * torch.outer(k_t, k_t)) @ S + b_t * torch.outer(k_t, v_t)
                states[b, h, t] = S
                outputs[b, h, t] = S.T @ q[b, h, t].to(torch.float64)
    return outputs, states


def _random_inputs(gate_mode, householders=1, batch=2, heads=2, seq=7, d_k=5, d_v=5, beta_max=1.0):
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(batch, heads, seq, d_k, generator=generator, dtype=torch.float64)
    k = torch.randn(batch, heads, seq, householders, d_k, generator=generator, dtype=torch.float64)
    k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn(batch, heads, seq, householders, d_v, generator=generator, dtype=torch.float64)
    beta = beta_max * torch.rand(batch, heads, seq, householders, generator=generator, dtype=torch.float64)
    if gate_mode == "scalar":
        alpha = torch.rand(batch, heads, seq, generator=generator, dtype=torch.float64)
    elif gate_mode == "channel":
        alpha = torch.rand(batch, heads, seq, d_k, generator=generator, dtype=torch.float64)
    else:
        alpha = None
    return q, k, v, beta, alpha


def test_scan_matches_naive_reference_all_gate_modes():
    for gate_mode in ("none", "scalar", "channel"):
        q, k, v, beta, alpha = _random_inputs(gate_mode)
        out, states = delta_rule_scan(q, k, v, beta, alpha, store_states=True)
        expected_out, expected_states = _naive_reference(q, k, v, beta, alpha)
        assert_tensors_close(out, expected_out, atol=1e-10)
        assert_tensors_close(states, expected_states, atol=1e-10)


def test_scan_matches_naive_reference_householder_products():
    q, k, v, beta, alpha = _random_inputs("channel", householders=2, beta_max=2.0)
    out, states = delta_rule_scan(q, k, v, beta, alpha, store_states=True)
    expected_out, expected_states = _naive_reference(q, k, v, beta, alpha)
    assert_tensors_close(out, expected_out, atol=1e-10)
    assert_tensors_close(states, expected_states, atol=1e-10)


def test_channel_gate_with_equal_channels_reduces_to_scalar_gate():
    q, k, v, beta, alpha = _random_inputs("scalar")
    channel_alpha = alpha[..., None].expand(*alpha.shape, k.shape[-1])
    assert_tensors_close(
        delta_rule_scan(q, k, v, beta, alpha),
        delta_rule_scan(q, k, v, beta, channel_alpha),
        atol=1e-12,
    )


def test_unit_gate_reduces_to_ungated():
    q, k, v, beta, _ = _random_inputs("none")
    ones = torch.ones(q.shape[0], q.shape[1], q.shape[2], dtype=torch.float64)
    assert_tensors_close(
        delta_rule_scan(q, k, v, beta, None),
        delta_rule_scan(q, k, v, beta, ones),
        atol=1e-12,
    )


def test_transition_eigenvalues_stay_in_unit_disc_for_wide_beta():
    # With unit-norm k and beta in (0,2), (I - beta k k^T) diag(alpha) must have
    # spectrum inside [-1, 1]; this is the eigenvalue plumbing the negative-
    # eigenvalue arm relies on.
    _, k, _, beta, alpha = _random_inputs("channel", beta_max=2.0)
    d_k = k.shape[-1]
    identity = torch.eye(d_k, dtype=torch.float64)
    for t in range(k.shape[2]):
        k_t = k[0, 0, t, 0]
        transition = (identity - beta[0, 0, t, 0] * torch.outer(k_t, k_t)) @ torch.diag(alpha[0, 0, t])
        magnitudes = torch.linalg.eigvals(transition).abs()
        assert magnitudes.max().item() <= 1.0 + 1e-9


def test_state_hook_transplant_determines_suffix_behavior():
    # After overwriting S at position p, outputs beyond p must depend only on
    # the suffix inputs, not the prefix. This is the mechanics behind the
    # causal-substitution experiments.
    gate_mode = "channel"
    q1, k1, v1, beta1, alpha1 = _random_inputs(gate_mode)
    generator = torch.Generator().manual_seed(11)
    q2 = torch.randn_like(q1)
    k2 = torch.nn.functional.normalize(torch.randn_like(k1), dim=-1)
    v2 = torch.randn_like(v1)
    p = 3
    # Same suffix on both runs, different prefixes.
    for tensor_pair in ((q1, q2), (k1, k2), (v1, v2)):
        tensor_pair[1][:, :, p:] = tensor_pair[0][:, :, p:]
    transplant = torch.randn(q1.shape[0], q1.shape[1], k1.shape[-1], v1.shape[-1], generator=generator, dtype=torch.float64)

    def hook(position, state):
        return transplant if position == p else None

    out1 = delta_rule_scan(q1, k1, v1, beta1, alpha1, state_hook=hook)
    out2 = delta_rule_scan(q2, k2, v2, beta1, alpha1, state_hook=hook)
    assert_tensors_close(out1[:, :, p:], out2[:, :, p:], atol=1e-10)
    assert not torch.allclose(out1[:, :, :p], out2[:, :, :p])


def test_module_forward_shapes_states_and_gradients():
    torch.manual_seed(0)
    for gate_mode in ("none", "scalar", "channel"):
        module = DeltaRuleAttention(d_model=16, num_heads=2, gate_mode=gate_mode, beta_max=2.0)
        x = torch.randn(3, 6, 16, requires_grad=True)
        out, states = module(x, store_states=True)
        assert out.shape == (3, 6, 16)
        assert states.shape == (3, 2, 6, 8, 8)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_snap_gate_saturates_forward_and_passes_gradient():
    module = DeltaRuleAttention(d_model=8, num_heads=1, gate_mode="scalar", gate_quantization="snap")
    raw = torch.tensor([[0.0, 6.0, -6.0, 17.0]], requires_grad=True)
    gate = module._gate(raw)
    assert gate[0, 1].item() == 1.0  # sigmoid(6) ~ 0.9975 snaps to exactly 1
    assert gate[0, 3].item() == 1.0
    assert gate[0, 0].item() == 0.5
    assert gate[0, 2].item() < 0.01
    gate.sum().backward()
    # Straight-through: the gradient is the sigmoid's, nonzero even where snapped.
    assert raw.grad[0, 1].item() > 0.0
    assert raw.grad[0, 0].item() > 0.2
