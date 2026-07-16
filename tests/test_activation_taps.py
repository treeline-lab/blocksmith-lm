import torch

from blocksmith_lm import TransformerLM, TAP_SITES, set_tap


def make_model():
    torch.manual_seed(0)
    return TransformerLM(
        vocab_size=32,
        context_length=16,
        num_layers=2,
        d_model=16,
        num_heads=2,
        d_ff=32,
        theta=10000.0,
    )


def make_inputs():
    torch.manual_seed(1)
    return torch.randint(0, 32, (2, 8))


def test_all_sites_fire_in_order():
    model = make_model()
    seen = []

    def recorder(site, value):
        seen.append(site)
        return None

    set_tap(model, recorder)
    model(make_inputs())

    # rope_cos/rope_sin fire twice per layer: once for Q, once for K.
    per_layer = [
        "rope_cos",
        "rope_sin",
        "rope_cos",
        "rope_sin",
        "q_post_rope",
        "k_post_rope",
        "value_vectors",
        "attention_logits",
        "softmax_output",
        "attention_output",
        "mlp_output",
        "residual_stream",
    ]
    assert set(per_layer) == set(TAP_SITES)
    assert seen == per_layer * model.num_layers


def test_none_returning_tap_is_identity():
    model = make_model()
    inputs = make_inputs()
    baseline = model(inputs)

    set_tap(model, lambda site, value: None)
    tapped = model(inputs)

    assert torch.equal(baseline, tapped)


def test_tap_can_rewrite_a_site():
    model = make_model()
    inputs = make_inputs()
    baseline = model(inputs)

    def zero_values(site, value):
        if site == "value_vectors":
            return torch.zeros_like(value)
        return None

    set_tap(model, zero_values)
    perturbed = model(inputs)

    assert not torch.allclose(baseline, perturbed)


def test_set_tap_none_removes_taps():
    model = make_model()
    inputs = make_inputs()
    baseline = model(inputs)

    set_tap(model, lambda site, value: torch.zeros_like(value))
    set_tap(model, None)

    assert torch.equal(baseline, model(inputs))


def test_per_layer_taps_are_independent():
    model = make_model()
    inputs = make_inputs()
    fired = []

    model.layers[0].attn.tap = lambda site, value: fired.append((0, site)) or None
    model(inputs)

    layers = {layer for layer, _ in fired}
    assert layers == {0}
    assert {site for _, site in fired} == {
        "q_post_rope",
        "k_post_rope",
        "value_vectors",
        "attention_logits",
        "softmax_output",
        "attention_output",
    }
