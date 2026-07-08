import numpy

from blocksmith_lm.learning_rate_scheduler import get_lr_cosine_schedule


def test_get_lr_cosine_schedule():
    alpha_max = 1.0
    alpha_min = 0.1
    warmup = 7
    cosine_cycle = 21

    expected = [
        0,
        0.14285714285714285,
        0.2857142857142857,
        0.42857142857142855,
        0.5714285714285714,
        0.7142857142857143,
        0.8571428571428571,
        1.0,
        0.9887175604818206,
        0.9554359905560885,
        0.9018241671106134,
        0.8305704108364301,
        0.7452476826029011,
        0.6501344202803414,
        0.55,
        0.44986557971965857,
        0.3547523173970989,
        0.26942958916356996,
        0.19817583288938662,
        0.14456400944391146,
        0.11128243951817937,
        0.1,
        0.1,
        0.1,
        0.1,
    ]
    actual = [
        get_lr_cosine_schedule(t, alpha_max, alpha_min, warmup, cosine_cycle)
        for t in range(len(expected))
    ]
    numpy.testing.assert_allclose(actual, expected)
