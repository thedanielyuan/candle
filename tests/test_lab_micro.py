"""Synthetic pressure signals with known reflection symmetry."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.micro import predict


def _sample(n):
    rng = np.random.default_rng(4142)
    pressure = rng.uniform(-0.2, 0.2, n)
    scale = rng.uniform(0.001, 0.02, n)
    x = pd.DataFrame({
        **{key: scale for key in ("s1", "s6", "s24", "s168", "sigma")},
        **{key: rng.normal(size=n) for key in (
            "z1", "z4", "z24", "volume", "flow_effort_1h", "flow_excess_effort_1h",
            "flow_persistence_6h", "flow_imbalance_4h", "flow_imbalance_24h",
            "flow_absorption_4h", "flow_gross_24h",
        )},
        "position": rng.random(n), "flow_imbalance_1h": pressure,
        "flow_absorption_1h": pressure / 2,
        "sess_hour_sin": 0., "sess_hour_cos": 1., "sess_weekend": 0., "sess_new_york": 0.,
    })
    move = scale * (rng.normal(size=n) - 6 * pressure)
    y = pd.DataFrame(dict(move=move, up=move > 0, pump=move > .014, dump=move < -.014))
    return x, y


@pytest.mark.parametrize("h", [1, 4, 24])
def test_micro_absorption_and_independent_rows(h):
    x, y = _sample(2000)
    test = x.iloc[[0, 0]].copy()
    test["flow_imbalance_1h"] = [-.18, .18]
    test["flow_absorption_1h"] = [-.09, .09]
    a = predict(x, y, test, h)
    assert a.shape == (2, 6) and np.isfinite(a).all()
    assert (a[0, [0, 1, 4]] > a[1, [0, 1, 4]]).all()
    assert a[0, 5] < a[1, 5]
    assert (a[:, 2] <= a[:, 3]).all()
    np.testing.assert_allclose(a[1:], predict(x, y, test.iloc[1:], h))


def test_micro_no_events_and_constant_prices():
    x, y = _sample(64)
    y = y.astype(float) * 0
    a = predict(x * 0, y, x.iloc[:1] * 0, 1)
    assert np.isfinite(a).all()
    assert 0 <= a[0, 4] == a[0, 5] < .05
    np.testing.assert_array_equal(a[0, 1:4], 0)
