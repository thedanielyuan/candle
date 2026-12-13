"""Synthetic tests for the multi-horizon temporal network."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.sequence import predict


def _sample(n=600):
    rng = np.random.default_rng(52)
    index = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
    signal = rng.normal(size=n)
    frame = pd.DataFrame({
        "r1": 0.003 * signal, "r4": 0., "r24": 0., "r168": 0.,
        "s1": .005, "s6": .005, "s24": .005, "s168": .005,
        "sigma": .003, "flow_imbalance_1h": np.tanh(signal),
    }, index=index)
    y = pd.DataFrame({
        "move": .02 * signal, "up": signal > 0, "pump": signal > .5, "dump": signal < -.5,
    }, index=index, dtype=float)
    return frame.iloc[:-24], y.iloc[:-24], frame.iloc[-24:]


@pytest.mark.parametrize("h", [1, 4, 24])
def test_learns_direction_move_and_both_barriers(h):
    train, y, test = _sample()
    ordered = test.sort_values("r1")
    out = predict(train, y, ordered, h)
    assert out.shape == (len(test), 6)
    assert np.isfinite(out).all()
    odds = out[:, [0, 4, 5]]
    assert ((0 <= odds) & (odds <= 1)).all()
    assert (out[:, 2] <= out[:, 3]).all()
    assert out[0, 0] < .5 < out[-1, 0]
    assert out[0, 1] < 0 < out[-1, 1]
    assert out[0, 4] < out[-1, 4]
    assert out[0, 5] > out[-1, 5]


def test_forecast_is_independent_of_other_test_origins():
    train, y, test = _sample()
    single = predict(train, y, test.iloc[[7]], 4)
    batch = predict(train, y, test.iloc[[23, 7, 4]], 4)
    np.testing.assert_allclose(single[0], batch[1], atol=1e-12)


def test_flat_market_and_absent_events():
    train, y, test = _sample(64)
    out = predict(train * 0, y * 0, test * 0, 1)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, 1:4], 0, atol=1e-8)
    assert (out[:, 4:] < .05).all()
