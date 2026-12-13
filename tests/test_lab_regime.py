"""Synthetic checks for the soft regime forecaster."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.regime import predict


def _sample(n, h):
    rng = np.random.default_rng(7)
    t = pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")
    sign = rng.choice([-1, 1], n)
    busy = rng.choice([True, False], n)
    sigma = 0.005
    r = sign * sigma
    span = np.where(busy, 0.016, 0.003)
    x = pd.DataFrame({
        "sigma": sigma, "s1": span, "s6": span, "s24": 0.008, "s168": 0.008,
        "r1": r, "r4": r, "r24": r, "r168": r, "z1": sign, "z4": sign / 2,
        "z24": sign / np.sqrt(24), "position": 0.5, "volume": 0.0,
    }, index=t)
    # Continuation in busy markets, reversal otherwise.
    scale = span * np.sqrt(h)
    move = scale * (np.where(busy, sign, -sign) * 0.45 + rng.normal(size=n))
    high = np.maximum(move, 0) + 0.4 * scale
    low = np.minimum(move, 0) - 0.4 * scale
    threshold = {1: 0.01, 4: 0.02, 24: 0.05}[h]
    y = pd.DataFrame({
        "up": move > 0, "move": move, "high": high, "low": low,
        "pump": high >= threshold, "dump": low <= -threshold,
    }, index=t, dtype=float)
    return x, y


@pytest.mark.parametrize("h", [1, 4, 24])
def test_regime_switch_and_scale(h):
    x, y = _sample(12500, h)
    test = x.iloc[-100:]
    quiet = test[(test.s6 < 0.008) & (test.r1 > 0)].iloc[:1]
    busy = test[(test.s6 > 0.008) & (test.r1 > 0)].iloc[:1]
    result = predict(x.iloc[:-200], y.iloc[:-200], pd.concat([quiet, busy]), h)
    assert result.shape == (2, 6)
    assert np.isfinite(result).all()
    assert ((result[:, [0, 4, 5]] >= 0) & (result[:, [0, 4, 5]] <= 1)).all()
    a, b = result
    assert a[0] < 0.5 < b[0]
    assert a[1] < 0 < b[1]
    assert 0 < a[3] - a[2] < b[3] - b[2]
    assert a[4] < b[4] and a[5] < b[5]


def test_prediction_independent_of_other_test_rows():
    x, y = _sample(600, 4)
    train, labels, test = x.iloc[:500], y.iloc[:500], x.iloc[-20:]
    together = predict(train, labels, test, 4)
    alone = predict(train, labels, test.iloc[[8]], 4)
    np.testing.assert_allclose(together[[8]], alone, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(together[::-1], predict(train, labels, test.iloc[::-1], 4))


def test_constant_features_and_no_touches():
    x, y = _sample(200, 1)
    x[:] = 0
    y[:] = 0
    result = predict(x.iloc[:100], y.iloc[:100], x.iloc[-2:], 1)
    assert np.isfinite(result).all()
    assert np.all(result[:, 1:4] == 0)
    assert np.all(result[:, 4:] < 0.1)
