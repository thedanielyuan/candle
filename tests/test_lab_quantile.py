"""Synthetic behavior of the sign-conditioned empirical distribution."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.frame import validate
from candle.lab.quantile import predict


def _sample(n, h):
    rng = np.random.default_rng(293)
    idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
    sign = rng.choice([-1., 1.], n)
    span = rng.choice([.002, .018], n)
    x = pd.DataFrame({
        "z1": sign, "z4": sign, "z24": sign, "position": .5, "volume": 0.,
        "s1": span, "s6": span, "s24": span, "s168": span, "sigma": span,
    }, index=idx)
    size = span * np.sqrt(h)
    move = (rng.standard_normal(n) - .5 * sign) * size
    y = pd.DataFrame({
        "move": move, "high": np.maximum(move, 0) + .3 * size,
        "low": np.minimum(move, 0) - .3 * size, "up": move > 0,
    }, index=idx)
    return x, y


@pytest.mark.parametrize("h", [1, 4, 24])
def test_empirical_mixture(h):
    x, y = _sample(8000, h)
    test = x.iloc[-3:].copy()
    test.loc[:, ["z1", "z4", "z24"]] = [[-1]*3, [1]*3, [-1]*3]
    test.loc[:, ["s1", "s6", "s24", "s168", "sigma"]] = [[.018]*5, [.018]*5, [.002]*5]
    args = x.iloc[:-48], y.iloc[:-48]
    pred = validate(predict(*args, test, h), 3)
    up, down, quiet = pred
    assert down[0] < .5 < up[0]
    assert down[1] < 0 < up[1]
    assert up[4] > down[4] and up[5] < down[5]
    assert up[3] - up[2] > quiet[3] - quiet[2]
    assert np.all(up[4:] > quiet[4:])
    np.testing.assert_allclose(predict(*args, test.iloc[[1]], h), pred[[1]], atol=1e-13)


def test_flat_history():
    x, y = _sample(100, 1)
    x[:] = 0
    y[["move", "high", "low"]] = 0
    y["up"] = False
    out = validate(predict(x.iloc[:-2], y.iloc[:-2], x.iloc[-2:], 1), 2)
    assert np.all(out[:, 1:4] == 0)
    assert np.all(out[:, 4:] < .01)
