"""Synthetic checks for the boosting candidate."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.boost import predict


def _sample():
    rng = np.random.default_rng(295)
    index = pd.date_range("2021-01-01", periods=8040, freq="h", tz="UTC")
    x = pd.DataFrame({
        "z1": rng.choice([-1., 1.], size=len(index)),
        "s1": rng.choice([.002, .02], size=len(index)),
        "s6": .01, "s24": .01, "s168": .01,
    }, index=index)
    train, test = x.iloc[:-40], x.iloc[-40:]
    move = train.s1 * (rng.normal(size=len(train)) + train.z1 * .6)
    y = pd.DataFrame({
        "move": move, "up": move > 0, "pump": move > .01, "dump": move < -.01,
    }, dtype=float)
    return train, y, test


@pytest.mark.parametrize("h", [1, 4, 24])
def test_deterministic_and_independent_of_future_rows(h):
    train, y, test = _sample()
    p = predict(train, y, test, h)
    assert p.shape == (len(test), 6)
    assert np.isfinite(p).all()
    assert (p[:, 2] <= p[:, 3]).all()
    assert ((p[:, [0, 4, 5]] > 0) & (p[:, [0, 4, 5]] < 1)).all()
    np.testing.assert_array_equal(p[:3], predict(train, y, test.iloc[:3], h))


def test_learns_direction_scale_and_touch_asymmetry():
    train, y, test = _sample()
    p = predict(train, y, test, 1)
    plus = (test.z1 > 0).to_numpy()
    noisy = (test.s1 > .01).to_numpy()
    assert p[plus, 0].mean() > .55
    assert p[~plus, 0].mean() < .45
    assert p[plus, 1].mean() > 0 > p[~plus, 1].mean()
    width = p[:, 3] - p[:, 2]
    assert width[noisy].mean() > width[~noisy].mean()
    assert p[noisy, 4:].mean() > p[~noisy, 4:].mean()
    assert p[noisy & plus, 4].mean() > p[noisy & plus, 5].mean()
    assert p[noisy & ~plus, 4].mean() < p[noisy & ~plus, 5].mean()


def test_flat_training_window_without_touches():
    train, y, test = _sample()
    p = predict(train.iloc[:20], y.iloc[:20] * 0, test, 24)
    assert np.isfinite(p).all()
    assert (p[:, 1:4] == 0).all()
    assert (p[:, 4:] < .01).all()
