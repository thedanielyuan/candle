import numpy as np
import pandas as pd
import pytest

from candle.lab.barrier import predict


def _sample(n):
    rng = np.random.default_rng(11)
    cols = ("s1 s6 s24 s168 sigma volume position z1 z4 z24 flow_imbalance_1h "
            "flow_imbalance_4h sess_hour_sin sess_hour_cos sess_weekend "
            "sess_new_york sess_london").split()
    x = pd.DataFrame(rng.random((n, len(cols))), columns=cols,
                     index=pd.date_range("2023-01-01", periods=n, freq="h", tz="UTC"))
    move = rng.normal(0, .01, n)
    high = np.maximum(0, move) + rng.exponential(.006, n)
    low = np.minimum(0, move) - rng.exponential(.006, n)
    y = pd.DataFrame(dict(move=move, up=move > 0, high=high, low=low,
                          pump=high >= .01, dump=low <= -.01), index=x.index)
    return x, y


@pytest.mark.parametrize("h", [1, 4, 24])
def test_predictions_are_row_local(h):
    x, y = _sample(600)
    batch = predict(x[:-5], y[:-5], x[-5:], h)
    solo = predict(x[:-5], y[:-5], x[-1:], h)
    np.testing.assert_allclose(batch[-1], solo[0], atol=1e-12)
    assert batch.shape == (5, 6) and np.isfinite(batch).all()
    assert (batch[:, 2] <= batch[:, 3]).all()
    assert ((batch[:, [0, 4, 5]] >= 0) & (batch[:, [0, 4, 5]] <= 1)).all()


@pytest.mark.parametrize("pump,dump", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_one_observed_outcome_handles_empty_branches(pump, dump):
    x, y = _sample(200)
    x.iloc[:] = .5
    y["pump"], y["dump"] = pump, dump
    result = predict(x[:-1], y[:-1], x[-1:], 1)
    np.testing.assert_allclose(result[0, 4:], [pump, dump], atol=.01)
