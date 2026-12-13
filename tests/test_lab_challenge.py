import json

import numpy as np
import pandas as pd
import pytest

from candle.lab.challenge import compare


def sample(n=84):
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    y = pd.DataFrame(dict(up=1., pump=0., dump=1.), index=idx)
    a = np.tile([.5, 0, -.01, .01, .1, .2], (n, 1))
    return y, {"coin": a, "v2": a.copy(), "ensemble": a.copy()}


def row(result, target="direction"):
    return next(r for r in result["comparisons"] if r["model"] == "ensemble"
                and r["target"] == target and r["baseline"] == "v2")


def test_paired_scores_ties_and_correction():
    y, forecasts = sample()
    forecasts["ensemble"][:, 0] = .75
    result = compare(y, forecasts)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["family_size"] == 132
    assert result["weeks"] == 12
    direction = row(result)
    assert direction["delta"] == -.1875
    assert direction["p_adjusted"] == direction["p"] * 132
    assert direction["significant"]
    risk = row(result, "risk")
    assert risk["ci95"] == [0, 0] and risk["p"] == 1
    assert not risk["significant"]


def test_partial_week_weight_and_single_week_advantage():
    y, forecasts = sample(8)
    forecasts["ensemble"][-1, 5] = 1
    result = compare(y.tz_convert("America/New_York"), forecasts)
    assert result["weeks"] == 2
    risk = row(result, "risk")
    assert risk["delta"] == pytest.approx(-.8**2 / 2 / 8)
    assert risk["ci95"] == pytest.approx([-.32, 0])
    assert risk["worst_leave_week_out"] == 0
    assert risk["worst_leave_month_out"] is None
    assert not risk["significant"]


def test_no_silent_dropping():
    y, forecasts = sample()
    forecasts["coin"][0, 0] = np.nan
    with pytest.raises(ValueError):
        compare(y, forecasts)
    with pytest.raises(ValueError):
        compare(y.iloc[::-1], sample()[1])
