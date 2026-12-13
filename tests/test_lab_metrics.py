"""Synthetic outcomes only."""
import json

import numpy as np
import pandas as pd
import pytest

from candle.lab.metrics import score


def sample(move, p, start="2024-01-01"):
    index = pd.date_range(start, periods=len(move), freq="h", tz="UTC")
    y = pd.DataFrame({"move": move, "up": np.asarray(move) > 0, "pump": 0, "dump": 0},
                     index=index)
    a = np.tile([.5, 0, -.01, .01, 0, 0], (len(y), 1))
    a[:, 0] = p
    return y, a


def test_direction_ties_flat_calls_cost_and_band_edges():
    move = [.01, -.01, -.02, .03, 0, .01]
    p = np.array([.5, .45, .4, .6, .7, 0])
    y, a = sample(move, p)
    s = score(y, a)
    assert s["n"] == 6
    assert s["accuracy"] == [.7, None, None]
    assert s["brier"][0] == pytest.approx(np.mean((p - y.up) ** 2))
    assert s["logloss"][0] == pytest.approx(-np.log([.5, .55, .6, .6, .3, 1e-15]).mean())
    assert s["coverage"][0] == pytest.approx(4 / 6)
    assert s["mae"][0] == pytest.approx(.08 / 6)
    assert s["trades"] == 4
    assert s["net"][0] == pytest.approx((.02 + .03 - .01) / 4 - .002)
    assert [b["n"] for b in s["bands"]] == [1, 1, 3]
    assert [b["accuracy"][0] for b in s["bands"]] == [.5, 1, 2 / 3]
    assert s["bands"][2]["confidence"] == pytest.approx(2.2 / 3)


def test_independent_alert_denominators_and_paired_brier():
    y, a = sample([.01] * 6, .5)
    y["pump"] = [1, 0, 1, 0, 0, 0]
    y["dump"] = [1, 0, 0, 0, 0, 0]
    a[:, 4] = [.2, .3, .199, .1, .4, 0]
    a[:, 5] = [.2, 0, 0, 0, 0, 0]
    s = score(y, a)
    assert s["pump_alerts"] == 3
    assert s["pump_hit"][0] == 1 / 3
    assert s["pump_false"][0] == 2 / 3
    assert s["pump_fpr"][0] == .5
    assert s["pump_recall"][0] == .5
    assert s["dump_alerts"] == s["dump_hit"][0] == s["dump_recall"][0] == 1
    assert s["dump_false"][0] == s["dump_fpr"][0] == 0
    assert s["risk_brier"][0] == pytest.approx(
        np.mean((a[:, 4:] - y[["pump", "dump"]].to_numpy()) ** 2)
    )


def test_whole_monday_weeks_recompute_calibration_and_sparse_support():
    # Sunday contributes twice the weight of Monday. Both weeks share a bin.
    y, a = sample([.01] * 80 + [-.01] * 40, .6, start="2024-01-04 16:00")
    a[:80, 4] = .2
    s = score(y, a)
    assert s == score(y, a)
    assert s["accuracy"] == [2 / 3, 0, 1]
    assert s["ece"] == pytest.approx([2 / 3 - .6, 2 / 3 - .6, .6])
    assert s["pump_hit"] == [0, None, None]
    assert s["pump_recall"] == [None] * 3
    a[80:, 0] = .51
    assert score(y, a)["bands"][2]["accuracy"] == [1, None, None]


def test_calibration_bins_and_missing_estimates_are_json_safe():
    y, a = sample([.01, -.01, 0], [.549, .55, .59])
    s = score(y, a)
    assert s["ece"][0] == pytest.approx((.451 + .55 + .59) / 3)
    assert s["net"] == s["dump_false"] == [None] * 3
    assert s["bands"][2] == {"n": 0, "confidence": None, "accuracy": [None] * 3}
    empty = score(y.iloc[:0], a[:0])
    assert empty["n"] == 0 and empty["coverage"] == [None] * 3
    json.dumps([s, empty], allow_nan=False)
