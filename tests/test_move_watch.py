"""Check warning denominators and compare replay with actual truncated issues."""

import json

import numpy as np
import pandas as pd
import pytest

from candle import intraday, move_watch
from tests.test_intraday import _history


def test_hits_false_shares_and_false_positive_rate_have_distinct_denominators():
    odds = np.array([.20, .25, .19, .12, .04])
    actual = np.array([True, False, True, False, False])
    result = move_watch.score(odds, actual)
    assert result["alerts"] == 2 and result["hits"] == result["missed"] == 1
    assert result["hit_rate"] == result["recall"] == result["false_share"] == .5
    assert result["false_alarm_rate"] == pytest.approx(1 / 3)
    empty = move_watch.score(np.zeros(3), np.zeros(3, dtype=bool))
    assert empty["hit_rate"] is empty["false_share"] is empty["recall"] is None
    assert empty["false_alarm_rate"] == 0
    assert move_watch.score(odds, np.ones(5, dtype=bool))["false_alarm_rate"] is None


def test_warning_replay_uses_completed_inputs_and_mature_labels_only():
    hourly = _history(330)
    origin = pd.Timestamp("2024-10-01 00:00Z")
    issued = intraday.forecast_intraday(hourly.loc[hourly.index < origin])
    hourly.loc[origin:, "high"] *= 4
    hourly.loc[origin:, "low"] /= 4
    assert intraday.forecast_intraday(hourly, as_of=origin) == issued
    assert json.loads(json.dumps(issued, allow_nan=False)) == issued
    bars = intraday._bars(hourly, hourly.index[-1])
    at = bars.index.get_loc(origin)
    for h in issued["horizons"]:
        hours = h["hours"]
        paths = intraday._paths(bars, intraday._volatility(bars), hours, h["threshold"])
        events, odds = intraday._warning_odds(bars.index, move_watch.predictors(bars), paths)
        assert events[at].all()
        for i, side in enumerate(("pump", "dump")):
            assert odds[at, i] == pytest.approx(h["prob_" + side])
            assert h["warn_" + side] == (h["prob_" + side] >= .20)
            use = (bars.index.hour % hours == 0) & np.isfinite(odds[:, i]) & (np.arange(len(bars)) + hours <= at)
            record = h["backtest"]["warnings"][side]
            assert record["n"] == use.sum()
            assert record["alerts"] == (odds[use, i] >= .20).sum()
            assert record["hits"] == (events[use, i] & (odds[use, i] >= .20)).sum()


def test_warning_paths_and_predictors_respect_holes_and_abstentions():
    hourly = _history(300)
    gap = hourly.index[-250]
    bars = intraday._bars(hourly.drop(gap), hourly.index[-1])
    paths = intraday._paths(bars, intraday._volatility(bars), 4, .02)
    _, odds = intraday._warning_odds(bars.index, move_watch.predictors(bars), paths)
    at = bars.index.get_loc(gap + pd.Timedelta(hours=1))
    assert not paths.usable[at - 4:at].any()
    assert np.isnan(odds[at:at + 168]).all()
    assert np.isfinite(odds[-1]).all()
    short = intraday.forecast_intraday(_history(120))
    for row in short["horizons"]:
        assert row["warn_pump"] is row["warn_dump"] is row["warning_cutoff"] is None
        assert row["backtest"]["brier"] == row["backtest"]["scenario_brier"]
