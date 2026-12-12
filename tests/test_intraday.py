"""Intraday scenario forecasts tested against directly observed hourly paths."""

import json

import numpy as np
import pandas as pd
import pytest

from candle.core import utc_index
from candle.intraday import WINDOWS, forecast_intraday

HOUR = pd.Timedelta(hours=1)


def _history(days=120):
    idx = utc_index(pd.date_range("2024-01-01", periods=days * 24, freq="h"))
    rng = np.random.default_rng(71)
    prices = 100 * np.exp(np.r_[0, rng.normal(0, 0.007, len(idx)).cumsum()])
    return pd.DataFrame({
        "open": prices[:-1],
        "high": np.maximum(prices[:-1], prices[1:]) * 1.001,
        "low": np.minimum(prices[:-1], prices[1:]) * 0.999,
        "close": prices[1:],
        "volume": 1.0,
    }, index=idx)


def test_clock_cutoff_excludes_partial_hour_and_all_later_data():
    bars = _history()
    cutoff = bars.index[-40]
    closed = bars.loc[bars.index < cutoff]
    result = forecast_intraday(closed)
    bars.loc[cutoff:, "high"] *= 100
    assert forecast_intraday(bars, as_of=cutoff) == result
    assert forecast_intraday(bars, as_of=cutoff + pd.Timedelta(minutes=59)) == result
    assert pd.Timestamp(result["origin"]) == cutoff
    assert result["origin_price"] == closed.close.iloc[-1]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for row, (hours, threshold) in zip(result["horizons"], WINDOWS, strict=True):
        assert (row["hours"], row["threshold"]) == (hours, threshold)
        assert pd.Timestamp(row["target_time"]) == cutoff + hours * HOUR
        assert row["pump_price"] == result["origin_price"] * (1 + threshold)
        assert row["dump_price"] == result["origin_price"] * (1 - threshold)
        assert 0 < row["lo_80"] <= row["median"] <= row["hi_80"]


def test_reversals_hit_both_levels_even_with_flat_closes():
    bars = _history()
    bars[["open", "high", "low", "close"]] = [100.0, 105.0, 95.0, 100.0]
    for row in forecast_intraday(bars)["horizons"]:
        assert row["lo_80"] == row["hi_80"] == row["median"] == 100
        assert 0.999 < row["prob_pump"] == row["prob_dump"] < 1
        assert row["prob_pump"] == row["baseline_pump"]
        assert row["prob_dump"] == row["baseline_dump"]
        score = row["backtest"]
        assert score["pump_rate"] == score["dump_rate"] == score["coverage_80"] == 1
        assert score["brier"] == score["baseline_brier"]


def test_walk_forward_scores_match_independent_truncated_fits():
    # Daily replays at 23:00 align the first eligible day for all three horizons.
    bars = _history(days=101).iloc[:-1].copy()
    bars.loc[bars.index[-24], "high"] *= 1.1
    bars.loc[bars.index[-22], "low"] *= 0.9
    result = forecast_intraday(bars)
    # A short history keeps the number of eligible test origins small. At each
    # one, reconstruct the forecast with no later candles available whatsoever.
    for row in result["horizons"]:
        score = row["backtest"]
        dates = pd.date_range(score["start"], score["end"], freq="D")
        assert len(dates) == score["n"] > 0
        losses, baselines, coverages, touches = [], [], [], []
        for origin in dates:
            replay = forecast_intraday(bars.loc[bars.index < origin])
            prediction = next(h for h in replay["horizons"] if h["hours"] == row["hours"])
            path = bars.loc[origin:].head(row["hours"])
            actual = np.array([
                path.high.max() >= prediction["pump_price"],
                path.low.min() <= prediction["dump_price"],
            ])
            touches.append(actual)
            losses.append(([prediction["prob_pump"], prediction["prob_dump"]] - actual) ** 2)
            baselines.append(([prediction["baseline_pump"], prediction["baseline_dump"]] - actual) ** 2)
            coverages.append(prediction["lo_80"] <= path.close.iloc[-1] <= prediction["hi_80"])
        assert score["brier"] == pytest.approx(np.mean(losses))
        assert score["baseline_brier"] == pytest.approx(np.mean(baselines))
        assert score["coverage_80"] == pytest.approx(np.mean(coverages))
        assert [score["pump_rate"], score["dump_rate"]] == pytest.approx(np.mean(touches, axis=0))


def test_gaps_in_training_are_never_compressed_or_treated_as_flat():
    bars = _history()
    full = forecast_intraday(bars)
    missing = forecast_intraday(bars.drop(bars.index[1000]))
    for before, after in zip(full["horizons"], missing["horizons"], strict=True):
        # Lost samples include every path through the gap and the following
        # week's origins whose trailing scale still includes the gap.
        assert before["samples"] - after["samples"] == before["hours"] + 7 * 24


def test_short_or_broken_recent_history_abstains():
    bars = _history()
    assert forecast_intraday(bars.iloc[:0]) is None
    assert forecast_intraday(bars.iloc[:2000]) is None
    assert forecast_intraday(bars, as_of=bars.index[0]) is None
    assert forecast_intraday(bars.drop(bars.index[-5])) is None
    for col, bad in (("close", np.inf), ("high", 0), ("low", -1), ("volume", 0)):
        damaged = bars.copy()
        damaged.loc[bars.index[-1], col] = bad
        assert forecast_intraday(damaged) is None


def test_bad_schema_and_stamps():
    bars = _history()
    with pytest.raises(ValueError, match="high"):
        forecast_intraday(bars.drop(columns="high"))
    with pytest.raises(ValueError, match="increasing"):
        forecast_intraday(bars.iloc[::-1])
    with pytest.raises(ValueError, match="aligned"):
        forecast_intraday(bars.shift(freq="30min"))


def test_recent_volatility_can_raise_both_risks_and_widen_ranges():
    bars = _history()
    calm = forecast_intraday(bars)
    # Keep every close unchanged but greatly widen the latest day's ranges.
    bars.loc[bars.index[-24:], "high"] *= 1.03
    bars.loc[bars.index[-24:], "low"] *= 0.97
    volatile = forecast_intraday(bars)
    for before, after in zip(calm["horizons"], volatile["horizons"], strict=True):
        assert after["prob_pump"] > before["prob_pump"]
        assert after["prob_dump"] > before["prob_dump"]
        assert after["hi_80"] - after["lo_80"] > before["hi_80"] - before["lo_80"]


def test_rolling_windows_are_bounded():
    result = forecast_intraday(_history(days=800))
    for row in result["horizons"]:
        assert row["samples"] == 365 * 24
        score = row["backtest"]
        assert score["n"] == 365
        assert pd.Timestamp(score["start"]) == pd.Timestamp(result["origin"]) - pd.Timedelta(days=365)
        assert pd.Timestamp(score["end"]) == pd.Timestamp(result["origin"]) - pd.Timedelta(days=1)
