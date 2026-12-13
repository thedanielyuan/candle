"""Exercise live forecasts against synthetic hourly bars only."""

import json

import numpy as np
import pandas as pd
import pytest

from candle.lab import live, metrics
from candle.lab.live import forecast, verdict

from .helpers_features import hourly_table

HOUR = pd.Timedelta(hours=1)
LAUNCH = pd.Timestamp("2026-12-01", tz="UTC")
ORIGIN = LAUNCH + 12 * 24 * HOUR + 7 * HOUR
NO_EDGE = "No edge right now"


@pytest.fixture
def synthetic_record(monkeypatch):
    # Keep the reporting layer independent of packaged historical outcomes.
    index = pd.date_range("2024-01-01", periods=504, freq="h", tz="UTC")
    y = pd.DataFrame({"move": .001, "up": 1., "pump": 0., "dump": 0.}, index=index)
    forecasts = np.tile([.60, 0., -.01, .01, .1, .1], (len(y), 1))
    forecasts[::2, 0] = .56
    score = metrics.score(y, forecasts)
    report = {"nonflat": len(y), "models": {"ensemble": score}}
    monkeypatch.setattr(live, "record", lambda: {str(h): report for h in (1, 4, 24)})


@pytest.fixture(scope="module")
def hourly():
    rng = np.random.default_rng(441)
    n = 270 * 24
    prices = 60000 * np.exp(rng.normal(0, .006, n).cumsum())
    bars = hourly_table("2026-04-01", prices)
    bars["high"] = bars[["open", "close"]].max(axis=1) * rng.uniform(1.0001, 1.005, n)
    bars["low"] = bars[["open", "close"]].min(axis=1) * rng.uniform(.995, .9999, n)
    bars["taker_buy_volume"] = bars.volume * rng.uniform(.2, .8, n)
    return bars


def test_only_completed_close_and_monthly_fit_affect_forecast(hourly):
    closed = hourly.loc[:ORIGIN - HOUR]
    result = forecast(closed, as_of=ORIGIN)
    assert result is not None
    assert result["model"] == "hourly_direction_v3"
    assert pd.Timestamp(result["origin"]) == ORIGIN
    price = closed.close.iloc[-1]
    assert result["origin_price"] == price
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for h, row in zip((1, 4, 24), result["horizons"], strict=True):
        assert row["hours"] == h
        assert pd.Timestamp(row["target_time"]) == ORIGIN + h * HOUR
        for name in ("prob_up", "prob_pump", "prob_dump"):
            assert 0 <= row[name] <= 1
        assert row["expected_price"] == pytest.approx(price * (1 + row["expected_move"]))
        assert 0 < row["lo_80"] <= row["hi_80"]
        assert row["verdict"] in (NO_EDGE, "Likely higher", "Likely lower")

    # Neither the forming candle nor later rows can enter this snapshot.
    changed = hourly.copy()
    changed.loc[ORIGIN:, "high"] *= 10
    assert forecast(changed, as_of=ORIGIN + pd.Timedelta(minutes=59)) == result
    # Change prices after the refit, but outside the current 169-bar feature window.
    changed = closed.copy()
    changed.loc[LAUNCH:LAUNCH + 48 * HOUR, "high"] *= 2
    assert forecast(changed, as_of=ORIGIN) == result


def test_launch_and_exact_training_minimum(hourly):
    assert forecast(hourly, as_of=LAUNCH - HOUR) is None
    # 168 warmup rows, then 4320 usable origins up to and including launch minus
    # a 24-hour label and 24-hour embargo. Raw timestamps refer to opens.
    first_open = LAUNCH - (168 + 4320 + 24 + 24) * HOUR
    assert forecast(hourly.loc[first_open:], as_of=LAUNCH) is not None
    assert forecast(hourly.loc[first_open + HOUR:], as_of=LAUNCH) is None


def test_future_rows_cannot_supply_missing_training_history(hourly):
    # Simulate replay with a long table but only 1,000 hours before launch.
    replay = hourly.shift(freq=LAUNCH - 1000 * HOUR - hourly.index[0])
    assert forecast(replay, as_of=LAUNCH) is None


def test_stale_missing_or_incomplete_origin_is_unavailable(hourly):
    assert forecast(hourly.loc[:ORIGIN - 2 * HOUR], as_of=ORIGIN) is None
    assert forecast(hourly.drop(ORIGIN - HOUR), as_of=ORIGIN) is None
    broken = hourly.copy()
    broken.loc[ORIGIN - HOUR, "taker_buy_volume"] = np.nan
    assert forecast(broken, as_of=ORIGIN) is None


def test_conviction_and_warning_boundaries(hourly, monkeypatch, synthetic_record):
    values = iter([[.6, .01, -.02, .03, .2, .199],
                   [.4, -.01, -.02, .03, .199, .2],
                   [.59, 0., -.02, .03, .2, .2]])
    monkeypatch.setattr(live, "average", lambda predictions, choice: np.array([next(values)]))
    rows = forecast(hourly, as_of=ORIGIN)["horizons"]
    for row, threshold in zip(rows, (.01, .02, .05), strict=True):
        assert row["threshold"] == threshold
        assert row["warning_cutoff"] == .2
        assert row["warn_pump"] == (row["prob_pump"] >= .2)
        assert row["warn_dump"] == (row["prob_dump"] >= .2)
    assert [r["verdict"] for r in rows] == ["Likely higher", "Likely lower", "Likely higher"]
    assert [r["high_conviction"] for r in rows] == [True, True, False]


def _band(n=50, lower=.501):
    return {"n": n, "accuracy": [.57, lower, .64], "confidence": .58}


@pytest.mark.parametrize("p", [.45, .5, .55])
def test_confidence_must_strictly_exceed_55_percent(p):
    assert verdict(p, [_band()] * 3) == NO_EDGE


@pytest.mark.parametrize("n,lower", [(49, .51), (50, None), (50, .49), (50, .5)])
@pytest.mark.parametrize("p,band", [(.56, 1), (.44, 1), (.60, 2), (.40, 2)])
def test_only_the_selected_confidence_band_can_support_a_call(p, band, n, lower):
    bands = [_band() for _ in range(3)]
    bands[band] = _band(n, lower)
    assert verdict(p, bands) == NO_EDGE


@pytest.mark.parametrize("p,band", [(.56, 1), (.44, 1), (.60, 2), (.40, 2)])
def test_supported_direction_at_minimum_sample_size(p, band):
    bands = [_band(0, None) for _ in range(3)]
    bands[band] = _band()
    assert verdict(p, bands) == ("Likely higher" if p > .5 else "Likely lower")
