"""Checks for the experimental hourly close direction and range forecasts."""

import json

import numpy as np
import pandas as pd
import pytest

from candle.core import utc_index
from candle.direction import (
    MODEL, _backtest, _intervals, _signal, _walk_forward, diagnose_direction, forecast_direction, reliability,
)

HOUR = pd.Timedelta(hours=1)


def _history(days=132):
    idx = utc_index(pd.date_range("2024-01-01", periods=days * 24, freq="h"))
    rng = np.random.default_rng(11)
    px = 100 * np.exp(np.r_[0, rng.normal(0, 0.006, len(idx)).cumsum()])
    volume = rng.lognormal(size=len(idx))
    return pd.DataFrame({
        "open": px[:-1],
        "close": px[1:],
        "high": np.maximum(px[:-1], px[1:]) * 1.001,
        "low": np.minimum(px[:-1], px[1:]) * 0.999,
        "volume": volume,
        "taker_buy_volume": volume * rng.uniform(0.2, 0.8, len(idx)),
    }, index=idx)


def test_origin_is_last_completed_close_at_midmonth_and_results_are_json_safe():
    bars = _history()
    before = bars.index[-35]
    result = forecast_direction(bars.loc[bars.index < before])
    bars.loc[before:, "high"] = 1e6
    assert result == forecast_direction(bars, as_of=before + pd.Timedelta(minutes=59))
    assert result["model"] == MODEL
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert pd.Timestamp(result["origin"]) == before
    assert result["origin_price"] == bars.loc[before - HOUR, "close"]
    for hours, row in zip((1, 4, 24), result["horizons"], strict=True):
        assert row["hours"] == hours
        assert pd.Timestamp(row["target_time"]) == before + hours * HOUR
        assert 0 < row["lo_80"] < row["hi_80"]
        assert 0 < row["baseline_lo_80"] < row["baseline_hi_80"]
        assert 0 < row["prob_up"] < 1
        assert row["signal"] == _signal(row["prob_up"])
        assert row["reversal_up"] == (result["origin_price"] < bars.loc[before - (hours + 1) * HOUR, "close"])
        assert pd.Timestamp(row["backtest"]["end"]) + hours * HOUR <= before


@pytest.mark.parametrize("hours", (1, 4, 24))
def test_fit_uses_two_years_of_labels_mature_at_month_start_and_stays_frozen(hours):
    times = utc_index(pd.date_range("2021-01-01", "2023-03-03", freq="h"))
    start = pd.Timestamp("2023-03-01", tz="UTC")
    rng = np.random.default_rng(12)
    x = rng.normal(size=(len(times), 7))
    x[:, 2] = 0  # constant columns are permitted
    move = rng.normal(size=len(times))
    fit = (times >= start - pd.DateOffset(years=2)) & (times <= start - hours * HOUR)
    before, base = _walk_forward(times, x, move, hours)
    assert np.allclose(base[times >= start], np.mean(move[fit] > 0))
    move[~fit] *= -1
    after, _ = _walk_forward(times, x, move, hours)
    np.testing.assert_array_equal(before[times >= start], after[times >= start])


def test_backtest_matches_independent_replays_with_future_data_removed():
    # May 1 is the first monthly refit with 90 days of usable predictors.
    bars = _history(122)
    result = forecast_direction(bars)
    close = bars.close.shift(freq="h")
    start = pd.Timestamp("2024-05-01", tz="UTC")
    replays = {
        start + t * HOUR: forecast_direction(bars.loc[bars.index < start + t * HOUR])
        for t in range(24)
    }
    for j, row in enumerate(result["horizons"]):
        stats, h = row["backtest"], row["hours"]
        assert stats["n"] == stats["n_direction"] == 24 // h
        assert pd.Timestamp(stats["start"]) == start
        brier, ref_brier, hits, reverse, up, covered, losses = [], [], [], [], [], [], []
        ref_covered, ref_losses = [], []
        for t in range(0, 24, h):
            origin = start + t * HOUR
            forecast = replays[origin]["horizons"][j]
            actual = close[origin + h * HOUR]
            higher = float(actual > close[origin])
            hits.append((forecast["prob_up"] > 0.5) == higher)
            reverse.append(forecast["reversal_up"] == higher)
            up.append(higher)
            brier.append((forecast["prob_up"] - higher) ** 2)
            ref_brier.append((forecast["baseline_up"] - higher) ** 2)
            lo, hi = forecast["lo_80"], forecast["hi_80"]
            covered.append(lo <= actual <= hi)
            losses.append(np.log(hi / lo) + 10 * max(0, np.log(lo / actual), np.log(actual / hi)))
            ref_lo, ref_hi = forecast["baseline_lo_80"], forecast["baseline_hi_80"]
            ref_covered.append(ref_lo <= actual <= ref_hi)
            ref_losses.append(np.log(ref_hi / ref_lo) + 10 * max(0, np.log(ref_lo / actual), np.log(actual / ref_hi)))
        for key, values in {
            "hit_rate": hits, "reversal_hit_rate": reverse, "always_up_hit_rate": up,
            "brier": brier, "baseline_brier": ref_brier, "coverage_80": covered,
            "interval_score": losses, "baseline_interval_score": ref_losses, "baseline_coverage_80": ref_covered,
        }.items():
            assert stats[key] == pytest.approx(np.mean(values))


def test_recalibration_uses_only_matured_returns_on_the_same_sample_as_unscaled():
    rng = np.random.default_rng(13)
    scale = pd.Series(rng.uniform(0.01, 0.02, 2500))
    move = pd.Series(rng.normal(size=2500)) * scale
    scale.iloc[1000] = np.nan
    move.iloc[-24:] = 10  # all 24 labels are still unknown at the last origin
    interval, unscaled = _intervals(move, scale, 24)
    sample = move.where(scale.notna()).iloc[-24 - 90 * 24:-24]
    np.testing.assert_allclose(unscaled[-1], sample.quantile([0.1, 0.9]))
    np.testing.assert_allclose(interval[-1], (sample / scale).quantile([0.1, 0.9]) * scale.iloc[-1])


def test_abstain_on_short_histories_outages_and_missing_order_flow():
    bars = _history()
    assert forecast_direction(bars.iloc[:0]) is None
    assert forecast_direction(bars.iloc[:2000]) is None
    assert forecast_direction(bars.drop(columns="taker_buy_volume")) is None
    assert forecast_direction(bars.assign(taker_buy_volume=np.nan)) is None
    assert forecast_direction(bars.drop(bars.index[-9])) is None
    for col, bad in (("high", 0), ("volume", 0), ("taker_buy_volume", -1), ("close", np.inf)):
        broken = bars.copy()
        broken.loc[bars.index[-1], col] = bad
        assert forecast_direction(broken) is None
    with pytest.raises(ValueError, match="aligned"):
        forecast_direction(bars.shift(freq="30min"))


def test_missing_hour_excludes_paths_that_cross_it_and_week_of_later_origins():
    bars = _history()
    complete = forecast_direction(bars)
    broken = forecast_direction(bars.drop(bars.index[-217]))
    # A one-hour label needs the next bar; weekly volatility needs 169 consecutive closes.
    full, sparse = (res["horizons"][0]["backtest"] for res in (complete, broken))
    assert full["n"] - sparse["n"] == 170


def test_regime_and_adaptive_scale_respond_to_a_recent_range_shock():
    bars = _history()
    calm = forecast_direction(bars)
    bars.loc[bars.index[-6:], "high"] *= 1.12
    turbulent = forecast_direction(bars)
    assert turbulent["regime"] == "High volatility"
    for normal, shock in zip(calm["horizons"], turbulent["horizons"], strict=True):
        assert shock["hi_80"] - shock["lo_80"] > normal["hi_80"] - normal["lo_80"]


def test_inclusive_signal_threshold_and_score_denominators():
    assert [_signal(p) for p in (0.4, 0.41, 0.5, 0.59, 0.6)] == [
        "Down", "No clear signal", "No clear signal", "No clear signal", "Up"
    ]
    times = utc_index(pd.date_range("2024-05-01", periods=5, freq="h"))
    move = np.array([0.1, 0, -0.1, 0.1, -0.1])
    probs = np.array([0.6, 0.6, 0.4, 0.5, 0.51])
    bounds = np.tile([-0.05, 0.05], (len(move), 1))
    stats = _backtest(times, 1, move, probs, probs, probs > 0.5, bounds, bounds)
    assert stats["n"] == 5 and stats["n_direction"] == 4
    assert stats["signal_n"] == 2 and stats["signal_hit_rate"] == 1
    assert stats["hit_rate"] == 2.5 / 4
    assert stats["coverage_80"] == 1 / 5
    assert stats["brier"] == pytest.approx(np.mean((probs - (move > 0)) ** 2))


def test_reliability_buckets_match_signal_cutoffs_and_exclude_missing():
    prob = np.array([0.3, 0.4, 0.401, 0.45, 0.5, 0.55, 0.599, 0.6, np.nan])
    up = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1])
    rows = reliability(prob, up)
    assert [row["n"] for row in rows] == [2, 1, 1, 1, 2, 1]
    assert rows[0] == {"bucket": "≤40%", "n": 2, "mean_prob_up": 0.35, "observed_up": 0.5}
    assert rows[-1] == {"bucket": "≥60%", "n": 1, "mean_prob_up": 0.6, "observed_up": 1}
    assert reliability([], []) == []


def test_diagnostic_comparisons_keep_all_samples_paired_and_are_offline_only(monkeypatch):
    from candle import direction

    data = _history()
    data.loc[data.index[::137], "taker_buy_volume"] = np.nan
    # Constant buyer share after the missing rows are removed. Including rows
    # unavailable to the full model would give the reduced fit a different sample.
    available = data.taker_buy_volume.notna()
    data.loc[available, "taker_buy_volume"] = 0.5 * data.volume[available]
    result = diagnose_direction(data)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert diagnose_direction(data.iloc[:1000]) is None

    def unexpected_ablation(*args):
        pytest.fail("live forecasts should never fit ablations")

    monkeypatch.setattr(direction, "_ablate", unexpected_ablation)
    live = forecast_direction(data)
    for diag, forecast in zip(result["horizons"], live["horizons"], strict=True):
        stats = forecast["backtest"]
        assert diag["hours"] == forecast["hours"]
        assert diag["n"] == stats["n"]
        assert diag["brier"] == stats["brier"]
        groups = {g["group"]: g for g in diag["groups"]}
        assert groups.keys() == {"returns", "buyer_share", "volume", "close_position"}
        assert groups["buyer_share"]["delta_brier"] == pytest.approx(0)
        for group in groups.values():
            assert group["delta_brier"] == pytest.approx(group["brier_without"] - stats["brier"])


def test_v2_probability_choices_use_only_completed_matched_training_paths():
    from candle.direction import _predictions

    start = pd.Timestamp("2024-05-01", tz="UTC")
    times = utc_index(pd.date_range(start - pd.DateOffset(years=2, days=2), start + 2 * HOUR, freq="h"))
    rng = np.random.default_rng(391)
    x = rng.normal(size=(len(times), 7))
    x[::31, 4] = np.nan  # Missing buyer inputs exclude rows even for sign-only models.
    move = rng.choice([-1.0, 0.0, 1.0], len(times))
    move[::37] = np.nan  # An incomplete outcome path.
    reversal = rng.random(len(times)) < 0.5
    reversal[-3:] = [True, False, True]
    test = times >= start
    x[test] = 1
    for h in (1, 4, 24):
        fit = (
            (times >= start - pd.DateOffset(years=2)) & (times <= start - h * HOUR)
            & np.isfinite(x).all(axis=1) & np.isfinite(move)
        )
        predictions = _predictions(times, x, move, h, reversal, diagnostics=True)
        # Replace every outcome that did not belong to this month's fit.
        changed = np.where(fit, move, -100)
        # Incomplete paths stay incomplete.
        changed[np.isnan(move)] = np.nan
        replay = _predictions(times, x, changed, h, reversal, diagnostics=True)
        for name, p in predictions.items():
            np.testing.assert_array_equal(p[test], replay[name][test])
        up = move[fit] > 0
        rate = ((reversal[fit] == up).sum() + 0.5) / (len(up) + 1)
        expected = np.array([rate, 1 - rate, rate])
        np.testing.assert_allclose(predictions["symmetric"][test], expected)
        np.testing.assert_allclose(predictions["baseline"][test], up.mean())
        old = predictions["previous"][test]
        v2 = {1: old, 4: (old + expected) / 2, 24: expected}
        np.testing.assert_allclose(predictions["current"][test], v2[h])


def test_diagnostics_match_forecasts_on_each_disjoint_utc_schedule():
    # Exactly one complete day of tests. Only offset zero has matured at 24h.
    bars = _history(122)
    result = diagnose_direction(bars)
    forecast = forecast_direction(bars)
    assert result["previous_model"] == forecast["previous_model"] == "hourly_logit_v1"
    assert result["model"] == forecast["model"] == "hourly_direction_v2"
    assert forecast["horizons"][0]["prob_up"] == forecast["horizons"][0]["previous_prob_up"]
    for diag, row in zip(result["horizons"], forecast["horizons"], strict=True):
        h = row["hours"]
        assert diag["method"] == row["method"]
        assert diag["by_utc_offset"][0] == {"offset": 0, **diag["comparison"]}
        assert [r["offset"] for r in diag["by_utc_offset"]] == list(range(h))
        assert sum(r["n"] for r in diag["by_utc_offset"]) == 24 - h + 1
        assert sum(r["n"] for r in diag["by_regime"]) == sum(r["n"] for r in diag["by_year"]) == 24 // h
        scores = diag["comparison"]["models"]
        assert scores["current"]["brier"] == row["backtest"]["brier"]
        assert scores["previous"]["brier"] == row["backtest"]["previous_brier"]
        assert scores["previous"]["hit_rate"] == row["backtest"]["previous_hit_rate"]
        assert scores["even"]["brier"] == 0.25
        assert scores["even"]["hit_rate"] == 0.5
        assert scores["current"] == scores[{1: "previous", 4: "blend", 24: "symmetric"}[h]]
        if h == 24:
            assert diag["by_utc_offset"][1]["models"]["current"]["brier"] is None
            assert diag["paired_weeks"] == {"weeks": 1, "gaps": {}}
            assert diag["groups"][0]["brier_without"] == 0.25


def test_all_offsets_exclude_missing_paths_and_incomplete_feature_histories():
    bars = _history(140)
    # One missing close invalidates h earlier target windows and 169
    # subsequent origins (including that close) for every competing model.
    full = diagnose_direction(bars)
    sparse = diagnose_direction(bars.drop(bars.index[-220]))
    for before, after in zip(full["horizons"], sparse["horizons"], strict=True):
        h = before["hours"]
        count = sum(r["n"] for r in before["by_utc_offset"])
        assert count - sum(r["n"] for r in after["by_utc_offset"]) == 169 + h
        if h in (4, 24):
            metrics = after["comparison"]["models"]
            for name, interval in after["paired_weeks"]["gaps"].items():
                gap = metrics["current"]["brier"] - metrics[name]["brier"]
                assert interval["delta_brier"] == pytest.approx(gap)
                assert interval["low"] <= gap <= interval["high"]
