"""Hand checks and an independent row-by-row reconstruction of paired resampling."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from candle.tide.metrics import evaluate


def _rows():
    return pd.DataFrame({
        "price": 100, "actual": [110, 90, 100, 105], "median": [108, 96, 101, 103],
        "lo_80": [97, 94, 99, 99], "hi_80": [110, 104, 101, 104],
        "prob_up": [0.8, 0.7, 0.4, 0.5], "baseline_up": [0.6, 0.4, 0.2, 0.5],
        "pump": [1, 1, 0, 0], "prob_pump": [0.8, 0.6, 0.6, 0.2], "baseline_pump": 0.2,
        "warn_pump": [True, True, True, False],
        "dump": [1, 0, 1, 1], "prob_dump": [0.7, 0.3, 0.2, 0.3], "baseline_dump": 0.3,
        "warn_dump": [True, False, False, False],
        "signal": ["Up", "Up", "Down", "No clear signal"],
    }, index=pd.date_range("2023-01-01", periods=4, freq="4h", tz="UTC"))


def test_direction_and_conditional_calls_are_distinct():
    frame = _rows()
    before = frame.copy()
    result = evaluate(frame, np.int64(4))
    pd.testing.assert_frame_equal(frame, before)
    json.dumps(result, allow_nan=False)
    assert result["first_origin"] == "2023-01-01T00:00:00Z"
    assert result["last_origin"] == "2023-01-01T12:00:00Z"
    d = result["direction"]
    assert (d["n"], d["nonflat"], d["flat"], d["up"], d["tied"]) == (4, 3, 1, 2, 1)
    assert d["accuracy"] == 2.5 / 4
    assert d["nonflat_accuracy"] == 1.5 / 3
    assert d["always_up"] == 0.5
    assert d["accuracy_gain"] == 0.125
    assert d["brier"] == pytest.approx(0.94 / 4)
    assert d["baseline_brier"] == pytest.approx(0.61 / 4)
    assert d["brier_skill"] == pytest.approx(1 - 0.94 / 0.61)
    assert d["brier_skill_vs_even"] == pytest.approx(0.06)
    assert d["ci95"]["accuracy"] is None
    s = result["signal"]
    assert (s["calls"], s["up"], s["down"], s["hits"]) == (3, 2, 1, 2)
    assert s["coverage"] == 3 / 4
    assert s["precision"] == 2 / 3
    assert s["always_up"] == s["accuracy_gain"] == 1 / 3


def test_prices_compare_losses_on_identical_rows_and_score_both_tails():
    p = evaluate(_rows(), 4)["price"]
    assert p["mae"] == 11 / 4
    assert p["no_change_mae"] == 25 / 4
    assert p["mae_skill"] == 14 / 25
    assert p["mape"] == pytest.approx((2 / 110 + 6 / 90 + 1 / 100 + 2 / 105) / 4)
    assert p["mdape"] == pytest.approx((2 / 110 + 2 / 105) / 2)
    assert p["no_change_mdape"] == pytest.approx((5 / 105 + 10 / 110) / 2)
    assert p["coverage_80"] == 0.5  # A touch at the upper endpoint counts.
    assert p["width_80"] == 30 / 4
    assert p["interval_score_80"] == (13 + 50 + 2 + 15) / 4


def test_simultaneous_touches_tied_scores_and_distinct_false_alarm_denominators():
    result = evaluate(_rows(), 4)
    p = result["pump"]
    assert (p["alerts"], p["events"], p["hits"], p["misses"], p["false_alarms"]) == (3, 2, 2, 0, 1)
    assert p["precision"] == 2 / 3
    assert p["recall"] == 1
    assert p["false_alarm_rate"] == 1 / 2
    assert p["false_share"] == 1 / 3
    assert p["average_precision"] == pytest.approx(5 / 6)
    assert p["auc"] == 7 / 8
    assert p["brier_skill"] == pytest.approx(1 - 0.6 / 1.36)
    d = result["dump"]
    assert (d["alerts"], d["events"], d["hits"], d["misses"]) == (1, 3, 1, 2)
    assert d["precision"] == 1 and d["recall"] == 1 / 3


def test_joint_touch_counts_both_once_and_includes_the_half_probability_boundary():
    frame = _rows().assign(dump=[1, 0, 1, 0], prob_either=[0.75, 0.50, 0.45, 0.10],
                           baseline_either=0.4, warn_either=[True, True, False, False])
    result = evaluate(frame, 4)
    assert result["pump"]["events"] == result["dump"]["events"] == 2
    e = result["either"]
    assert (e["events"], e["alerts"], e["hits"], e["misses"]) == (3, 2, 2, 1)
    assert e["precision"] == 1 and e["recall"] == 2 / 3
    assert e["brier"] == pytest.approx((0.25**2 + 0.5**2 + 0.55**2 + 0.10**2) / 4)
    assert e["baseline_brier"] == pytest.approx((3 * 0.6**2 + 0.4**2) / 4)
    assert "either" not in evaluate(_rows(), 4)
    with pytest.raises(ValueError, match="warn_either"):
        evaluate(frame.assign(warn_either=[True, False, False, False]), 4)


def test_empty_flat_and_single_class_have_no_invented_success_rates():
    frame = _rows().drop(columns="signal").assign(actual=100, pump=0, dump=1, baseline_pump=0,
                                                 warn_pump=False, warn_dump=False)
    for rows in (frame, frame.iloc[:0]):
        result = evaluate(rows, 4)
        json.dumps(result, allow_nan=False)
        assert result["direction"]["nonflat_accuracy"] is None
        assert result["price"]["mae_skill"] is None
        assert result["pump"]["auc"] is None and result["pump"]["average_precision"] is None
        assert result["pump"]["brier_skill"] is None
        assert result["pump"]["precision"] is None and result["pump"]["recall"] is None
        assert result["dump"]["false_alarm_rate"] is None
        assert result["signal"]["calls"] == 0 and result["signal"]["precision"] is None
    assert evaluate(frame.iloc[:0], 4)["price"]["mae"] is None


def _weeks():
    # Entirely different row counts per calendar week, with two missing weeks.
    frame = pd.concat([_rows()] * 35, ignore_index=True)
    frame.index = pd.date_range("2023-02-01", periods=len(frame), freq="D", tz="UTC")
    day = np.arange(len(frame))
    return frame[(day % 7 <= 2 + day // 7 % 5) & ~np.isin(day // 7, [7, 15])]


def test_paired_bootstrap_matches_explicit_resampling_of_gapped_weeks():
    frame = _weeks()
    result = evaluate(frame, 24, resamples=300)
    assert result == evaluate(frame, 24, resamples=300)
    json.dumps(result, allow_nan=False)
    info = result["uncertainty"]
    assert (info["block_hours"], info["blocks"]) == (168, 18)
    groups = [g for _, g in frame.groupby((frame.index - frame.index[0]).days // 7)]
    rng = np.random.default_rng(info["seed"])
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=300)
    # Independently rebuild each sample as rows, without access to the scorer's grouped sums.
    samples = []
    a, p, m, pump, warn = frame[["actual", "prob_up", "median", "pump", "warn_pump"]].to_numpy(float).T
    week = [frame.index.get_indexer(g.index) for g in groups]
    for counts in draws:
        i = np.concatenate([g for k, g in zip(counts, week) for _ in range(k)])
        up = a[i] > 100
        correct = np.where(p[i] == 0.5, 0.5, (p[i] > 0.5) == up)
        samples.append([
            correct.mean() - up.mean(),
            1 - np.mean((p[i] - up) ** 2) / 0.25,
            1 - abs(a[i] - m[i]).mean() / abs(a[i] - 100).mean(),
            pump[i][warn[i] == 1].mean(),
        ])
    intervals = np.quantile(samples, [0.025, 0.975], axis=0).T
    for (section, key), interval in zip([
        ("direction", "accuracy_gain"), ("direction", "brier_skill_vs_even"),
        ("price", "mae_skill"), ("pump", "precision"),
    ], intervals):
        assert result[section]["ci95"][key] == pytest.approx(interval)


def test_too_few_alert_blocks_do_not_produce_an_interval():
    frame = _weeks()
    frame["warn_pump"] = frame.index < frame.index[45]
    result = evaluate(frame, 24)
    assert result["direction"]["ci95"]["accuracy"] is not None
    assert result["pump"]["precision"] is not None
    assert result["pump"]["ci95"]["precision"] is None
    assert evaluate(frame, 24, resamples=0)["direction"]["ci95"]["accuracy"] is None


@pytest.mark.parametrize("key,value", [
    ("price", 0), ("actual", np.nan), ("baseline_pump", 1.01), ("warn_dump", -1),
    ("pump", 2), ("prob_up", np.inf), ("median", 200), ("signal", "unknown"),
])
def test_bad_rows_cannot_silently_change_comparison_set(key, value):
    with pytest.raises(ValueError):
        evaluate(_rows().assign(**{key: value}), 4)


@pytest.mark.parametrize("case", ["naive", "overlapping", "reversed", "duplicate", "off_grid"])
def test_refuse_invalid_forecast_origins(case):
    frame = _rows()
    if case == "naive":
        frame.index = frame.index.tz_localize(None)
    elif case == "overlapping":
        frame.index = pd.date_range("2023-01-01", periods=4, freq="h", tz="UTC")
    elif case == "reversed":
        frame = frame.iloc[::-1]
    elif case == "duplicate":
        frame = pd.concat([frame, frame.iloc[[-1]]])
    else:
        frame.index += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError):
        evaluate(frame, 4)
