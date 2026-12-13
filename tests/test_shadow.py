"""Live shadow results use only first-issued forecasts and complete hourly paths."""

import json
import math

import pandas as pd
import pytest

from candle.core import utc_index, utc_timestamp
from candle.data.validate import iso
from candle.shadow import record_and_score, score

ORIGIN = utc_timestamp("2026-01-02")
HOUR = pd.Timedelta(hours=1)


def _bars():
    index = utc_index(pd.date_range(ORIGIN - HOUR, periods=27, freq="h"))
    frame = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=index,
    )
    frame.loc[ORIGIN, ["high", "low", "close"]] = [102, 98, 101]
    frame.loc[ORIGIN + 3 * HOUR, ["low", "close"]] = [95, 95]
    return frame


def _forecasts(origin=ORIGIN, price=100.0):
    common = {"origin": iso(origin), "origin_price": price}
    direction = {**common, "regime": "Bullish", "model": "v1", "horizons": []}
    touches = {**common, "horizons": []}
    for h, prob, signal in ((1, 0.6, "Up"), (4, 0.4, "Down"), (24, 0.5, "No clear signal")):
        times = {"hours": h, "target_time": iso(origin + h * HOUR)}
        direction["horizons"].append({
            **times, "prob_up": prob, "signal": signal, "lo_80": 99, "hi_80": 101,
            "baseline_lo_80": 95, "baseline_hi_80": 105,
            "baseline_up": 0.45, "reversal_up": False, "backtest": {"n": 9999},
        })
        touches["horizons"].append({
            **times, "pump_price": 102, "dump_price": 98, "prob_pump": 0.7,
            "prob_dump": 0.6, "baseline_pump": 0.2, "baseline_dump": 0.1,
        })
    return direction, touches


def test_first_issue_wins_even_if_forecasts_or_model_change(tmp_path):
    path = tmp_path / "artifacts" / "shadow.jsonl"
    direction, touches = _forecasts()
    result = record_and_score(path, direction, touches, _bars(), ORIGIN)
    assert result["appended"] and result["records"] == 1
    assert all(h["pending"] == 1 and h["n"] == h["touch_n"] == 0 for h in result["horizons"])
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    original = path.read_bytes()
    assert b"backtest" not in original
    direction["horizons"][0]["prob_up"] = 0.2
    assert not record_and_score(path, direction, None, _bars(), ORIGIN)["appended"]
    assert path.read_bytes() == original
    direction["model"] = "v2"
    changed = record_and_score(path, direction, None, _bars(), ORIGIN)
    assert changed["appended"] and changed["records"] == 1 and changed["models"] == ["v1", "v2"]
    assert path.read_bytes().startswith(original)
    assert score(path, _bars(), ORIGIN + HOUR, model="v1")["horizons"][0]["hit_rate"] == 1
    assert score(path, _bars(), ORIGIN + HOUR, model="v2")["horizons"][0]["hit_rate"] == 0


def test_score_when_targets_mature_and_both_barriers_hit(tmp_path):
    path = tmp_path / "shadow.jsonl"
    record_and_score(path, *_forecasts(), _bars(), ORIGIN)
    original = path.read_bytes()
    first, four, day = score(path, _bars(), ORIGIN + HOUR)["horizons"]
    assert first["n"] == first["n_direction"] == first["touch_n"] == 1
    assert first["coverage_80"] == first["hit_rate"] == first["always_up_hit_rate"] == 1
    assert first["reversal_hit_rate"] == 0
    assert first["brier"] == pytest.approx(0.4 ** 2)
    assert first["baseline_brier"] == pytest.approx(0.55 ** 2)
    assert first["brier_gap"] == pytest.approx(0.4 ** 2 - 0.55 ** 2)
    assert first["interval_score"] == pytest.approx(math.log(101 / 99))
    assert first["baseline_interval_score"] == pytest.approx(math.log(105 / 95))
    assert first["strong_coverage"] == first["strong_hit_rate"] == 1
    assert first["reliability"][0]["observed_up"] == 1
    assert first["pump_rate"] == first["dump_rate"] == 1
    assert first["touch_brier"] == pytest.approx((0.3 ** 2 + 0.4 ** 2) / 2)
    assert first["touch_baseline_brier"] == pytest.approx((0.8 ** 2 + 0.9 ** 2) / 2)
    assert four["pending"] == day["pending"] == 1
    result = score(path, _bars(), ORIGIN + 24 * HOUR)
    _, four, day = result["horizons"]
    assert four["coverage_80"] == four["always_up_hit_rate"] == 0
    assert four["interval_score"] == pytest.approx(math.log(101 / 99) + 10 * math.log(99 / 95))
    assert four["baseline_coverage_80"] == 1
    assert four["strong_n"] == four["hit_rate"] == four["reversal_hit_rate"] == 1
    assert day["n"] == 1 and day["n_direction"] == 0
    assert day["hit_rate"] is day["strong_hit_rate"] is None
    assert day["brier"] == 0.25
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert path.read_bytes() == original


def test_missing_or_broken_bars_never_shorten_a_path(tmp_path):
    path = tmp_path / "shadow.jsonl"
    record_and_score(path, *_forecasts(), _bars(), ORIGIN)
    broken = _bars()
    broken.loc[ORIGIN + HOUR, "volume"] = 0
    for bars in (broken, _bars().drop(ORIGIN + HOUR)):
        first, four, day = score(path, bars, ORIGIN + 24 * HOUR)["horizons"]
        assert first["n"] == first["touch_n"] == 1
        assert four["n"] == day["n"] == four["touch_n"] == day["touch_n"] == 0
        assert four["missing"] == day["missing"] == 1


def test_issued_calls_score_the_saved_side_separately_from_raw_odds(tmp_path):
    path = tmp_path / "shadow.jsonl"
    bars = _bars()
    cases = [
        (100, .57, "Up"),               # correct at 101
        (101, .35, "No clear signal"),  # strong odds, abstained at 100
        (100, .57, "Up"),               # flat, excluded
        (100, .43, "Down"),             # correct at 95
        (95, .45, "Down"),              # wrong at 100
    ]
    for i, (price, p, signal) in enumerate(cases):
        origin = ORIGIN + i * HOUR
        d, _ = _forecasts(origin, price)
        d["model"] = "hourly_direction_v3"
        d["horizons"] = d["horizons"][:1]
        d["horizons"][0].update(prob_up=p, signal=signal)
        record_and_score(path, d, None, bars, origin)
    first = score(path, bars, ORIGIN + 5 * HOUR)["horizons"][0]
    for row in (first, first["recent"], first["by_regime"]["Bullish"]):
        assert row["n_direction"] == 4
        assert row["signal_n"] == 3
        assert row["signal_hit_rate"] == pytest.approx(2 / 3)
        assert row["signal_coverage"] == .75
        assert row["strong_n"] == 1 and row["strong_hit_rate"] == 1
        assert row["strong_coverage"] == .25


def test_saved_abstention_is_never_replaced_by_raw_odds(tmp_path):
    path = tmp_path / "shadow.jsonl"
    d, _ = _forecasts()
    d["horizons"][0].update(prob_up=.65, signal="No clear signal")
    d["horizons"][1].update(prob_up=.70, signal="Down")
    record_and_score(path, d, None, _bars(), ORIGIN)
    first, four, day = score(path, _bars(), ORIGIN + 4 * HOUR)["horizons"]
    assert first["signal_n"] == first["signal_coverage"] == 0
    assert first["signal_hit_rate"] is None and first["strong_hit_rate"] == 1
    assert four["signal_hit_rate"] == 1 and four["strong_hit_rate"] == 0
    assert day["signal_n"] == 0 and day["signal_coverage"] is None


def test_no_late_early_or_backfilled_forecasts(tmp_path):
    path = tmp_path / "shadow.jsonl"
    for offset in ("-1s", "301s", "1h", "1d"):
        result = record_and_score(path, *_forecasts(), _bars(), ORIGIN + pd.Timedelta(offset))
        assert not result["appended"] and result["skipped_reason"]
        assert result["records"] == 0 and not path.exists()
    issued = ORIGIN + pd.Timedelta(minutes=5)
    assert record_and_score(path, *_forecasts(), _bars(), issued)["appended"]
    assert score(path, _bars(), ORIGIN)["records"] == 0
    assert not record_and_score(path, *_forecasts(ORIGIN - HOUR), _bars(), ORIGIN - HOUR)["appended"]
    assert len(path.read_text().splitlines()) == 1


def test_unreadable_duplicate_and_torn_lines(tmp_path, caplog):
    path = tmp_path / "shadow.jsonl"
    record_and_score(path, *_forecasts(), _bars(), ORIGIN)
    original = path.read_bytes()
    rec = json.loads(original)
    rec["horizons"][1]["prob_up"] = 2
    damaged = original * 2 + json.dumps(rec).encode() + b'\n\xff\n{"format":'
    path.write_bytes(damaged)
    d, t = _forecasts(ORIGIN + HOUR, 101)
    d["regime"] = "Bearish"
    d["horizons"][0]["prob_up"] = 0.5
    result = record_and_score(path, d, t, _bars(), ORIGIN + HOUR)
    assert result["appended"] and result["records"] == 2
    assert "skipping unreadable" in caplog.text
    assert path.read_bytes().startswith(damaged + b"\n")
    first = score(path, _bars(), ORIGIN + 2 * HOUR)["horizons"][0]
    assert first["n"] == 2 and first["strong_coverage"] == 0.5
    assert first["by_regime"]["Bullish"]["hit_rate"] == 1
    assert first["by_regime"]["Bearish"]["hit_rate"] == 0.5


def test_touch_only_and_mismatched_origin(tmp_path):
    path = tmp_path / "shadow.jsonl"
    direction, touches = _forecasts()
    assert record_and_score(path, None, touches, _bars(), ORIGIN)["appended"]
    row = score(path, _bars(), ORIGIN + HOUR)["horizons"][0]
    assert row["touch_n"] == 1 and row["n"] == row["issued"] == 0
    touches["origin_price"] = 9999
    assert record_and_score(path, direction, touches, _bars(), ORIGIN)["appended"]
    row = score(path, _bars(), ORIGIN + HOUR)["horizons"][0]
    assert row["n"] == 1 and row["touch_n"] == 0


def test_recent_is_rolling_time_not_last_n_forecasts(tmp_path):
    path = tmp_path / "shadow.jsonl"
    gap = pd.Timedelta(days=31)
    bars = pd.concat([_bars(), _bars().shift(freq=gap)])
    record_and_score(path, *_forecasts(), bars, ORIGIN)
    d, t = _forecasts(ORIGIN + gap)
    d["horizons"][0]["prob_up"] = 0.3
    record_and_score(path, d, t, bars, ORIGIN + gap)
    first = score(path, bars, ORIGIN + gap + HOUR)["horizons"][0]
    assert first["n"] == 2 and first["recent"]["n"] == 1
    assert first["recent"]["brier_gap"] == pytest.approx(0.7 ** 2 - 0.55 ** 2)
    assert first["by_regime"]["Bullish"]["recent"]["hit_rate"] == 0
    assert first["recent"]["reliability"][0]["mean_prob_up"] == 0.3
    stale = score(path, bars, ORIGIN + gap * 2)["horizons"][0]
    assert stale["n"] == 2 and stale["recent"]["n"] == 0
    assert stale["recent"]["brier_gap"] is stale["recent"]["interval_score"] is None
