"""Offline paired experiments on archived, pre-close numerical signals."""

import json

import numpy as np
import pandas as pd
import pytest

from candle import direction
from candle.core import utc_index, utc_timestamp
from candle.intel_eval import _history, _joined, evaluate_signals
from candle.intelligence import SIGNALS, _archive

HOUR = pd.Timedelta(hours=1)
MIN = pd.Timedelta(minutes=1)
START = utc_timestamp("2025-01-01")
TEST = utc_timestamp("2025-05-01")


def _reading(stamp, value=0.25):
    return {
        "status": "ok", "as_of": stamp.isoformat(), "checked_at": stamp.isoformat(),
        "expires_at": (stamp + 15 * MIN).isoformat(), "values": {"imbalance": value},
    }


def _snapshot(stamp, signals):
    return {"observed_at": stamp.isoformat(), "signals": signals}


def _hourly():
    idx = utc_index(pd.date_range(START, TEST + 72 * HOUR, freq="h"))
    rng = np.random.default_rng(67)
    # A synthetic precursor drawn before each following move, independent of other inputs.
    precursor = rng.uniform(-1, 1, size=len(idx))
    step = 0.005 * precursor + rng.normal(0, 0.002, len(idx))
    prices = 100 * np.exp(np.r_[0, step.cumsum()])
    bars = pd.DataFrame({
        "open": prices[:-1], "close": prices[1:],
        "high": np.maximum(prices[:-1], prices[1:]) * 1.001,
        "low": np.minimum(prices[:-1], prices[1:]) * 0.999,
        "volume": rng.uniform(1, 2, len(idx)), "taker_buy_volume": rng.uniform(0, 1, len(idx)),
    }, index=idx)
    return bars, precursor


def test_receipt_beats_source_date_and_missing_supersedes_previous(tmp_path):
    path = tmp_path / "intelligence.jsonl"
    path.write_bytes(b'invalid\n{"format":0}\n\xff\n')
    for offset, value in ((-10, 0.1), (1, 0.3), (-1, 0.2)):
        stamp = START + offset * MIN
        # A source timestamp cannot make an item visible before it was received.
        _archive(path, _snapshot(stamp, {"order_book": _reading(START - 10 * MIN, value)}))
    _archive(path, _snapshot(START + 3 * MIN, {}))
    _archive(path, _snapshot(START + HOUR, {}))
    cutoff = START + 4 * MIN
    history = _history(path, cutoff)
    assert len(history) == 4
    times = utc_index([START - HOUR, START, START + MIN, cutoff])
    actual = _joined(times, history)["order_book"]
    np.testing.assert_allclose(actual, [np.nan, 0.2, 0.3, np.nan], equal_nan=True)


@pytest.mark.parametrize("error", [
    "expiry", "ttl", "future", "late_check", "bad_zone", "absent", "nan", "stale", "null",
])
def test_join_rejects_invalid_or_stale_signal(error):
    seen = START - MIN
    item = _reading(seen)
    if error == "expiry":
        item["expires_at"] = START.isoformat()
    elif error == "ttl":
        item["as_of"] = (START - 15 * MIN).isoformat()
    elif error == "future":
        item["as_of"] = (START + MIN).isoformat()
    elif error == "late_check":
        item["checked_at"] = START.isoformat()
    elif error == "bad_zone":
        item["checked_at"] = "2024-12-31T23:59:00"
    elif error == "absent":
        item["values"] = {}
    elif error == "nan":
        item["values"]["imbalance"] = float("nan")
    elif error == "stale":
        item["status"] = "stale"
    else:
        item = None
    result = _joined(utc_index([START]), {seen: {"order_book": item}})
    assert np.isnan(result["order_book"][0])


def test_unavailable_and_insufficient_history(tmp_path):
    path = tmp_path / "intelligence.jsonl"
    result = evaluate_signals(path, pd.DataFrame(), as_of=TEST)
    assert result["observations"] == 0 and set(result["signals"]) == set(SIGNALS)
    assert not path.exists()
    bars, _ = _hourly()
    _archive(path, _snapshot(TEST, {"order_book": _reading(TEST)}))
    result = evaluate_signals(path, bars, as_of=TEST + HOUR)
    signal = result["signals"]["order_book"]
    assert result["observations"] == signal["eligible_hours"] == 1
    assert all(r["n"] == 0 and r["delta_brier"] is None for r in signal["horizons"])
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert evaluate_signals(path, bars.drop(columns="taker_buy_volume"), as_of=TEST) == {
        **result, "signals": {**result["signals"], "order_book": {**signal, "eligible_hours": 0}}
    }


def test_paired_monthly_fits_and_disjoint_completed_targets(tmp_path, monkeypatch):
    path = tmp_path / "intelligence.jsonl"
    bars, precursor = _hourly()
    end = TEST + 48 * HOUR
    with path.open("w") as file:
        for i, stamp in enumerate(bars.index):
            # Reduce the training sample deliberately. The control must also lose these rows.
            item = _reading(stamp, float(precursor[i]))
            signals = {"order_book": item} if stamp >= TEST or i % 17 else {}
            file.write(json.dumps({"format": 1, **_snapshot(stamp, signals)}) + "\n")
    calls = []
    walk = direction._walk_forward

    def paired(times, x, move, h):
        calls.append((h, np.isfinite(x).all(axis=1)))
        return walk(times, x, move, h)

    monkeypatch.setattr(direction, "_walk_forward", paired)
    result = evaluate_signals(path, bars, as_of=end)
    signal = result["signals"]["order_book"]
    assert signal["feature"] == "imbalance"
    assert len(calls) == 6
    for (h1, valid1), (h2, valid2) in zip(calls[::2], calls[1::2], strict=True):
        assert h1 == h2 and valid1.sum() == signal["eligible_hours"]
        np.testing.assert_array_equal(valid1, valid2)
    assert [r["n"] for r in signal["horizons"]] == [48, 12, 2]
    for row in signal["horizons"]:
        assert row["delta_brier"] == pytest.approx(row["extended_brier"] - row["base_brier"])
    assert signal["horizons"][0]["delta_brier"] < 0
    assert result["signals"]["etf_flows"]["eligible_hours"] == 0
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    # Even the bar stamped at the cutoff has not yet closed.
    bars.loc[end:, "close"] = 0
    assert result == evaluate_signals(path, bars, as_of=end)
    early = evaluate_signals(path, bars, as_of=TEST)
    assert all(r["n"] == 0 for r in early["signals"]["order_book"]["horizons"])

    # A missing taker reading at the cutoff rules out a new live call. It cannot
    # invalidate earlier predictions, even those whose target is this very close.
    bars.loc[end - HOUR, "taker_buy_volume"] = np.nan
    assert direction.forecast_direction(bars, as_of=end) is None
    observed = evaluate_signals(path, bars, as_of=end)["signals"]["order_book"]
    assert observed["eligible_hours"] == signal["eligible_hours"] - 1
    assert observed["horizons"] == signal["horizons"]
    diagnostics = direction.diagnose_direction(bars, as_of=end)
    assert [r["n"] for r in diagnostics["horizons"]] == [48, 12, 2]


@pytest.mark.parametrize(("key", "bad"), [
    ("order_book", 1.01), ("order_book", -1.01), ("news_sentiment", -2),
    ("open_interest", -10), ("liquidations", -0.01), ("large_transfers", 1.1),
    ("economic_calendar", -1),
])
def test_replay_drops_out_of_range_archived_values(key, bad):
    item = _reading(START)
    item["values"] = {SIGNALS[key][1]: bad}
    if key == "economic_calendar":
        item["values"]["complete"] = 1
    result = _joined(utc_index([START]), {START: {key: item}})
    assert np.isnan(result[key][0])


@pytest.mark.parametrize("complete", [None, 0, 1])
def test_require_explicit_calendar_completeness_on_write_and_replay(tmp_path, complete):
    key = "economic_calendar"
    item = _reading(START)
    item["values"] = {"within_24h": 0}
    if complete is not None:
        item["values"]["complete"] = complete
    path = tmp_path / "intelligence.jsonl"
    _archive(path, _snapshot(START, {key: item}))
    assert (key in _history(path, START)[START]) == (complete == 1)
    # An older archive can contain incomplete calendars even if new writes omit them.
    seen = _joined(utc_index([START]), {START: {key: item}})[key][0]
    if complete == 1:
        assert seen == 0
    else:
        assert np.isnan(seen)
