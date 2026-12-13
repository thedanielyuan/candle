"""Market snapshots are causal, JSON-safe and honest about missing observations."""

import json

import numpy as np
import pandas as pd
import pytest

from candle.core import utc_timestamp
from candle.market import market_snapshot

END = utc_timestamp("2026-01-01")
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def bars(days=31):
    return pd.DataFrame(
        {"close": 100.0, "high": 101.0, "low": 99.0, "volume": 10.0},
        index=pd.date_range(end=END - HOUR, periods=24 * days, freq="h"),
    )


def test_exact_lookbacks_and_volume_exclude_incomplete_bars():
    hourly = bars()
    hourly.loc[END - DAY:, "volume"] = 20
    hourly.loc[END - DAY - HOUR, ["high", "low", "close"]] = [300, 1, 80]
    hourly.loc[END - HOUR, ["high", "low", "close"]] = [120, 90, 110]
    hourly.loc[END] = [500, 800, 2, 10000]  # still in progress
    snapshot = market_snapshot({"btc_1h": hourly}, "2026-01-01T01:00:00+01:00")
    assert snapshot["price"] == 110
    assert snapshot["as_of"] == "2026-01-01T00:00:00Z"
    assert snapshot["high_24h"] == 120 and snapshot["low_24h"] == 90
    assert snapshot["change_24h"] == pytest.approx(110 / 80 - 1)
    assert snapshot["change_7d"] == pytest.approx(0.10)
    assert snapshot["volume_btc_24h"] == 24 * 20
    assert snapshot["volume_ratio"] == 2
    assert market_snapshot({"btc_1h": hourly.iloc[:-1]}, END) == snapshot


def test_history_shows_recorded_prices_and_closing_times():
    hourly = bars(400)
    older = pd.DataFrame({"close": [2.5, 10000]}, index=[END - 500 * DAY, END - 10 * DAY])
    raw = {"btc_1h": hourly, "btc_1d_bitstamp": older}
    snapshot = market_snapshot(raw, END)
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot
    history = snapshot["history"]
    assert {k: len(history[k]) for k in ("24H", "7D", "30D", "1Y")} == {
        "24H": 25, "7D": 169, "30D": 721, "1Y": 366
    }
    assert history["All"][0] == [int((END - 499 * DAY).timestamp()), 2.5]
    assert len(history["All"]) < 75
    for points in history.values():
        assert points[-1] == [int(END.timestamp()), 100.0]
        assert all(p < 10000 for _, p in points)
        times = [t for t, _ in points]
        assert times == sorted(set(times))


def test_gaps_do_not_shift_changes_or_create_spurious_moves():
    hourly = bars().drop(END - 2 * HOUR)
    hourly.loc[END - HOUR, "close"] = 90
    snapshot = market_snapshot({"btc_1h": hourly}, END)
    for key in ("high_24h", "low_24h", "volume_btc_24h", "volume_ratio", "change_1h"):
        assert snapshot[key] is None
    assert snapshot["change_24h"] == pytest.approx(-0.1)
    assert len(snapshot["history"]["24H"]) == 24
    assert snapshot["moves"] == []
    assert market_snapshot({}, END) is None
    assert market_snapshot({"btc_1h": hourly}, END + HOUR) is None


def test_largest_moves_both_directions_keep_recent_windows_only():
    hourly = bars()
    hourly.loc[END - 10 * DAY, "close"] = 135  # too old
    hourly.loc[END - 25 * HOUR, "close"] = 94
    hourly.loc[END - 5 * HOUR, "close"] = 103
    hourly.loc[END - 2 * HOUR, "close"] = 99
    moves = market_snapshot({"btc_1h": hourly}, END)["moves"]
    assert len(moves) == 6
    assert all("2025-12-31" <= event["time"] for event in moves)
    latest = {event["hours"]: event["change"] for event in moves if event["time"] == "2026-01-01T00:00:00Z"}
    assert latest == pytest.approx({1: 100 / 99 - 1, 4: 100 / 103 - 1, 24: 100 / 94 - 1})


def test_signals_observe_publication_delays_and_mark_stale_data():
    raw = {
        "btc_1h": bars(1),
        "funding": pd.DataFrame({"funding_rate": [-0.0004, 0.003]}, index=[END - 8 * HOUR, END]),
        "fng": pd.DataFrame({"value": [5, 99]}, index=[END - 3 * DAY, END]),
        "dvol": pd.DataFrame({"close": [70, 80, 120]}, index=[END - 2 * HOUR, END - HOUR, END]),
    }
    snapshot = market_snapshot(raw, END)
    assert snapshot["signals"] == {
        "funding": {"value": -0.0004, "as_of": "2025-12-31T16:01:00Z", "stale": False},
        "fng": {"value": 5.0, "as_of": "2025-12-29T01:00:00Z", "stale": True},
        "dvol": {"value": 80.0, "as_of": "2026-01-01T00:00:00Z", "stale": False},
    }
    raw["dvol"] = pd.DataFrame({"close": [50, 200]}, index=[END - DAY, END])
    assert market_snapshot(raw, END)["signals"]["dvol"] == {
        "value": 50.0, "as_of": "2026-01-01T00:00:00Z", "stale": False
    }


def test_nonfinite_and_missing_data_never_leak_into_json():
    hourly = bars()
    hourly["volume"] = 0
    hourly.loc[END - 2 * HOUR, "high"] = np.inf
    raw = {"btc_1h": hourly, "fng": pd.DataFrame({"value": [np.nan]}, index=[END - DAY])}
    snapshot = market_snapshot(raw, END)
    assert snapshot["signals"] == {"funding": None, "dvol": None, "fng": None}
    assert snapshot["high_24h"] is None and snapshot["volume_ratio"] is None
    assert snapshot["volume_btc_24h"] == 0
    json.dumps(snapshot, allow_nan=False)
    hourly.loc[END - HOUR, "close"] = np.nan
    assert market_snapshot(raw, END) is None


def test_taker_share_is_volume_weighted_gap_safe_and_causal():
    hourly = bars()
    hourly["taker_buy_volume"] = 4.
    hourly.loc[END - HOUR, ["volume", "taker_buy_volume"]] = [30., 24.]
    hourly.loc[END] = [100., 101., 99., 10000., 0.]
    assert market_snapshot({"btc_1h": hourly}, END)["buyer_share_4h"] == .6
    for damaged in (hourly.drop(END - 3 * HOUR), hourly.drop(columns="taker_buy_volume")):
        assert market_snapshot({"btc_1h": damaged}, END)["buyer_share_4h"] is None
    hourly.loc[END - HOUR, "taker_buy_volume"] = 31.
    assert market_snapshot({"btc_1h": hourly}, END)["buyer_share_4h"] is None
