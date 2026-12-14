"""Synthetic minute bars and saved BTC alerts. No exchange access or model fits."""
import hashlib
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from scripts import tide_latency as audit


def test_first_touch_including_both_sides_ties_repeats_and_last_minute():
    high = np.full((5, 60), 100.)
    low = high.copy()
    high[0, [0, 6]] = 101
    low[0, 5] = 99
    high[1, 59] = 101
    low[2, 0] = 99
    high[3, 5], low[3, 5] = 101, 99
    high[4, 0], low[4, 0] = 100.999999, 99.000001
    first = audit._first_minutes(high, low, np.full(5, 100.), .01)
    assert first["pump"].tolist() == [0, 59, -1, 5, -1]
    assert first["dump"].tolist() == [5, -1, 0, 5, -1]
    assert first["either"].tolist() == [0, 59, 0, 5, -1]


def test_latency_buckets_are_half_open_and_keep_all_alerts_in_denominator():
    first = np.array([0, 1, 4, 5, 14, 15, 59, -1, 0, 5])
    result = audit._summary(first, np.arange(10) < 8)
    assert result == {
        "alerts": 8, "hits": 7, "precision": 7 / 8,
        "hits_in_first_minutes": {"1": 1, "5": 3, "15": 5},
        "median_first_minute": 5, "hits_with_5m_lead": 4, "precision_with_5m_lead": .5,
    }
    assert audit._summary(first, first == -1)["median_first_minute"] is None
    assert audit._summary(first, first == -1)["precision_with_5m_lead"] == 0
    assert audit._summary(first, first < -1)["precision_with_5m_lead"] is None


def _klines(n, scale=1):
    start = audit.START.value // 1_000_000
    return [[t * scale, "100", "100", "100", "100", "1", (t + 60_000) * scale - 1,
             "100", 3, "0.5", "50", "0"] for t in range(start, start + n * 60_000, 60_000)]


@pytest.mark.parametrize(("field", "bad"), [(0, 0), (6, 0), (2, 99), (3, 101), (4, np.nan),
                                            (5, -1), (8, .5), (9, 2), (10, 101)])
def test_rejects_malformed_minutes(field, bad):
    data = _klines(2, 1000)
    data[1][field] = bad
    with pytest.raises(ValueError, match="minute"):
        audit._parse(pd.DataFrame(data), audit.START, audit.START + 2 * audit.MINUTE, "us")


def test_corrupt_archive_or_missing_cache_never_silently_becomes_rest(tmp_path):
    path = tmp_path / "BTCUSDT-1m-2026-01.zip"
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="download"):
        audit._month(tmp_path, None, audit.START)
    path.with_suffix(".zip.CHECKSUM").write_text("0" * 64 + "  " + path.name)
    with pytest.raises(ValueError, match="SHA-256"):
        audit._month(tmp_path, None, audit.START)


def test_refuses_damaged_or_different_replay_before_downloading(tmp_path):
    report = b'{"predictions_sha256":"other"}'
    (tmp_path / "evaluation.json").write_bytes(report)
    path = tmp_path / "predictions.parquet"
    pd.DataFrame({"price": [100]}).to_parquet(path)
    checks = {"evaluation": hashlib.sha256(report).hexdigest(),
              "predictions": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "checksums.json").write_text(json.dumps(checks))
    with pytest.raises(ValueError, match="locked predictions"):
        audit.latency(tmp_path, tmp_path)
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="release checksums"):
        audit.latency(tmp_path, tmp_path)


def test_rest_strict_pagination_utc_units_and_offline_reuse(tmp_path):
    data = _klines(1001)
    start, end = audit.START, audit.START + 1001 * audit.MINUTE
    seen = []

    def handler(request):
        params = request.url.params
        first, last = int(params["startTime"]), int(params["endTime"])
        assert params["interval"] == "1m" and params["symbol"] == "BTCUSDT"
        seen.append((first, last))
        return httpx.Response(200, json=[r for r in data if first <= r[0] <= last])

    with audit.Http(transport=httpx.MockTransport(handler), min_interval=0) as http:
        fresh = pd.concat(audit._rest(tmp_path, http, start, end))
    assert seen == [(data[0][0], data[999][6]), (data[1000][0], data[1000][6])]
    offline = pd.concat(audit._rest(tmp_path, None, start, end))
    archive = audit._parse(pd.DataFrame(_klines(1001, 1000)), start, end, "us")
    pd.testing.assert_frame_equal(offline, fresh)
    pd.testing.assert_frame_equal(fresh, archive)
    path = sorted(tmp_path.glob("*.json"))[-1]
    path.write_text(json.dumps(data[-2:]))
    with pytest.raises(ValueError, match="count"):
        list(audit._rest(tmp_path, None, start, end))


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setattr(audit, "END", audit.START + 8 * audit.HOUR)
    m = audit._parse(pd.DataFrame(_klines(480)), audit.START, audit.END, "ms")
    m.iloc[[60, 239], m.columns.get_loc("high")] = 102.
    m.iloc[240, m.columns.get_loc("low")] = 98.
    idx = pd.date_range(audit.START - audit.HOUR, periods=9, freq="h")
    hourly = pd.DataFrame([[100, 100, 100, 100, 60, 6000, 180, 30, 3000]] * 9, index=idx, columns=audit.FIELDS)
    hourly.loc[idx[[2, 4]], "high"] = 102
    hourly.loc[idx[5], "low"] = 98
    origins = idx[[1, 5]]
    f = pd.DataFrame({"price": 100, "actual": 100, "threshold": .02, "deadline": origins + 4 * audit.HOUR},
                     index=origins)
    scores = {"n": 2}
    for side, labels in zip(audit.SIDES, ([True, False], [False, True], [True, True])):
        f[side] = f[side + "_by_2h"] = labels
        f[side + "_by_1h"] = [False, labels[1]]
        f["prob_" + side] = {"pump": .2, "dump": .3, "either": .5}[side]
        f["warn_" + side] = True
        scores[side] = {"hits": sum(labels), "alerts": 2}
    return f, m, hourly, scores


def test_utc_windows_deadlines_and_checkpoints_do_not_leak(replay):
    f, minutes, hourly, scores = replay
    audit._check_hourly(minutes, hourly)
    s = audit._series(f, 4, minutes, hourly, scores)
    assert s["pump"]["median_first_minute"] == 60
    assert s["dump"]["median_first_minute"] == 0
    assert s["either"]["median_first_minute"] == 30
    assert s["either"]["precision_with_5m_lead"] == .5
    with pytest.raises(ValueError, match="UTC grid"):
        audit._check_hourly(minutes.iloc[1:], hourly)
    for field in audit.FIELDS:
        bad = hourly.copy()
        bad.loc[hourly.index[-1], field] += 1
        with pytest.raises(ValueError, match=f"hourly {field}"):
            audit._check_hourly(minutes, bad)


@pytest.mark.parametrize(("field", "value"), [("deadline", audit.END), ("actual", 101), ("price", 99),
                                              ("threshold", .01), ("dump", False), ("warn_either", False),
                                              ("pump_by_1h", True), ("either_by_2h", False)])
def test_rejects_modified_replay(replay, field, value):
    f, minutes, hourly, scores = replay
    with pytest.raises(ValueError, match="mismatch"):
        audit._series(f.assign(**{field: value}), 4, minutes, hourly, scores)
