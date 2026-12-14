"""Offline exchange contract and atomic snapshot tests for Tide."""

from __future__ import annotations

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd
import pytest

from candle.core import check_time_index
from candle.data import SourceError
from candle.data.http import Http
from candle.tide import feeds
from candle.tide.feeds import HOUR, START, SYMBOLS, load_market, update_market

from .helpers_data import Router, make_http, ms, ts

SPOT = "data-api.binance.vision"
MIRROR = "api.binance.com"


def _row(at, *, scale=1, close=100):
    stamp = ms(at) * scale
    return [stamp, "100", "102", "98", str(close), "20", stamp + 3_600_000 * scale - 1,
            "2000", 42, "12", "1200", "0"]


def _handler(*, revision=100, broken_symbol=None):
    def serve(request):
        params = request.url.params
        assert params["interval"] == "1h" and params["limit"] == "1000"
        assert params["symbol"].removesuffix("USDT") in SYMBOLS
        if params["symbol"] == broken_symbol:
            return httpx.Response(503)
        start = pd.Timestamp(int(params["startTime"]), unit="ms", tz="UTC")
        last = pd.Timestamp(int(params["endTime"]), unit="ms", tz="UTC")
        times = pd.date_range(start, last, freq="h")[:1000]
        return httpx.Response(200, json=[_row(t, close=revision) for t in times if t != START + HOUR])
    return serve


def test_cold_cache_hours_and_round_trip(tmp_path):
    router = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    with make_http(router, min_interval=0) as http:
        data = update_market(tmp_path, "2020-10-01T12:59:59+01:00", http=http)
    assert list(data) == list(SYMBOLS)
    assert {p["symbol"] for p in router.params(SPOT, feeds.KLINES_PATH)} == {s + "USDT" for s in SYMBOLS}
    assert all(int(p["endTime"]) == ms(START + 11 * HOUR) - 1 for p in router.params(SPOT, feeds.KLINES_PATH))
    cached = load_market(tmp_path)
    for symbol, frame in data.items():
        check_time_index(frame.index)
        assert frame.index.name == "time"
        assert list(frame.columns) == list(feeds.BTC_1H_COLUMNS)
        assert frame.iloc[0].tolist() == [100, 102, 98, 100, 20, 2000, 42, 12, 1200]
        assert list(frame.index) == [START + i * HOUR for i in range(11) if i != 1]
        pd.testing.assert_frame_equal(frame, cached[symbol])


def test_incremental_refresh_revisions_and_historical_cutoff(tmp_path):
    router = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    with make_http(router, min_interval=0) as http:
        update_market(tmp_path, START + 8 * HOUR, http=http)
        router.requests.clear()
        router.add(SPOT, feeds.KLINES_PATH, _handler(revision=101))
        current = update_market(tmp_path, START + 10 * HOUR, http=http)
        assert len(router.requests) == len(SYMBOLS)
        assert all(int(p["startTime"]) == ms(START + 4 * HOUR) for p in router.params(SPOT, feeds.KLINES_PATH))
        assert current["ETH"].close.tolist() == [100] * 3 + [101] * 6
        router.requests.clear()
        past = update_market(tmp_path, START + 5 * HOUR, http=http)
        assert not router.requests
        assert past["ETH"].index[-1] == START + 4 * HOUR
        assert load_market(tmp_path)["ETH"].index[-1] == START + 9 * HOUR


@pytest.mark.parametrize("extra_hours", [0, 2])
def test_full_refresh_replaces_old_history_but_never_rewinds(tmp_path, extra_hours):
    end = START + 10 * HOUR
    router = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    with make_http(router, min_interval=0) as http:
        update_market(tmp_path, end, http=http)
        router.requests.clear()
        before = (tmp_path / feeds._FILE).read_bytes()
        past = update_market(tmp_path, end - HOUR, full=True, http=http)
        update_market(tmp_path, end, http=http)
        assert not router.requests and past["ETH"].index[-1] == end - 2 * HOUR
        assert (tmp_path / feeds._FILE).read_bytes() == before

        def revised(request):
            rows = _handler(revision=101)(request).json()
            return httpx.Response(200, json=[row for row in rows if row[0] != ms(START + 2 * HOUR)])

        router.add(SPOT, feeds.KLINES_PATH, revised)
        new_end = end + extra_hours * HOUR
        fresh = update_market(tmp_path, new_end, full=True, http=http)
        assert len(router.requests) == len(SYMBOLS)
        assert all(int(p["startTime"]) == ms(START) for p in router.params(SPOT, feeds.KLINES_PATH))
        for symbol, saved in load_market(tmp_path).items():
            assert saved.close.eq(101).all() and saved.index[-1] == new_end - HOUR
            assert START + 2 * HOUR not in saved.index
            pd.testing.assert_frame_equal(fresh[symbol], saved)


@pytest.mark.parametrize("full", [False, True])
def test_failed_update_preserves_previous_snapshot_for_all_symbols(tmp_path, full):
    good = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    with make_http(good, min_interval=0) as http:
        update_market(tmp_path, START + 5 * HOUR, http=http)
    before = (tmp_path / feeds._FILE).read_bytes()
    broken = _handler(revision=101, broken_symbol="XRPUSDT")
    router = Router().add(SPOT, feeds.KLINES_PATH, broken).add(MIRROR, feeds.KLINES_PATH, broken)
    with make_http(router, min_interval=0, max_attempts=1) as http:
        with pytest.raises(SourceError, match="503"):
            update_market(tmp_path, START + 6 * HOUR, full=full, http=http)
    assert (tmp_path / feeds._FILE).read_bytes() == before
    assert router.count(MIRROR) == 1


def test_failed_full_snapshot_write_preserves_the_old_file(tmp_path, monkeypatch):
    def interrupted(frame, path, **kwargs):
        path.write_bytes(b"unfinished parquet")
        raise OSError("disk full")

    router = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    path = tmp_path / feeds._FILE
    with make_http(router, min_interval=0) as http:
        update_market(tmp_path, START + 5 * HOUR, http=http)
        before = path.read_bytes()
        monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
        with pytest.raises(SourceError, match="disk full"):
            update_market(tmp_path, START + 5 * HOUR, full=True, http=http)
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))


def test_cache_corruption_detected_and_rebuilt(tmp_path):
    router = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    with make_http(router, min_interval=0) as http:
        with pytest.raises(SourceError, match="missing or invalid"):
            load_market(tmp_path)
        update_market(tmp_path, START + 5 * HOUR, http=http)
        path = tmp_path / feeds._FILE
        frame = pd.read_parquet(path)
        frame.loc[("ETH", START), "close"] = 99
        frame.to_parquet(path)
        with pytest.raises(SourceError, match="checksum"):
            load_market(tmp_path)
        update_market(tmp_path, START + 5 * HOUR, http=http)
        assert load_market(tmp_path)["ETH"].iloc[0].close == 100


@pytest.mark.parametrize("full", [False, True])
def test_concurrent_writers_keep_newest_snapshot(tmp_path, full):
    router = Router().add(SPOT, feeds.KLINES_PATH, _handler())
    with make_http(router, min_interval=0) as http, ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(update_market, tmp_path, START + n * HOUR, full=full, http=http) for n in (9, 6)]
        assert [job.result()["ETH"].index[-1] for job in jobs] == [START + n * HOUR for n in (8, 5)]
    assert load_market(tmp_path)["ETH"].index[-1] == START + 8 * HOUR


def test_rest_pagination_preserves_gaps_and_uses_mirror():
    router = Router().add(SPOT, feeds.KLINES_PATH, lambda _: httpx.Response(500))
    router.add(MIRROR, feeds.KLINES_PATH, _handler())
    with make_http(router, min_interval=0, max_attempts=1) as http:
        frame = feeds._rest(http, "ETH", START, START + 1004 * HOUR)
    assert len(frame) == 1003
    assert START + HOUR not in frame.index
    assert router.count(SPOT) == 1
    assert [int(p["startTime"]) for p in router.params(MIRROR, feeds.KLINES_PATH)] == [
        ms(START), ms(START + 1000 * HOUR),
    ]


@pytest.mark.parametrize("status", [418, 429])
def test_rate_limited_archive_does_not_switch_to_rest(status):
    path = "/data/spot/monthly/klines/ETHUSDT/1h/ETHUSDT-1h-2020-10.zip"
    router = Router().add("data.binance.vision", path, lambda _: httpx.Response(status))
    with make_http(router, min_interval=0, max_attempts=1) as http:
        with pytest.raises(SourceError, match=str(status)):
            feeds._extend(http, "ETH", None, ts("2020-11-01"))
    assert len(router.requests) == 1


@pytest.mark.parametrize(("year", "scale"), [(2024, 1), (2025, 1000)])
def test_archive_units_checksum_and_partial_outage(year, scale):
    start = ts(f"{year}-01-01")
    name = f"ETHUSDT-1h-{year}-01"
    raw = io.BytesIO()
    rows = [_row(start + i * HOUR, scale=scale) for i in range(3)]
    rows[1][6] -= 1000 * scale
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr(name + ".csv", "\n".join(",".join(map(str, r)) for r in rows))
    digest = hashlib.sha256(raw.getvalue()).hexdigest()
    path = f"/data/spot/monthly/klines/ETHUSDT/1h/{name}.zip"
    host = "data.binance.vision"
    router = Router().add(host, path, lambda _: httpx.Response(200, content=raw.getvalue()))
    router.add(host, path + ".CHECKSUM", lambda _: httpx.Response(200, text=f"{digest}  {name}.zip"))
    with make_http(router, min_interval=0) as http:
        data = feeds._month(http, "ETH", start)
        assert list(data.index) == [start, start + 2 * HOUR]
        router.add(host, path + ".CHECKSUM", lambda _: httpx.Response(200, text="wrong"))
        with pytest.raises(SourceError, match="SHA-256"):
            feeds._month(http, "ETH", start)


@pytest.mark.parametrize(("field", "bad"), [(1, "nan"), (2, "97"), (3, "101"), (4, 0), (5, -2), (6, ms(START + 2 * HOUR)),
                                          (7, "inf"), (8, 0.5), (9, 21), (10, 2001)])
def test_rejects_bad_bars(field, bad):
    row = _row(START)
    row[field] = bad
    with pytest.raises(SourceError, match="malformed"):
        feeds._parse([row], "ETH", unit="ms")


@pytest.mark.parametrize("rows", [[], {}, [_row(START)] * 2, [_row(START + pd.Timedelta(minutes=1))]])
def test_rejects_bad_timestamps_and_payloads(rows):
    with pytest.raises(SourceError, match="malformed"):
        feeds._parse(rows, "ETH", unit="ms")


@pytest.mark.network
def test_public_archive_and_rest_match():
    start, end = ts("2025-02-01"), ts("2025-03-01")
    with Http() as http:
        archive = feeds._month(http, "ETH", start)
        rest = feeds._rest(http, "ETH", start, end)
    pd.testing.assert_frame_equal(archive, rest, check_exact=True)
