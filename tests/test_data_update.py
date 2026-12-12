"""update(), load(), load_all() and status() end to end against a fake world of APIs."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pandas as pd
import pytest

from candle import data
from candle.core import check_time_index
from candle.data import api
from candle.data.api import run_update
from candle.data.errors import DataMissing
from candle.data.store import TableStore

from .helpers_data import make_settings, ms, ts
from .helpers_data_world import BITSTAMP, COINMETRICS, FNG, KLINES, SPOT, SPOT_MIRROR, World

ALL = list(data.SOURCES)


@pytest.fixture
def world():
    return World()


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


def run(world, settings, names=None, full=False, **kwargs):
    with world.http(**kwargs) as http:
        return run_update(names, full=full, settings=settings, http=http, now=world.now)


def meta_of(settings, name):
    return json.loads((settings.raw_dir / f"{name}.meta.json").read_text())


# ---- full update --------------------------------------------------------------------------------


def test_full_update_populates_every_table(world, settings):
    results = run(world, settings, full=True)
    assert list(results) == ALL
    failed = {k: r.error for k, r in results.items() if not r.ok}
    assert failed == {}
    tables = data.load_all(settings)
    assert set(tables) == set(ALL)
    for name, frame in tables.items():
        spec = data.SOURCES[name]
        check_time_index(frame.index, what=name)
        assert list(frame.columns) == list(spec.columns)
        assert all(dt == np.float64 for dt in frame.dtypes), name
        assert (frame.index + spec.record_span <= world.now).all(), f"{name} holds an in-progress record"
        assert results[name].rows_total == len(frame) == results[name].rows_added
        assert results[name].first == frame.index[0] and results[name].last == frame.index[-1]

    btc = tables["btc_1h"]
    assert btc.index[0] == ts("2026-12-01 00:00") and btc.index[-1] == ts("2026-12-11 00:00")
    meta = meta_of(settings, "btc_1h")
    assert meta["source"] == "binance" and meta["schema_version"] == api.SCHEMA_VERSION
    assert meta["rows"] == len(btc) and meta["first"] == "2026-12-01T00:00:00Z" and meta["last"] == "2026-12-11T00:00:00Z"
    assert meta["fetched_at"] == "2026-12-11T01:30:00Z" and meta["mode"] == "full"
    assert meta["dropped_rows"] == {"in_progress": 1} and meta["last_error"] is None
    assert meta["gaps"]["count"] == 0
    assert meta_of(settings, "dvol")["resolution"] == "1h"
    assert meta_of(settings, "onchain")["source"] == "coinmetrics"
    # macro: Dec 10 session closed at 21:00 UTC, so it is in
    assert tables["macro"].index[-1] == ts("2026-12-10")


def test_first_update_without_cache_is_a_full_fetch(world, settings):
    results = run(world, settings, names=["fng"])
    assert results["fng"].ok and meta_of(settings, "fng")["mode"] == "full"
    assert world.router.params(*FNG)[0]["limit"] == "0"


# ---- incremental update ------------------------------------------------------------------------


def test_incremental_update_fetches_recent_rows_and_picks_up_revisions(world, settings):
    run(world, settings, full=True)
    before = data.load("btc_1h", settings)
    onchain_before = data.load("onchain", settings)
    assert np.isnan(onchain_before.loc[ts("2026-12-10"), "AdrActCnt"])

    world.advance(hours=24)
    world.onchain["2026-12-10"]["AdrActCnt"] = "644551"  # published late
    world.onchain["2026-12-03"]["TxCnt"] = "999"  # revised within the 10-day window
    world.onchain["2026-11-05"]["TxCnt"] = "111"  # revised outside it: not picked up
    world.onchain["2026-12-11"] = {"PriceUSD": "48000"}
    world.router.requests.clear()

    results = run(world, settings)
    assert all(r.ok for r in results.values()), {k: r.error for k, r in results.items()}

    spot = world.router.params(SPOT, KLINES)
    assert int(spot[0]["startTime"]) == ms("2026-12-10 21:00")  # last stamp minus 3 hours
    assert world.router.params(*COINMETRICS)[0]["start_time"] == "2026-11-30"

    btc = data.load("btc_1h", settings)
    assert results["btc_1h"].rows_added == 24 and len(btc) == len(before) + 24
    pd.testing.assert_frame_equal(btc.loc[: before.index[-1]], before)

    onchain = data.load("onchain", settings)
    assert onchain.loc[ts("2026-12-10"), "AdrActCnt"] == 644551.0
    assert onchain.loc[ts("2026-12-03"), "TxCnt"] == 999.0
    assert onchain.loc[ts("2026-11-05"), "TxCnt"] == onchain_before.loc[ts("2026-11-05"), "TxCnt"]
    assert results["onchain"].rows_added == 1
    meta = meta_of(settings, "onchain")
    assert meta["mode"] == "incremental" and meta["fetched_from"] == "2026-11-30T00:00:00Z"
    assert meta["fetched_at"] == "2026-12-12T01:30:00Z" and meta["last_full_at"] == "2026-12-11T01:30:00Z"


def test_incremental_update_right_after_full_adds_nothing(world, settings):
    run(world, settings, full=True)
    results = run(world, settings)
    assert all(r.ok and r.rows_added == 0 for r in results.values()), {k: (r.ok, r.rows_added, r.error) for k, r in results.items()}


def test_full_refetch_replaces_the_table(world, settings):
    run(world, settings, names=["btc_1h"], full=True)
    world.klines = [t for t in world.klines if t >= ms("2026-12-05 00:00")]  # history shrank upstream
    run(world, settings, names=["btc_1h"], full=True)
    assert data.load("btc_1h", settings).index[0] == ts("2026-12-05 00:00")


# ---- isolation ------------------------------------------------------------------------------------


def test_one_failing_source_does_not_stop_the_others(world, settings):
    run(world, settings, full=True)
    onchain_before = data.load("onchain", settings)
    world.advance(hours=24)
    world.break_source(*COINMETRICS, status=500)
    world.break_source("wikimedia.org", status=503)

    results = run(world, settings)
    assert not results["onchain"].ok and not results["wiki"].ok
    assert "coinmetrics" in results["onchain"].error and "HTTP 500" in results["onchain"].error
    assert "bad day" in results["onchain"].error
    assert results["onchain"].rows_total == len(onchain_before)
    assert results["onchain"].last == onchain_before.index[-1]
    assert all(results[n].ok for n in ALL if n not in {"onchain", "wiki"})
    pd.testing.assert_frame_equal(data.load("onchain", settings), onchain_before)

    meta = meta_of(settings, "onchain")
    assert meta["last_attempt_at"] == "2026-12-12T01:30:00Z" and meta["fetched_at"] == "2026-12-11T01:30:00Z"
    assert "HTTP 500" in meta["last_error"]
    status = data.status(settings, now=world.now)
    assert "HTTP 500" in status.loc["onchain", "last_error"]

    world.repair()
    results = run(world, settings, names=["onchain"])
    assert results["onchain"].ok and meta_of(settings, "onchain")["last_error"] is None


def test_unexpected_parser_error_is_isolated_too(world, settings):
    world.broken[FNG] = lambda r: httpx.Response(200, json={"data": [{"value": "5"}], "metadata": {"error": None}})
    results = run(world, settings, names=["fng", "wiki"])
    assert not results["fng"].ok and results["fng"].error.startswith("KeyError")
    assert results["wiki"].ok


def test_error_while_reading_one_cache_is_isolated(world, settings, monkeypatch):
    original = TableStore.read_meta

    def flaky(self):
        if self.name == "fng":
            raise RuntimeError("cosmic ray")
        return original(self)

    monkeypatch.setattr(TableStore, "read_meta", flaky)
    results = run(world, settings, names=["fng", "wiki", "funding"])
    assert not results["fng"].ok and "cosmic ray" in results["fng"].error
    assert results["wiki"].ok and results["funding"].ok


def test_failure_on_first_fetch_leaves_no_table_but_records_error(world, settings):
    world.break_source(*FNG, status=503)
    results = run(world, settings, names=["fng"])
    assert not results["fng"].ok and results["fng"].rows_total == 0 and results["fng"].first is None
    assert not (settings.raw_dir / "fng.parquet").exists()
    status = data.status(settings, now=world.now)
    assert status.loc["fng", "state"] == "missing" and "HTTP 503" in status.loc["fng", "last_error"]


def test_failed_write_keeps_the_previous_table(world, settings, monkeypatch):
    run(world, settings, names=["fng"], full=True)
    before = data.load("fng", settings)
    world.advance(hours=48)

    def refuse(self, frame, meta):
        raise OSError("disk full")

    monkeypatch.setattr(TableStore, "write", refuse)
    results = run(world, settings, names=["fng"])
    monkeypatch.undo()
    assert not results["fng"].ok and "disk full" in results["fng"].error
    pd.testing.assert_frame_equal(data.load("fng", settings), before)


# ---- btc_1h fallback ------------------------------------------------------------------------------------


def test_full_fetch_falls_back_to_bitstamp_when_binance_is_unreachable(world, settings):
    world.break_source(SPOT, KLINES, status=451)
    world.break_source(SPOT_MIRROR, KLINES, status=451)
    results = run(world, settings, names=["btc_1h"], full=True)
    assert results["btc_1h"].ok and "Bitstamp" in results["btc_1h"].error
    btc = data.load("btc_1h", settings)
    assert meta_of(settings, "btc_1h")["source"] == "bitstamp"
    assert btc[["quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"]].isna().all().all()
    assert btc["close"].notna().all() and btc.index[-1] == ts("2026-12-11 00:00")
    assert {p["step"] for p in world.router.params(*BITSTAMP)} == {"3600"}

    # incremental updates stay on Bitstamp even once Binance is back
    world.repair()
    world.advance(hours=5)
    world.router.requests.clear()
    results = run(world, settings, names=["btc_1h"])
    assert results["btc_1h"].ok and results["btc_1h"].rows_added == 5
    assert world.router.count(SPOT) == 0 and world.router.count(SPOT_MIRROR) == 0


def test_incremental_update_never_splices_exchanges(world, settings):
    run(world, settings, names=["btc_1h"], full=True)
    before = data.load("btc_1h", settings)
    world.advance(hours=5)
    world.break_source(SPOT, KLINES, status=451)
    world.break_source(SPOT_MIRROR, KLINES, status=451)
    world.router.requests.clear()
    results = run(world, settings, names=["btc_1h"])
    assert not results["btc_1h"].ok and "every spot host failed" in results["btc_1h"].error
    assert world.router.count(*BITSTAMP) == 0
    pd.testing.assert_frame_equal(data.load("btc_1h", settings), before)
    assert meta_of(settings, "btc_1h")["source"] == "binance"


def test_incremental_with_unknown_recorded_source_refuses(world, settings):
    run(world, settings, names=["btc_1h"], full=True)
    meta = meta_of(settings, "btc_1h")
    del meta["source"]
    (settings.raw_dir / "btc_1h.meta.json").write_text(json.dumps(meta))
    results = run(world, settings, names=["btc_1h"])
    assert not results["btc_1h"].ok and "full=True" in results["btc_1h"].error


# ---- validation, gaps, partial macro ------------------------------------------------------------------


def test_broken_rows_are_dropped_and_counted_and_gaps_recorded(world, settings):
    bad = ms("2026-12-05 10:00")
    world.kline_prices[bad] = -1.0
    world.klines = [t for t in world.klines if not ms("2026-12-07 00:00") <= t < ms("2026-12-07 03:00")]
    results = run(world, settings, names=["btc_1h"], full=True)
    assert results["btc_1h"].ok
    btc = data.load("btc_1h", settings)
    assert ts("2026-12-05 10:00") not in btc.index
    meta = meta_of(settings, "btc_1h")
    assert meta["dropped_rows"] == {"nonpositive_value": 1, "in_progress": 1}
    assert meta["gaps"]["count"] == 2 and meta["gaps"]["missing"] == 4
    # the dropped row leaves a one-hour hole; it is reported, never filled
    assert meta["gaps"]["largest"][0] == {"after": "2026-12-05T09:00:00Z", "before": "2026-12-05T11:00:00Z", "missing": 1}
    assert meta["gaps"]["largest"][1] == {"after": "2026-12-06T23:00:00Z", "before": "2026-12-07T03:00:00Z", "missing": 3}


def test_macro_partial_failure_keeps_cached_column_and_backfills_later(world, settings):
    run(world, settings, names=["macro"], full=True)
    before = data.load("macro", settings)
    world.yahoo_elements.append((ts("2026-12-11 14:30"), 7100.0))
    world.yahoo_regular = (ts("2026-12-11 14:30"), ts("2026-12-11 21:00"))
    world.advance(hours=24)
    world.break_source("query1.finance.yahoo.com", "/v8/finance/chart/DX-Y.NYB", status=404)

    results = run(world, settings, names=["macro"])
    assert results["macro"].ok and "dxy" in results["macro"].error
    macro = data.load("macro", settings)
    pd.testing.assert_series_equal(macro["dxy"].loc[before.index], before["dxy"])
    assert macro.loc[ts("2026-12-11"), "spx"] == 7100.0 and np.isnan(macro.loc[ts("2026-12-11"), "dxy"])

    world.repair()
    world.router.requests.clear()
    results = run(world, settings, names=["macro"])
    assert results["macro"].ok and results["macro"].error is None
    # resumed from dxy's last value (Dec 10) minus the 10-day overlap
    dxy_requests = [r for r in world.router.requests if r.url.path.endswith("DX-Y.NYB")]
    assert int(dxy_requests[0].url.params["period1"]) == int(ts("2026-11-30").value // 10**9)
    assert data.load("macro", settings).loc[ts("2026-12-11"), "dxy"] == 7100.0


# ---- status, load, load_all ---------------------------------------------------------------------------------


def test_status_reports_missing_ok_and_stale(world, settings):
    empty = data.status(settings, now=world.now)
    assert list(empty.columns) == ["required", "rows", "first", "last", "updated_at", "age_hours", "state", "last_error"]
    assert list(empty.index) == ALL and (empty["state"] == "missing").all()
    assert bool(empty.loc["btc_1h", "required"]) and not bool(empty.loc["wiki", "required"])

    run(world, settings, full=True)
    fresh = data.status(settings, now=world.now)
    assert (fresh["state"] == "ok").all(), fresh[["age_hours", "state"]]
    assert fresh.loc["btc_1h", "age_hours"] == 1.5 and fresh.loc["btc_1h", "rows"] == 241
    assert fresh.loc["btc_1h", "updated_at"] == ts("2026-12-11 01:30")
    assert fresh.loc["btc_1h", "last"] == ts("2026-12-11 00:00")

    later = data.status(settings, now=world.now + pd.Timedelta(hours=6))
    assert later.loc["btc_1h", "state"] == "stale" and later.loc["dvol", "state"] == "stale"
    assert later.loc["fng", "state"] == "ok" and later.loc["macro", "state"] == "ok"
    much_later = data.status(settings, now=world.now + pd.Timedelta(days=6))
    assert (much_later["state"] == "stale").all()


def test_status_flags_an_unreadable_table(world, settings):
    run(world, settings, names=["fng"], full=True)
    (settings.raw_dir / "fng.parquet").write_bytes(b"garbage")
    status = data.status(settings, now=world.now)
    assert status.loc["fng", "state"] == "missing" and "unreadable" in status.loc["fng", "last_error"]


def test_load_and_load_all(world, settings):
    with pytest.raises(DataMissing, match="btc_1h"):
        data.load("btc_1h", settings)
    with pytest.raises(DataMissing):
        data.load_all(settings)
    run(world, settings, names=["fng"])
    with pytest.raises(DataMissing, match="btc_1h"):
        data.load_all(settings)  # fng alone is not enough: btc_1h is required
    run(world, settings, names=["btc_1h"])
    tables = data.load_all(settings)
    assert set(tables) == {"btc_1h", "fng"}
    assert data.load_meta("fng", settings)["source"] == "alternative.me"
    with pytest.raises(KeyError, match="unknown data source 'nope'"):
        data.load("nope", settings)


def test_unknown_names_are_rejected_before_any_request(world, settings):
    with pytest.raises(KeyError, match="known sources"):
        run(world, settings, names=["btc_1h", "bogus"])
    assert world.router.requests == []


def test_public_update_and_names_as_string(world, settings, monkeypatch):
    monkeypatch.setattr(api, "Http", lambda: world.http())
    results = data.update("fng", settings=settings)
    assert list(results) == ["fng"] and results["fng"].ok
    assert isinstance(results["fng"], data.UpdateResult)
    assert data.SOURCES["fng"].required is False and data.SOURCES["fng"].description
