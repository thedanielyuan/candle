"""Each fetcher against a fake of its API: parsing, pagination and the documented quirks."""

from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
import pytest

from candle.core import check_time_index
from candle.data.catalog import SOURCES
from candle.data.errors import SourceError
from candle.data.sources import alternative, binance, bitstamp, coinmetrics, defillama, deribit, wikimedia, yahoo
from candle.data.spec import FetchRequest
from candle.data.validate import validate

from .helpers_data import Router, make_http, ms, secs, ts
from .helpers_data_apis import (
    WIKI_PREFIX,
    binance_klines_handler,
    bitstamp_ohlc_handler,
    coinmetrics_handler,
    daily_stamps_s,
    deribit_handler,
    fng_handler,
    funding_handler,
    hourly_opens,
    stablecoins_payload,
    wiki_handler,
    yahoo_payload,
    yahoo_router,
)

SPOT = "data-api.binance.vision"
SPOT_MIRROR = "api.binance.com"
KLINES = "/api/v3/klines"


def request(router: Router, now, start=None, source=None) -> FetchRequest:
    return FetchRequest(http=make_http(router, min_interval=0.0), now=ts(now), start=None if start is None else ts(start), source=source)


def clean(name: str, fetched, now):
    frame, dropped = validate(fetched.frame, SOURCES[name], ts(now))
    return frame, dropped


# ---- Binance spot klines -----------------------------------------------------------------------


def test_klines_full_fetch_paginates_from_history_start():
    start = binance.SPOT_START
    end = start + pd.Timedelta(hours=2499)  # 2500 bars
    router = Router().add(SPOT, KLINES, binance_klines_handler(hourly_opens(start, end)))
    now = end + pd.Timedelta(minutes=30)  # the last bar (open = end) is still in progress
    frame = binance.fetch_spot_klines(make_http(router, min_interval=0.0), start, now)
    params = router.params(SPOT, KLINES)
    assert [int(p["startTime"]) for p in params] == [ms(start), ms(start + pd.Timedelta(hours=1000)), ms(start + pd.Timedelta(hours=2000))]
    assert all(p["symbol"] == "BTCUSDT" and p["interval"] == "1h" and p["limit"] == "1000" for p in params)
    assert len(frame) == 2500  # includes the in-progress bar; validation removes it
    out, dropped = validate(frame, SOURCES["btc_1h"], now)
    assert len(out) == 2499 and dropped == {"in_progress": 1}
    assert out.index[0] == ts("2017-08-17 04:00")


def test_klines_parse_every_field():
    t = ms("2026-12-10 05:00")
    router = Router().add(SPOT, KLINES, binance_klines_handler([t], prices={t: 200.0}))
    frame = binance.fetch_spot_klines(make_http(router, min_interval=0.0), ts("2026-12-10 05:00"), ts("2026-12-10 06:00"))
    row = frame.iloc[0]
    assert frame.index[0] == ts("2026-12-10 05:00")
    assert row["open"] == 200.0 and row["high"] == 202.0 and row["low"] == 198.0 and row["close"] == 200.5
    assert row["volume"] == 10.5 and row["quote_volume"] == 2100.0 and row["trades"] == 42.0
    assert row["taker_buy_volume"] == 6.25 and row["taker_buy_quote_volume"] == 1250.0
    assert list(frame.columns) == list(binance.BTC_1H_COLUMNS)


def test_klines_keep_exchange_outage_gaps():
    opens = hourly_opens("2026-12-10 00:00", "2026-12-10 09:00", skip=["2026-12-10 03:00", "2026-12-10 04:00"])
    router = Router().add(SPOT, KLINES, binance_klines_handler(opens))
    frame = binance.fetch_spot_klines(make_http(router, min_interval=0.0), ts("2026-12-10 00:00"), ts("2026-12-10 10:00"))
    assert len(frame) == 8
    assert ts("2026-12-10 03:00") not in frame.index


def test_klines_fall_back_to_mirror_host():
    t = ms("2026-12-10 05:00")
    router = (
        Router()
        .add(SPOT, KLINES, lambda r: httpx.Response(451, text="restricted location"))
        .add(SPOT_MIRROR, KLINES, binance_klines_handler([t]))
    )
    frame = binance.fetch_spot_klines(make_http(router, min_interval=0.0), ts("2026-12-10 05:00"), ts("2026-12-10 06:00"))
    assert len(frame) == 1 and router.count(SPOT_MIRROR) == 1


def test_klines_raise_when_every_host_fails():
    router = Router().add(SPOT, KLINES, lambda r: httpx.Response(451)).add(SPOT_MIRROR, KLINES, lambda r: httpx.Response(403))
    with pytest.raises(SourceError, match="every spot host failed"):
        binance.fetch_spot_klines(make_http(router, min_interval=0.0), ts("2026-12-10 05:00"), ts("2026-12-10 06:00"))


def test_klines_nothing_requested_when_no_bar_can_be_complete():
    router = Router()
    frame = binance.fetch_spot_klines(make_http(router), ts("2026-12-10 05:00"), ts("2026-12-10 05:30"))
    assert frame.empty and router.requests == []


# ---- Binance funding ---------------------------------------------------------------------------


def test_funding_full_fetch_never_sends_start_time_zero_and_paginates():
    first = ts("2019-09-10 08:00")
    times = [ms(first + pd.Timedelta(hours=8 * i)) for i in range(2100)]
    router = Router().add("fapi.binance.com", "/fapi/v1/fundingRate", funding_handler(times))
    fetched = binance.fetch_funding(request(router, now=first + pd.Timedelta(hours=8 * 2099, minutes=1)))
    starts = [int(p["startTime"]) for p in router.params("fapi.binance.com", "/fapi/v1/fundingRate")]
    assert starts[0] == 1567987200000
    assert all(s > 0 for s in starts) and len(starts) == 3
    assert len(fetched.frame) == 2100
    assert fetched.frame.index[0] == first


def test_funding_time_is_floored_to_the_minute():
    t_exact, t_late = ms("2026-12-10 00:00"), ms("2026-12-10 08:00") + 1
    router = Router().add(
        "fapi.binance.com", "/fapi/v1/fundingRate", funding_handler([t_exact, t_late], {t_late: "-0.00000101"})
    )
    fetched = binance.fetch_funding(request(router, now="2026-12-10 09:00", start="2026-12-09 20:00"))
    assert list(fetched.frame.index) == [ts("2026-12-10 00:00"), ts("2026-12-10 08:00")]
    assert fetched.frame["funding_rate"].iloc[1] == pytest.approx(-1.01e-6)
    assert int(router.params("fapi.binance.com", "/fapi/v1/fundingRate")[0]["startTime"]) == ms("2026-12-09 20:00")


# ---- Bitstamp ------------------------------------------------------------------------------------


def test_bitstamp_daily_full_fetch_paginates_and_drops_running_day():
    stamps = daily_stamps_s("2011-08-18", "2017-03-01")  # 2023 days: three pages of 1000
    router = Router().add("www.bitstamp.net", "/api/v2/ohlc/btcusd/", bitstamp_ohlc_handler(daily_s=stamps))
    now = "2017-03-01 12:00"
    fetched = bitstamp.fetch_daily(request(router, now=now))
    params = router.params("www.bitstamp.net", "/api/v2/ohlc/btcusd/")
    assert int(params[0]["start"]) == 1313625600 and params[0]["step"] == "86400"
    assert len(params) == 3
    out, dropped = clean("btc_1d_bitstamp", fetched, now)
    assert out.index[0] == ts("2011-08-18") and out.index[-1] == ts("2017-02-28")
    assert dropped == {"in_progress": 1}
    assert out["close"].iloc[0] == 205 + (1313625600 // 86400) % 7


def test_bitstamp_hourly_fills_btc_1h_schema_with_nan():
    stamps = [secs(s) for s in pd.date_range(ts("2026-12-10 00:00"), ts("2026-12-10 05:00"), freq="h")]
    router = Router().add("www.bitstamp.net", "/api/v2/ohlc/btcusd/", bitstamp_ohlc_handler(hourly_s=stamps))
    frame = bitstamp.fetch_hourly_as_btc_1h(make_http(router, min_interval=0.0), ts("2026-12-10 00:00"), ts("2026-12-10 06:10"))
    assert list(frame.columns) == list(binance.BTC_1H_COLUMNS)
    assert len(frame) == 6
    assert frame[["quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"]].isna().all().all()
    assert router.params("www.bitstamp.net", "/api/v2/ohlc/btcusd/")[0]["step"] == "3600"


# ---- Coin Metrics ----------------------------------------------------------------------------------


def _cm_days():
    days = {}
    for d in pd.date_range("2026-11-01", "2026-12-10", freq="D"):
        key = d.strftime("%Y-%m-%d")
        days[key] = {m: str(1.0 + i) for i, m in enumerate(coinmetrics.ONCHAIN_COLUMNS)}
    # the newest day: price published, on-chain fields still null; one metric absent entirely
    days["2026-12-10"] = {m: None for m in coinmetrics.ONCHAIN_COLUMNS}
    days["2026-12-10"]["PriceUSD"] = "47010.35"
    del days["2026-11-01"]["HashRate"]
    return days


def test_coinmetrics_parses_strings_nulls_and_follows_pages():
    router = Router().add(
        "community-api.coinmetrics.io",
        "/v4/timeseries/asset-metrics",
        coinmetrics_handler(_cm_days(), page_size_cap=15),
    )
    fetched = coinmetrics.fetch_onchain(request(router, now="2026-12-11 01:30"))
    params = router.params("community-api.coinmetrics.io", "/v4/timeseries/asset-metrics")
    assert len(params) == 3  # 40 days in pages of 15
    assert params[0]["start_time"] == "2009-01-03" and params[0]["paging_from"] == "start"
    assert params[0]["metrics"].split(",") == list(coinmetrics.ONCHAIN_COLUMNS)
    frame, _ = clean("onchain", fetched, "2026-12-11 01:30")
    assert len(frame) == 40 and list(frame.columns) == list(coinmetrics.ONCHAIN_COLUMNS)
    last = frame.loc[ts("2026-12-10")]
    assert last["PriceUSD"] == pytest.approx(47010.35) and np.isnan(last["AdrActCnt"])
    assert np.isnan(frame.loc[ts("2026-11-01"), "HashRate"])
    assert frame.loc[ts("2026-11-02"), "AdrActCnt"] == 1.0


def test_coinmetrics_incremental_start_time():
    router = Router().add("community-api.coinmetrics.io", "/v4/timeseries/asset-metrics", coinmetrics_handler(_cm_days()))
    coinmetrics.fetch_onchain(request(router, now="2026-12-11 01:30", start="2026-11-30"))
    assert router.params("community-api.coinmetrics.io", "/v4/timeseries/asset-metrics")[0]["start_time"] == "2026-11-30"


def test_coinmetrics_drops_running_day():
    days = _cm_days()
    days["2026-12-11"] = {"PriceUSD": "47000"}
    router = Router().add("community-api.coinmetrics.io", "/v4/timeseries/asset-metrics", coinmetrics_handler(days))
    frame, dropped = clean("onchain", coinmetrics.fetch_onchain(request(router, now="2026-12-11 01:30")), "2026-12-11 01:30")
    assert frame.index[-1] == ts("2026-12-10") and dropped["in_progress"] == 1


# ---- Deribit DVOL ------------------------------------------------------------------------------------


def test_dvol_walks_forward_in_windows_of_1000_and_drops_running_candle():
    opens = hourly_opens("2021-03-24 00:00", "2021-06-01 00:00")  # 1657 candles
    router = Router().add("www.deribit.com", "/api/v2/public/get_volatility_index_data", deribit_handler(opens))
    now = "2021-06-01 00:20"
    fetched = deribit.fetch_dvol(request(router, now=now))
    params = router.params("www.deribit.com", "/api/v2/public/get_volatility_index_data")
    assert len(params) == 2
    assert int(params[0]["start_timestamp"]) == ms("2021-03-24 00:00")
    assert int(params[0]["end_timestamp"]) == ms(ts("2021-03-24 00:00") + pd.Timedelta(hours=999))
    assert int(params[1]["end_timestamp"]) == ms("2021-05-31 23:00")  # the newest COMPLETE candle
    assert params[0]["resolution"] == "3600"
    frame, dropped = clean("dvol", fetched, now)
    assert len(frame) == 1656 and dropped == {}
    assert fetched.info == {"resolution": "1h"}
    assert list(frame.columns) == ["open", "high", "low", "close"]


def test_dvol_follows_continuation_backwards_within_a_window():
    opens = hourly_opens("2026-12-01 00:00", "2026-12-02 23:00")
    router = Router().add(
        "www.deribit.com", "/api/v2/public/get_volatility_index_data", deribit_handler(opens, max_per_call=20)
    )
    fetched = deribit.fetch_dvol(request(router, now="2026-12-03 00:05", start="2026-12-01 00:00"))
    frame, _ = clean("dvol", fetched, "2026-12-03 00:05")
    assert len(frame) == 48
    assert len(router.params("www.deribit.com", "/api/v2/public/get_volatility_index_data")) == 3


# ---- Fear & Greed ------------------------------------------------------------------------------------


def test_fng_full_uses_limit_zero_and_sorts_newest_first_payload():
    days = {"2026-12-08": 10, "2026-12-10": 5, "2026-12-11": 7}  # 2026-12-09 missing upstream
    router = Router().add("api.alternative.me", "/fng/", fng_handler(days))
    fetched = alternative.fetch_fng(request(router, now="2026-12-11 01:30"))
    assert router.params("api.alternative.me", "/fng/")[0] == {"limit": "0", "format": "json"}
    frame, dropped = clean("fng", fetched, "2026-12-11 01:30")
    assert list(frame.index) == [ts("2026-12-08"), ts("2026-12-10"), ts("2026-12-11")]
    assert frame["value"].tolist() == [10.0, 5.0, 7.0] and dropped == {}


def test_fng_incremental_asks_for_recent_days_only():
    router = Router().add("api.alternative.me", "/fng/", fng_handler({"2026-12-10": 5}))
    alternative.fetch_fng(request(router, now="2026-12-11 01:30", start="2026-12-07"))
    assert router.params("api.alternative.me", "/fng/")[0]["limit"] == "7"


def test_fng_reports_api_error():
    router = Router().add("api.alternative.me", "/fng/", {"data": [], "metadata": {"error": "rate limited"}})
    with pytest.raises(SourceError, match="rate limited"):
        alternative.fetch_fng(request(router, now="2026-12-11 01:30"))


# ---- Yahoo macro --------------------------------------------------------------------------------------

NY_REGULAR_DEC10 = (ts("2026-12-10 14:30"), ts("2026-12-10 21:00"))


def _equity_payload(symbol="^GSPC", regular=NY_REGULAR_DEC10):
    elements = [
        (ts("2026-12-08 14:30"), 7257.08),
        (ts("2026-12-09 14:30"), 7258.07),
        (ts("2026-12-10 14:30"), 7046.57),
    ]
    return yahoo_payload(elements, regular=regular, symbol=symbol)


def test_yahoo_drops_session_until_regular_close():
    payload = _equity_payload()
    during = yahoo.parse_chart(payload, ts("2026-12-10 20:59"))
    after = yahoo.parse_chart(payload, ts("2026-12-10 21:00"))
    assert list(during.index) == [ts("2026-12-08"), ts("2026-12-09")]
    assert list(after.index) == [ts("2026-12-08"), ts("2026-12-09"), ts("2026-12-10")]
    assert after.iloc[-1] == pytest.approx(7046.57)
    check_time_index(after.index)


def test_yahoo_futures_live_element_and_null_close():
    # GC=F at 01:20 UTC on Dec 11: Dec 10's own element has a null close and a live element
    # stamped at the latest trade time also maps to the (still running) Dec 10 session.
    regular = (ts("2026-12-10 05:00"), ts("2026-12-11 04:59"))
    elements = [
        (ts("2026-12-08 05:00"), 3797.1),
        (ts("2026-12-09 05:00"), 3801.8),
        (ts("2026-12-10 05:00"), None),
        (ts("2026-12-11 01:20:23"), 3683.4),
    ]
    payload = yahoo_payload(elements, regular=regular, symbol="GC=F")
    running = yahoo.parse_chart(payload, ts("2026-12-11 01:30"))
    assert list(running.index) == [ts("2026-12-08"), ts("2026-12-09")]
    closed = yahoo.parse_chart(payload, ts("2026-12-11 05:00"))
    assert closed.loc[ts("2026-12-10")] == pytest.approx(3683.4)


def test_yahoo_session_date_uses_exchange_timezone_and_skips_weekends():
    # ^VIX bars are stamped 08:00 UTC (02:00 Chicago); a Sunday-evening futures tick is not a session
    elements = [(ts("2026-12-04 08:00"), 20.0), (ts("2026-12-06 23:30"), 21.0)]
    payload = yahoo_payload(elements, tz="America/Chicago", regular=(ts("2026-12-07 14:30"), ts("2026-12-07 21:15")))
    out = yahoo.parse_chart(payload, ts("2026-12-07 01:00"))
    assert list(out.index) == [ts("2026-12-04")]


def test_yahoo_without_trading_period_waits_for_local_midnight():
    payload = yahoo_payload([(ts("2026-12-10 14:30"), 1.0)], regular=None)
    assert yahoo.parse_chart(payload, ts("2026-12-11 04:59")).empty  # 23:59 in New York
    assert len(yahoo.parse_chart(payload, ts("2026-12-11 05:00"))) == 1


def _macro_router(fail: set[str] = frozenset()) -> Router:
    payloads = {}
    for column, symbol in yahoo.SYMBOLS.items():
        if column in fail:
            payloads[symbol] = lambda r: httpx.Response(404, json={"chart": {"result": None, "error": {"code": "Not Found"}}})
        else:
            payloads[symbol] = _equity_payload(symbol)
    return yahoo_router(Router(), payloads)


def test_macro_one_request_per_symbol_with_browser_user_agent():
    router = _macro_router()
    fetched = yahoo.fetch_macro(request(router, now="2026-12-11 01:30"))
    assert len(router.requests) == 6
    assert {r.headers["user-agent"] for r in router.requests} == {"Mozilla/5.0"}
    assert {r.url.params["interval"] for r in router.requests} == {"1d"}
    assert int(router.requests[0].url.params["period1"]) == secs("2010-01-01")
    assert list(fetched.frame.columns) == list(yahoo.MACRO_COLUMNS)
    assert len(fetched.frame) == 3 and fetched.warnings == []


def test_macro_tolerates_a_failing_symbol_on_incremental_but_not_on_full():
    router = _macro_router(fail={"dxy"})
    fetched = yahoo.fetch_macro(request(router, now="2026-12-11 01:30", start="2026-12-01"))
    assert fetched.frame["dxy"].isna().all() and fetched.frame["spx"].notna().all()
    assert len(fetched.warnings) == 1 and "dxy" in fetched.warnings[0]
    with pytest.raises(SourceError, match="full fetch needs every symbol"):
        yahoo.fetch_macro(request(_macro_router(fail={"dxy"}), now="2026-12-11 01:30"))


def test_macro_all_symbols_failing_raises():
    with pytest.raises(SourceError, match="every symbol failed"):
        yahoo.fetch_macro(request(_macro_router(fail=set(yahoo.SYMBOLS)), now="2026-12-11 01:30", start="2026-12-01"))


# ---- DefiLlama stablecoins ----------------------------------------------------------------------


def test_stablecoins_parse_and_drop_running_day():
    payload = stablecoins_payload({"2026-12-09": 2.8e11, "2026-12-10": 2.81e11, "2026-12-11": 2.82e11})
    router = Router().add("stablecoins.llama.fi", "/stablecoincharts/all", payload)
    fetched = defillama.fetch_stablecoins(request(router, now="2026-12-11 01:30"))
    frame, dropped = clean("stablecoins", fetched, "2026-12-11 01:30")
    assert list(frame.index) == [ts("2026-12-09"), ts("2026-12-10")]
    assert frame["total_usd"].tolist() == [2.8e11, 2.81e11] and dropped == {"in_progress": 1}


# ---- Wikimedia pageviews ------------------------------------------------------------------------


def test_wiki_full_fetch_range_user_agent_and_parsing():
    days = {"2015-07-01": 12957, "2015-07-02": 9802, "2026-12-09": 4624}
    # the newest complete day at 01:30 on Dec 11 is Dec 10, so that is the range's end
    router = Router().add("wikimedia.org", WIKI_PREFIX + "20150701/20261210", wiki_handler(days))
    fetched = wikimedia.fetch_wiki(request(router, now="2026-12-11 01:30"))
    req = router.requests[0]
    assert req.headers["user-agent"] == "candle/0.1 (local research tool)"
    frame, _ = clean("wiki", fetched, "2026-12-11 01:30")
    assert list(frame.index) == [ts("2015-07-01"), ts("2015-07-02"), ts("2026-12-09")]
    assert frame["views"].tolist() == [12957.0, 9802.0, 4624.0]


def test_wiki_404_means_no_new_data():
    router = Router().add("wikimedia.org", WIKI_PREFIX + "20261210/20261210", wiki_handler({}))
    fetched = wikimedia.fetch_wiki(request(router, now="2026-12-11 01:30", start="2026-12-10"))
    assert fetched.frame.empty and list(fetched.frame.columns) == ["views"]
