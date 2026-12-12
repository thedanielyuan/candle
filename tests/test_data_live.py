"""latest_price(): the ticker fallback chain."""

from __future__ import annotations

import httpx
import pytest

from candle.data import live
from candle.data.errors import SourceError
from candle.data.live import LivePrice, fetch_latest_price

from .helpers_data import Router, connect_error, make_http, ts

NOW = "2026-12-11 01:33"

BINANCE = ("data-api.binance.vision", "/api/v3/ticker/price", {"symbol": "BTCUSDT", "price": "47236.45000000"})
COINBASE = (
    "api.exchange.coinbase.com",
    "/products/BTC-USD/ticker",
    {"price": "47205.74", "time": "2026-12-11T01:33:47.568204243Z", "bid": "47205.73"},
)
KRAKEN = (
    "api.kraken.com",
    "/0/public/Ticker",
    {"error": [], "result": {"XXBTZUSD": {"a": ["47206.6", "1", "1.000"], "c": ["47206.60000", "0.0003235"]}}},
)
BITSTAMP = ("www.bitstamp.net", "/api/v2/ticker/btcusd/", {"timestamp": "1796952826", "last": "47201.87"})


def router_with(*routes) -> Router:
    router = Router()
    for host, path, handler in routes:
        router.add(host, path, handler)
    return router


def down(host, path):
    return (host, path, lambda r: httpx.Response(503, text="down"))


def test_binance_first():
    router = router_with(BINANCE, COINBASE, KRAKEN, BITSTAMP)
    price = fetch_latest_price(make_http(router, min_interval=0.0), now=NOW)
    assert price == LivePrice(time=ts(NOW), price=47236.45, source="binance")
    assert router.requests[0].url.params["symbol"] == "BTCUSDT"
    assert len(router.requests) == 1


def test_falls_back_to_coinbase_with_its_quote_time():
    router = router_with(down(*BINANCE[:2]), COINBASE, KRAKEN, BITSTAMP)
    price = fetch_latest_price(make_http(router, min_interval=0.0), now=NOW)
    assert price.source == "coinbase" and price.price == 47205.74
    assert price.time == ts("2026-12-11 01:33:47.568204243")


def test_falls_back_to_kraken_then_bitstamp():
    router = router_with(
        ("data-api.binance.vision", "/api/v3/ticker/price", connect_error),
        down(*COINBASE[:2]),
        KRAKEN,
        BITSTAMP,
    )
    price = fetch_latest_price(make_http(router, min_interval=0.0), now=NOW)
    assert price.source == "kraken" and price.price == 47206.6 and price.time == ts(NOW)
    assert router.requests[-1].url.params["pair"] == "XBTUSD"

    kraken_error = ("api.kraken.com", "/0/public/Ticker", {"error": ["EService:Unavailable"], "result": {}})
    router = router_with(down(*BINANCE[:2]), down(*COINBASE[:2]), kraken_error, BITSTAMP)
    price = fetch_latest_price(make_http(router, min_interval=0.0), now=NOW)
    assert price.source == "bitstamp" and price.price == 47201.87
    assert price.time == ts(1796952826 * 10**9)


def test_implausible_price_is_skipped():
    zero = ("data-api.binance.vision", "/api/v3/ticker/price", {"symbol": "BTCUSDT", "price": "0"})
    router = router_with(zero, COINBASE, KRAKEN, BITSTAMP)
    assert fetch_latest_price(make_http(router, min_interval=0.0), now=NOW).source == "coinbase"


def test_raises_only_when_every_source_fails():
    router = router_with(down(*BINANCE[:2]), down(*COINBASE[:2]), down(*KRAKEN[:2]), down(*BITSTAMP[:2]))
    with pytest.raises(SourceError) as info:
        fetch_latest_price(make_http(router, min_interval=0.0, max_attempts=2), now=NOW)
    message = str(info.value)
    for name in ("binance", "coinbase", "kraken", "bitstamp"):
        assert name in message
    assert len(router.requests) == 8  # two attempts each


def test_public_latest_price_uses_two_quick_attempts(monkeypatch):
    router = router_with(BINANCE)
    created = {}

    def fake_http(**kwargs):
        created.update(kwargs)
        return make_http(router, min_interval=0.0, **kwargs)

    monkeypatch.setattr(live, "Http", fake_http)
    price = live.latest_price()
    assert price.source == "binance" and created == {"max_attempts": 2}
