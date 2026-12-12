"""A fake world of every upstream API with short histories ending near ``now``.

Handlers read the world's mutable state on every request, so a test can advance the clock,
append records, revise values or break a source between two updates.
"""

from __future__ import annotations

from typing import Any, Callable

import httpx
import pandas as pd

from candle.data.sources import coinmetrics, yahoo

from .helpers_data import Router, make_http, ms, secs, ts
from .helpers_data_apis import (
    WIKI_PREFIX,
    binance_klines_handler,
    bitstamp_ohlc_handler,
    coinmetrics_handler,
    deribit_handler,
    fng_handler,
    funding_handler,
    hourly_opens,
    stablecoins_payload,
    wiki_handler,
    yahoo_payload,
)

SPOT = "data-api.binance.vision"
SPOT_MIRROR = "api.binance.com"
KLINES = "/api/v3/klines"
FUNDING = ("fapi.binance.com", "/fapi/v1/fundingRate")
BITSTAMP = ("www.bitstamp.net", "/api/v2/ohlc/btcusd/")
COINMETRICS = ("community-api.coinmetrics.io", "/v4/timeseries/asset-metrics")
DERIBIT = ("www.deribit.com", "/api/v2/public/get_volatility_index_data")
FNG = ("api.alternative.me", "/fng/")
STABLE = ("stablecoins.llama.fi", "/stablecoincharts/all")


def _days(start: str, end: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="D")]


class World:
    """Every source, serving data from late November 2026 up to ``now``."""

    def __init__(self, now: str = "2026-12-11 01:30") -> None:
        self.now = ts(now)
        self.klines = hourly_opens("2026-12-01 00:00", "2026-12-11 01:00")
        self.kline_prices: dict[int, float] = {}
        self.bitstamp_daily = [secs(d) for d in _days("2026-11-01", "2026-12-11")]
        self.bitstamp_hourly = [int(t // 1000) for t in hourly_opens("2026-12-01 00:00", "2026-12-11 01:00")]
        self.onchain = {d: {m: str(10.0 + i) for i, m in enumerate(coinmetrics.ONCHAIN_COLUMNS)} for d in _days("2026-11-01", "2026-12-09")}
        self.onchain["2026-12-10"] = {m: None for m in coinmetrics.ONCHAIN_COLUMNS} | {"PriceUSD": "47010.0"}
        self.funding = [ms("2026-12-01") + 8 * 3_600_000 * i for i in range(31)]
        self.dvol = hourly_opens("2026-12-01 00:00", "2026-12-11 01:00")
        self.fng = {d: 20 + i % 50 for i, d in enumerate(_days("2026-11-01", "2026-12-11"))}
        self.yahoo_elements = [(ts(f"{d} 14:30"), 7000.0 + i) for i, d in enumerate(_days("2026-11-02", "2026-12-10")) if pd.Timestamp(d).weekday() < 5]
        self.yahoo_regular = (ts("2026-12-10 14:30"), ts("2026-12-10 21:00"))
        self.stablecoins = {d: 2.8e11 + i * 1e8 for i, d in enumerate(_days("2026-11-01", "2026-12-11"))}
        self.wiki = {d: 4000 + i for i, d in enumerate(_days("2026-11-01", "2026-12-09"))}
        self.broken: dict[tuple[str, str], Callable[[httpx.Request], httpx.Response]] = {}
        self.router = Router()
        self._register()

    # ---- wiring -----------------------------------------------------------------------------

    def _route(self, host: str, path: str, make: Callable[[], Callable[[httpx.Request], httpx.Response]]) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            override = self.broken.get((host, path)) or self.broken.get((host, "*"))
            return override(request) if override else make()(request)

        self.router.add(host, path, handler)

    def _register(self) -> None:
        for host in (SPOT, SPOT_MIRROR):
            self._route(host, KLINES, lambda: binance_klines_handler(self.klines, self.kline_prices))
        self._route(*FUNDING, lambda: funding_handler(self.funding))
        self._route(*BITSTAMP, lambda: bitstamp_ohlc_handler(daily_s=self.bitstamp_daily, hourly_s=self.bitstamp_hourly))
        self._route(*COINMETRICS, lambda: coinmetrics_handler(self.onchain))
        self._route(*DERIBIT, lambda: deribit_handler(self.dvol))
        self._route(*FNG, lambda: fng_handler(self.fng))
        self._route(*STABLE, lambda: (lambda r: httpx.Response(200, json=stablecoins_payload(self.stablecoins))))
        for symbol in yahoo.SYMBOLS.values():
            self._route(
                "query1.finance.yahoo.com",
                f"/v8/finance/chart/{symbol}",
                lambda symbol=symbol: (
                    lambda r: httpx.Response(
                        200, json=yahoo_payload(self.yahoo_elements, regular=self.yahoo_regular, symbol=symbol)
                    )
                ),
            )

    def http(self, **kwargs: Any):
        """An Http client served by this world (Wikimedia paths are routed dynamically)."""
        return make_http(WikiAwareRouter(self), **kwargs)

    # ---- mutations --------------------------------------------------------------------------

    def advance(self, hours: int) -> None:
        """Move the clock forward and let every source publish what that period produced."""
        old = self.now
        self.now = old + pd.Timedelta(hours=hours)
        new_hours = hourly_opens(old.floor("h") + pd.Timedelta(hours=1), self.now.floor("h"))
        self.klines += new_hours
        self.dvol += new_hours
        self.bitstamp_hourly += [t // 1000 for t in new_hours]
        for day in pd.date_range(old.floor("D") + pd.Timedelta(days=1), self.now.floor("D"), freq="D"):
            key = day.strftime("%Y-%m-%d")
            self.bitstamp_daily.append(secs(day))
            self.fng[key] = 50
            self.stablecoins[key] = 3e11
        last_funding = self.funding[-1]
        while last_funding + 8 * 3_600_000 <= self.now.value // 1_000_000:
            last_funding += 8 * 3_600_000
            self.funding.append(last_funding)

    def break_source(self, host: str, path: str = "*", status: int = 500) -> None:
        self.broken[(host, path)] = lambda r: httpx.Response(status, text=f"{host} is having a bad day")

    def repair(self) -> None:
        self.broken.clear()


class WikiAwareRouter:
    """Delegates to the world's router, mapping any Wikimedia pageviews path to one handler."""

    def __init__(self, world: World) -> None:
        self.world = world

    def __call__(self, request: httpx.Request) -> httpx.Response:
        router = self.world.router
        if request.url.host == "wikimedia.org" and request.url.path.startswith(WIKI_PREFIX):
            router.requests.append(request)
            override = self.world.broken.get(("wikimedia.org", "*"))
            return override(request) if override else wiki_handler(self.world.wiki)(request)
        return router(request)
