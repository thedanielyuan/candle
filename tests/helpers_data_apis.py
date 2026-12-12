"""Small fake versions of each upstream API, in their real response shapes.

Each ``*_handler`` returns an httpx handler that serves a given history with the same
pagination semantics and quirks as the real endpoint (verified against the live APIs on
2026-12-11), so the fetchers' pagination logic is exercised for real.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping
from urllib.parse import urlencode

import httpx
import pandas as pd

from .helpers_data import Router, ms, secs, ts

HOUR_MS = 3_600_000
DAY_S = 86_400


def _int(request: httpx.Request, key: str, default: int) -> int:
    value = request.url.params.get(key)
    return default if value is None else int(value)


# ---- Binance spot klines -----------------------------------------------------------------


def kline_row(open_ms: int, price: float | None = None) -> list[Any]:
    p = price if price is not None else 100.0 + (open_ms // HOUR_MS) % 50
    return [
        open_ms,
        f"{p:.2f}",
        f"{p * 1.01:.2f}",
        f"{p * 0.99:.2f}",
        f"{p + 0.5:.2f}",
        "10.5",
        open_ms + HOUR_MS - 1,
        f"{10.5 * p:.2f}",
        42,
        "6.25",
        f"{6.25 * p:.2f}",
        "0",
    ]


def binance_klines_handler(opens_ms: Iterable[int], prices: Mapping[int, float] | None = None):
    """Serve klines with ``openTime >= startTime`` (``startTime=0``: from the first), up to ``limit``."""
    opens = sorted(opens_ms)
    prices = dict(prices or {})

    def handler(request: httpx.Request) -> httpx.Response:
        start = _int(request, "startTime", 0)
        limit = min(_int(request, "limit", 500), 1000)
        rows = [kline_row(t, prices.get(t)) for t in opens if t >= start][:limit]
        return httpx.Response(200, json=rows)

    return handler


def hourly_opens(start: Any, end: Any, skip: Iterable[Any] = ()) -> list[int]:
    """Epoch-ms opens of every hour in [start, end], minus ``skip``."""
    skipped = {ms(s) for s in skip}
    stamps = pd.date_range(ts(start), ts(end), freq="h")
    return [ms(s) for s in stamps if ms(s) not in skipped]


# ---- Binance funding -----------------------------------------------------------------------


def funding_handler(times_ms: Iterable[int], rates: Mapping[int, str] | None = None):
    """Serve funding rows with ``fundingTime >= startTime``; a missing or zero ``startTime``
    is ignored by the real API, which then returns the LATEST ``limit`` rows."""
    times = sorted(times_ms)
    rates = dict(rates or {})

    def handler(request: httpx.Request) -> httpx.Response:
        start = _int(request, "startTime", 0)
        limit = min(_int(request, "limit", 100), 1000)
        if start == 0:
            chosen = times[-limit:]
        else:
            chosen = [t for t in times if t >= start][:limit]
        rows = [
            {"symbol": "BTCUSDT", "fundingTime": t, "fundingRate": rates.get(t, "0.00010000"), "markPrice": ""}
            for t in chosen
        ]
        return httpx.Response(200, json=rows)

    return handler


# ---- Bitstamp OHLC ---------------------------------------------------------------------------


def bitstamp_ohlc_handler(daily_s: Iterable[int] = (), hourly_s: Iterable[int] = ()):
    """Serve ``{"data": {"ohlc": [...]}}`` bars with ``timestamp >= start``, up to ``limit``."""
    series = {86400: sorted(daily_s), 3600: sorted(hourly_s)}

    def handler(request: httpx.Request) -> httpx.Response:
        step = _int(request, "step", 86400)
        start = _int(request, "start", 0)
        limit = min(_int(request, "limit", 1000), 1000)
        stamps = [t for t in series[step] if t >= start][:limit]
        bars = [
            {
                "timestamp": str(t),
                "open": f"{200 + (t // step) % 7:.2f}",
                "high": f"{210 + (t // step) % 7:.2f}",
                "low": f"{190 + (t // step) % 7:.2f}",
                "close": f"{205 + (t // step) % 7:.2f}",
                "volume": "3.50000000",
            }
            for t in stamps
        ]
        return httpx.Response(200, json={"data": {"pair": "BTC/USD", "ohlc": bars}})

    return handler


def daily_stamps_s(start: Any, end: Any) -> list[int]:
    return [secs(s) for s in pd.date_range(ts(start), ts(end), freq="D")]


# ---- Coin Metrics ---------------------------------------------------------------------------


def coinmetrics_handler(days: Mapping[str, Mapping[str, Any]], *, page_size_cap: int | None = None):
    """Serve asset-metrics rows for ``days`` ({"YYYY-MM-DD": {metric: "str" or None}}).

    Supports ``start_time``, ``page_size``, ``paging_from=start`` and ``next_page_token``.
    """
    ordered = sorted(days)

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        start = params.get("start_time", "1970-01-01")[:10]
        size = int(params.get("page_size", 100))
        if page_size_cap:
            size = min(size, page_size_cap)
        offset = int(params.get("next_page_token", 0))
        metrics = params["metrics"].split(",")
        chosen = [d for d in ordered if d >= start]
        page = chosen[offset : offset + size]
        data = []
        for day in page:
            row: dict[str, Any] = {"asset": "btc", "time": f"{day}T00:00:00.000000000Z"}
            for metric in metrics:
                if metric in days[day]:
                    row[metric] = days[day][metric]
                    row[f"{metric}-status"] = "flash"
            data.append(row)
        body: dict[str, Any] = {"data": data}
        if offset + size < len(chosen):
            query = dict(params)
            query["next_page_token"] = str(offset + size)
            body["next_page_token"] = str(offset + size)
            body["next_page_url"] = f"https://{request.url.host}{request.url.path}?{urlencode(query)}"
        return httpx.Response(200, json=body)

    return handler


# ---- Deribit DVOL ----------------------------------------------------------------------------


def deribit_handler(opens_ms: Iterable[int], *, max_per_call: int = 1000):
    """Serve DVOL candles in [start_timestamp, end_timestamp]: the NEWEST ``max_per_call`` of
    them, with ``continuation`` = the newest candle not returned (the next ``end_timestamp``)."""
    opens = sorted(opens_ms)

    def handler(request: httpx.Request) -> httpx.Response:
        start = _int(request, "start_timestamp", 0)
        end = _int(request, "end_timestamp", 0)
        inside = [t for t in opens if start <= t <= end]
        chosen = inside[-max_per_call:]
        rest = inside[: -max_per_call] if len(inside) > max_per_call else []
        data = [[t, 50.0, 52.0, 49.0, 50.5 + 0.5 * ((t // HOUR_MS) % 3)] for t in chosen]
        continuation = rest[-1] if rest else None
        return httpx.Response(200, json={"jsonrpc": "2.0", "result": {"data": data, "continuation": continuation}})

    return handler


# ---- alternative.me Fear & Greed ----------------------------------------------------------


def fng_handler(days: Mapping[str, int]):
    """Serve ``limit`` newest records (``limit=0``: all), newest first, values as strings."""
    ordered = sorted(days, reverse=True)

    def handler(request: httpx.Request) -> httpx.Response:
        limit = _int(request, "limit", 1)
        chosen = ordered if limit == 0 else ordered[:limit]
        data = [
            {"value": str(days[d]), "value_classification": "Fear", "timestamp": str(secs(d))} for d in chosen
        ]
        if data:
            data[0]["time_until_update"] = "3600"
        return httpx.Response(200, json={"name": "Fear and Greed Index", "data": data, "metadata": {"error": None}})

    return handler


# ---- Yahoo chart -----------------------------------------------------------------------------


def yahoo_payload(
    elements: list[tuple[Any, float | None]],
    *,
    tz: str = "America/New_York",
    regular: tuple[Any, Any] | None = None,
    symbol: str = "^GSPC",
) -> dict[str, Any]:
    """A chart payload: ``elements`` are (UTC timestamp, close); ``regular`` is the current
    regular trading period (start, end) as UTC timestamps."""
    meta: dict[str, Any] = {"symbol": symbol, "exchangeTimezoneName": tz, "regularMarketTime": secs(elements[-1][0]) if elements else 0}
    if regular is not None:
        meta["currentTradingPeriod"] = {
            "regular": {"timezone": "EST", "start": secs(regular[0]), "end": secs(regular[1]), "gmtoffset": -18000}
        }
    return {
        "chart": {
            "result": [
                {
                    "meta": meta,
                    "timestamp": [secs(t) for t, _ in elements],
                    "indicators": {"quote": [{"close": [c for _, c in elements]}], "adjclose": [{"adjclose": [c for _, c in elements]}]},
                }
            ],
            "error": None,
        }
    }


def yahoo_router(router: Router, payloads: Mapping[str, Any]) -> Router:
    """Register one chart route per Yahoo symbol (payload dict or handler)."""
    for symbol, payload in payloads.items():
        router.add("query1.finance.yahoo.com", f"/v8/finance/chart/{symbol}", payload)
    return router


# ---- DefiLlama and Wikimedia ----------------------------------------------------------------


def stablecoins_payload(days: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {
            "date": str(secs(d)),
            "totalCirculating": {"peggedUSD": v},
            "totalCirculatingUSD": {"peggedUSD": v, "peggedEUR": 1.0},
        }
        for d, v in sorted(days.items())
    ]


WIKI_PREFIX = "/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/Bitcoin/daily/"


def wiki_handler(days: Mapping[str, int]):
    """Serve pageviews for days in the URL's [start, end] range; 404 when there are none."""

    def handler(request: httpx.Request) -> httpx.Response:
        start, end = request.url.path[len(WIKI_PREFIX) :].split("/")
        items = [
            {
                "project": "en.wikipedia",
                "article": "Bitcoin",
                "granularity": "daily",
                "timestamp": d.replace("-", "") + "00",
                "access": "all-access",
                "agent": "user",
                "views": v,
            }
            for d, v in sorted(days.items())
            if start <= d.replace("-", "") <= end
        ]
        if not items:
            return httpx.Response(404, json={"title": "Not Found", "detail": "no data for those dates"})
        return httpx.Response(200, json={"items": items})

    return handler


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
