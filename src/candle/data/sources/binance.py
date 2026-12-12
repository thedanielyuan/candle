"""Binance: spot BTCUSDT hourly klines and USD-M perpetual funding rates (keyless).

Spot klines come from ``data-api.binance.vision`` (Binance's public market-data mirror)
with ``api.binance.com`` as a fallback host.  Hours in which the exchange was down are
simply absent from the API; those gaps are kept.
"""

from __future__ import annotations

import logging

import pandas as pd

from ...core import utc_timestamp
from ..errors import SourceError
from ..http import Http
from ..spec import FetchRequest, Fetched, make_frame, ms_to_timestamp, timestamp_ms

log = logging.getLogger("candle.data")

SPOT_HOSTS: tuple[str, ...] = ("https://data-api.binance.vision", "https://api.binance.com")
KLINES_PATH = "/api/v3/klines"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"

#: First hourly bar of BTCUSDT on Binance spot.
SPOT_START = utc_timestamp("2017-08-17 04:00")
#: First funding of the BTCUSDT perpetual is 2019-09-10 08:00; ``startTime=0`` would be
#: ignored by the API (it returns the latest rows), so full fetches start here.
FUNDING_START = utc_timestamp("2019-09-09 00:00")

KLINE_LIMIT = 1000
FUNDING_LIMIT = 1000
HOUR = pd.Timedelta(hours=1)

#: Columns of ``btc_1h`` in the order of the kline array fields they come from.
BTC_1H_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
)
_KLINE_FIELDS = {"open": 1, "high": 2, "low": 3, "close": 4, "volume": 5, "quote_volume": 7, "trades": 8,
                 "taker_buy_volume": 9, "taker_buy_quote_volume": 10}

FUNDING_COLUMNS: tuple[str, ...] = ("funding_rate",)


def fetch_spot_klines(http: Http, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    """Complete BTCUSDT 1h bars opening at or after ``start``, paginating forward.

    Raises :class:`SourceError` if no Binance spot host answers.
    """
    hosts = list(SPOT_HOSTS)
    rows: list[list] = []
    cursor = start.floor("h")
    while cursor + HOUR <= now:
        params = {"symbol": "BTCUSDT", "interval": "1h", "startTime": timestamp_ms(cursor), "limit": KLINE_LIMIT}
        batch = _get_spot(http, hosts, params)
        if not isinstance(batch, list):
            raise SourceError("binance", f"unexpected klines payload of type {type(batch).__name__}")
        if not batch:
            break
        rows.extend(batch)
        following = ms_to_timestamp(batch[-1][0]) + HOUR
        if following <= cursor:
            break
        cursor = following
    stamps = [int(r[0]) for r in rows]
    data = {column: [r[i] for r in rows] for column, i in _KLINE_FIELDS.items()}
    return make_frame(stamps, data, BTC_1H_COLUMNS, unit="ms")


def _get_spot(http: Http, hosts: list[str], params: dict) -> object:
    """GET klines from the first spot host that answers; a host that works moves to the front."""
    errors: list[SourceError] = []
    for host in list(hosts):
        try:
            payload = http.get_json(host + KLINES_PATH, source="binance", params=params)
        except SourceError as exc:
            log.warning("binance: host %s failed: %s", host, exc)
            errors.append(exc)
            continue
        if hosts[0] != host:
            hosts.remove(host)
            hosts.insert(0, host)
        return payload
    raise SourceError("binance", "every spot host failed: " + " | ".join(str(e) for e in errors))


def fetch_funding(req: FetchRequest) -> Fetched:
    """8-hourly BTCUSDT perpetual funding rates, stamped at the funding time (floored to the minute)."""
    start = FUNDING_START if req.start is None else max(req.start, FUNDING_START)
    cursor = timestamp_ms(start)
    rows: list[dict] = []
    while True:
        batch = req.http.get_json(
            FUNDING_URL,
            source="binance-futures",
            params={"symbol": "BTCUSDT", "startTime": cursor, "limit": FUNDING_LIMIT},
        )
        if not isinstance(batch, list):
            raise SourceError("binance-futures", f"unexpected funding payload of type {type(batch).__name__}")
        rows.extend(batch)
        if len(batch) < FUNDING_LIMIT:
            break
        last = int(batch[-1]["fundingTime"])
        if last + 1 <= cursor:
            break
        cursor = last + 1
    stamps = pd.DatetimeIndex([ms_to_timestamp(r["fundingTime"]) for r in rows]).floor("min")
    frame = make_frame(stamps, {"funding_rate": [r.get("fundingRate") for r in rows]}, FUNDING_COLUMNS)
    return Fetched(frame, "binance-futures")
