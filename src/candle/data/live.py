"""The current BTC price from the first public ticker that answers.

Tried in order: Binance (BTCUSDT), Coinbase, Kraken, Bitstamp (BTC/USD).  USDT is treated as
USD, as everywhere in candle.  Each ticker gets two quick attempts so a dead exchange does not
hold up the fallback chain.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from ..core import utc_timestamp
from .errors import SourceError
from .http import Http

log = logging.getLogger("candle.data")


@dataclass(frozen=True)
class LivePrice:
    """A spot price: ``time`` is the exchange's quote time when it gives one, else receipt time."""

    time: pd.Timestamp
    price: float
    source: str


def _binance(payload: Any, now: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    return now, float(payload["price"])


def _coinbase(payload: Any, now: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    when = utc_timestamp(payload["time"]) if payload.get("time") else now
    return when, float(payload["price"])


def _kraken(payload: Any, now: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    if payload.get("error"):
        raise ValueError(f"Kraken reported {payload['error']}")
    (ticker,) = payload["result"].values()
    return now, float(ticker["c"][0])


def _bitstamp(payload: Any, now: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    when = utc_timestamp(pd.Timestamp(int(payload["timestamp"]), unit="s")) if payload.get("timestamp") else now
    return when, float(payload["last"])


Parser = Callable[[Any, pd.Timestamp], tuple[pd.Timestamp, float]]

TICKERS: tuple[tuple[str, str, dict[str, str] | None, Parser], ...] = (
    ("binance", "https://data-api.binance.vision/api/v3/ticker/price", {"symbol": "BTCUSDT"}, _binance),
    ("coinbase", "https://api.exchange.coinbase.com/products/BTC-USD/ticker", None, _coinbase),
    ("kraken", "https://api.kraken.com/0/public/Ticker", {"pair": "XBTUSD"}, _kraken),
    ("bitstamp", "https://www.bitstamp.net/api/v2/ticker/btcusd/", None, _bitstamp),
)


def latest_price() -> LivePrice:
    """The latest BTC price; raises :class:`SourceError` only if every ticker fails."""
    with Http(max_attempts=2) as http:
        return fetch_latest_price(http)


def fetch_latest_price(http: Http, now: Any = None) -> LivePrice:
    """:func:`latest_price` with an explicit HTTP client and clock (used by tests)."""
    errors: list[str] = []
    for name, url, params, parse in TICKERS:
        received = utc_timestamp(now) if now is not None else utc_timestamp(pd.Timestamp.now(tz="UTC"))
        try:
            payload = http.get_json(url, source=name, params=params)
            when, price = parse(payload, received)
        except (SourceError, KeyError, TypeError, ValueError, AttributeError) as exc:
            log.warning("latest price: %s failed: %s", name, exc)
            errors.append(f"{name}: {exc}")
            continue
        if not (math.isfinite(price) and price > 0):
            log.warning("latest price: %s returned an implausible price %r", name, price)
            errors.append(f"{name}: implausible price {price!r}")
            continue
        return LivePrice(time=when, price=price, source=name)
    raise SourceError("latest_price", "every price source failed: " + " | ".join(errors))
