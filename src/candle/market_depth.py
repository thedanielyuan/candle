"""Point-in-time BTC market observations from three public, keyless HTTP APIs.

Exchange timestamps describe the returned data. Callers must also store when
the snapshot was received before using it in any historical experiment. Each
observation covers only the named instrument on a single exchange.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx

_BOOK = "https://api.coinbase.com/api/v3/brokerage/market/product_book?product_id=BTC-USD&limit=20"
_INTEREST = "https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId=BTC-USDT-SWAP"
_TRADES = (
    "https://www.deribit.com/api/v2/public/get_last_trades_by_instrument"
    "?instrument_name=BTC-PERPETUAL&count=1000&sorting=desc"
)
_TIMEOUT = httpx.Timeout(2.5, connect=1.5, pool=1.0)
_MAX_BYTES = 1024 * 1024
_Observation = tuple[datetime, str, str, dict[str, float | int]]


def _positive(raw: object) -> float:
    if type(raw) not in (str, int, float):
        raise ValueError("invalid amount")
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid amount")
    return value


def _millis(raw: object) -> datetime:
    if type(raw) not in (int, str) or len(str(raw)) != 13 or not str(raw).isdecimal():
        raise ValueError("expected epoch milliseconds")
    return datetime.fromtimestamp(int(raw) / 1000, UTC)


def _fetch(
    client: httpx.Client, now: datetime, source: str, url: str,
    max_age: timedelta, parse: Callable[[dict], _Observation],
) -> dict:
    if now.tzinfo is None:
        raise ValueError("now must include a timezone")
    result = {
        "source": source, "url": url, "status": "unavailable",
        "display": "Unavailable", "as_of": None, "values": {},
    }
    try:
        with client.stream("GET", url, timeout=_TIMEOUT, follow_redirects=False) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > _MAX_BYTES:
                    raise ValueError("unexpected response size")
        stamp, display, note, values = parse(json.loads(body))
        if not all(math.isfinite(x) for x in values.values()):
            raise ValueError("non-finite observation")
        # The supplied clock can precede the network round trip. Keep the
        # exchange's original time, and reject larger clock discrepancies.
        if stamp.tzinfo is None or stamp > now + timedelta(seconds=5):
            raise ValueError("invalid observation time")
        result.update(
            as_of=stamp.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            status="stale" if now - stamp > max_age else "ok",
            display=display, note=note, values=values,
        )
    except httpx.HTTPStatusError as exc:
        result["note"] = f"{source} returned HTTP {exc.response.status_code}."
    except (httpx.HTTPError, OSError):
        result["note"] = f"Could not reach {source}."
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        result["note"] = f"{source} returned incomplete or invalid data."
    return result


def _parse_book(payload: dict) -> _Observation:
    book = payload["pricebook"]
    if book["product_id"] != "BTC-USD":
        raise ValueError("wrong instrument")

    def side(levels: list, sign: int) -> tuple[float, float]:
        if not isinstance(levels, list) or len(levels) != 20:
            raise ValueError("incomplete order book")
        prices = [_positive(level["price"]) for level in levels]
        if any(sign * (b - a) <= 0 for a, b in zip(prices, prices[1:])):
            raise ValueError("duplicate or out-of-order level")
        return prices[0], math.fsum(_positive(level["size"]) for level in levels)

    bid, bids = side(book["bids"], -1)
    ask, asks = side(book["asks"], 1)
    if ask <= bid:
        raise ValueError("crossed or locked book")
    imbalance = (bids - asks) / math.fsum([bids, asks])
    spread = 10_000 * (ask - bid) / math.fsum([bid / 2, ask / 2])
    return (
        datetime.fromisoformat(book["time"]),
        f"{imbalance:+.1%} imbalance",
        "BTC-USD spot, best 20 prices per side. Positive means more BTC on bids.",
        {"imbalance": imbalance, "bid_btc": bids, "ask_btc": asks, "spread_bps": spread, "levels": 20},
    )


def _parse_interest(payload: dict) -> _Observation:
    if payload["code"] != "0" or not isinstance(payload["data"], list):
        raise ValueError("request failed")
    row, = payload["data"]
    if row["instId"] != "BTC-USDT-SWAP" or row["instType"] != "SWAP":
        raise ValueError("wrong instrument")
    btc, usd = _positive(row["oiCcy"]), _positive(row["oiUsd"])
    return (
        _millis(row["ts"]),
        f"{btc:,.1f} BTC",
        f"BTC-USDT perpetual on OKX only. Outstanding contracts worth ${usd:,.0f}.",
        {"open_interest_btc": btc, "open_interest_usd": usd},
    )


def _parse_trades(payload: dict) -> _Observation:
    # Deribit documents liquidation as an optional marker on each trade.
    # M = maker, T = taker, MT = both. A trade with both sides counts once.
    if payload["jsonrpc"] != "2.0" or "error" in payload:
        raise ValueError("request failed")
    trades = payload["result"]["trades"]
    if not isinstance(trades, list) or not 1 <= len(trades) <= 1000:
        raise ValueError("no usable trade sample")
    seen = set()
    stamps, amounts, flagged = [], [], []
    for trade in trades:
        if trade["instrument_name"] != "BTC-PERPETUAL":
            raise ValueError("wrong instrument")
        trade_id = trade["trade_id"]
        if not isinstance(trade_id, str) or not trade_id.strip() or trade_id in seen:
            raise ValueError("missing or duplicate trade identifier")
        seen.add(trade_id)
        stamps.append(_millis(trade["timestamp"]))
        amounts.append(_positive(trade["amount"]))  # USD for this inverse contract
        if "liquidation" in trade:
            if trade["liquidation"] not in ("M", "T", "MT"):
                raise ValueError("unknown liquidation flag")
            flagged.append(amounts[-1])
    latest = max(stamps)
    span = (latest - min(stamps)).total_seconds()
    usd = math.fsum(flagged)
    return (
        latest,
        f"${usd:,.0f} flagged" if flagged else "No flags in sample",
        f"Deribit BTC perpetual only. {len(flagged):,} of {len(trades):,} trades over {span:,.0f}s flagged. "
        "Samples can overlap.",
        {
            "liquidation_trades": len(flagged), "liquidation_usd": usd,
            "sample_trades": len(trades), "span_seconds": span,
            "liquidation_share": usd / math.fsum(amounts),
        },
    )


def order_book(client: httpx.Client, now: datetime) -> dict:
    """Coinbase BTC-USD bid minus ask size divided by total size, in [-1, 1]."""
    return _fetch(client, now, "Coinbase", _BOOK, timedelta(minutes=2), _parse_book)


def open_interest(client: httpx.Client, now: datetime) -> dict:
    """OKX BTC-USDT swap open interest in BTC and USD as reported by the venue."""
    return _fetch(client, now, "OKX", _INTEREST, timedelta(minutes=5), _parse_interest)


def liquidations(client: httpx.Client, now: datetime) -> dict:
    """Latest public Deribit BTC perpetual fills, with flagged USD notional and USD fraction.

    The sample is bounded by trade count. Do not sum successive snapshots or
    interpret it as an hourly total or a count of distinct liquidated accounts.
    """
    return _fetch(client, now, "Deribit", _TRADES, timedelta(minutes=5), _parse_trades)
