"""Bitstamp BTC/USD OHLC (keyless): the long daily history, and the hourly fallback for ``btc_1h``.

Note: Bitstamp reports periods in which it was offline (e.g. 6-8 January 2015) as bars with
zero volume and a flat price equal to the last trade, rather than omitting them.  Those rows
are kept as published; the metadata counts them (``zero_volume_rows``).
"""

from __future__ import annotations

import pandas as pd

from ...core import utc_timestamp
from ..errors import SourceError
from ..http import Http
from ..spec import FetchRequest, Fetched, make_frame, timestamp_s
from .binance import BTC_1H_COLUMNS

OHLC_URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"

#: First daily bar (2011-08-18).  A ``start`` before the first bar may return nothing.
DAILY_START = utc_timestamp("2011-08-18")
LIMIT = 1000
DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)

DAILY_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")


def fetch_ohlc(http: Http, step: pd.Timedelta, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    """Complete bars of length ``step`` opening at or after ``start``, paginating forward."""
    seconds = int(step.total_seconds())
    rows: list[dict] = []
    cursor = start.floor(step)
    while cursor + step <= now:
        payload = http.get_json(
            OHLC_URL, source="bitstamp", params={"step": seconds, "limit": LIMIT, "start": timestamp_s(cursor)}
        )
        try:
            batch = payload["data"]["ohlc"]
        except (KeyError, TypeError) as exc:
            raise SourceError("bitstamp", f"unexpected OHLC payload (no data.ohlc): {str(payload)[:200]}") from exc
        if not batch:
            break
        rows.extend(batch)
        following = utc_timestamp(pd.Timestamp(int(batch[-1]["timestamp"]), unit="s")) + step
        if following <= cursor:
            break
        cursor = following
    stamps = [int(r["timestamp"]) for r in rows]
    data = {column: [r.get(column) for r in rows] for column in DAILY_COLUMNS}
    return make_frame(stamps, data, DAILY_COLUMNS, unit="s")


def fetch_daily(req: FetchRequest) -> Fetched:
    """``btc_1d_bitstamp``: daily bars stamped at their 00:00 UTC open."""
    start = DAILY_START if req.start is None else max(req.start, DAILY_START)
    return Fetched(fetch_ohlc(req.http, DAY, start, req.now), "bitstamp")


def fetch_hourly_as_btc_1h(http: Http, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    """Hourly bars in the ``btc_1h`` schema; fields Bitstamp does not publish are NaN."""
    frame = fetch_ohlc(http, HOUR, start, now)
    return frame.reindex(columns=list(BTC_1H_COLUMNS)).astype("float64")
