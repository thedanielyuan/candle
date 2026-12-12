"""Deribit DVOL: the BTC 30-day implied-volatility index, hourly candles (keyless).

Pagination, verified against the live API on 2026-12-11: a call returns at most 1000
candles, the NEWEST ones in ``[start_timestamp, end_timestamp]``, and ``continuation`` is the
end timestamp for the next (older) page, or null.  We therefore walk forward through windows
of exactly 1000 hourly candles (which need no continuation) and follow a continuation
backwards within a window only if the API ever returns one.  Hourly history is available back
to 2021-03-24, so the table holds hourly candles (``resolution`` in the metadata is ``1h``).
"""

from __future__ import annotations

import pandas as pd

from ...core import utc_timestamp
from ..errors import SourceError
from ..http import Http
from ..spec import FetchRequest, Fetched, make_frame, timestamp_ms

URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
START = utc_timestamp("2021-03-24")
HOUR = pd.Timedelta(hours=1)
WINDOW = 1000  # candles per call
#: Safety stop for continuation-following within one window.
MAX_CONTINUATIONS = 50

DVOL_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
RESOLUTION = "1h"


def fetch_dvol(req: FetchRequest) -> Fetched:
    start = START if req.start is None else max(req.start, START)
    newest_complete = req.now.floor("h") - HOUR  # open of the newest candle completed by now
    cursor = start.floor("h")
    candles: list[list] = []
    while cursor <= newest_complete:
        end = min(cursor + (WINDOW - 1) * HOUR, newest_complete)
        candles.extend(_fetch_window(req.http, cursor, end))
        cursor = end + HOUR
    stamps = [int(c[0]) for c in candles]
    data = {column: [c[i + 1] for c in candles] for i, column in enumerate(DVOL_COLUMNS)}
    frame = make_frame(stamps, data, DVOL_COLUMNS, unit="ms")
    return Fetched(frame, "deribit", info={"resolution": RESOLUTION})


def _fetch_window(http: Http, start: pd.Timestamp, end: pd.Timestamp) -> list[list]:
    start_ms, end_ms = timestamp_ms(start), timestamp_ms(end)
    out: list[list] = []
    for _ in range(MAX_CONTINUATIONS):
        payload = http.get_json(
            URL,
            source="deribit",
            params={
                "currency": "BTC",
                "resolution": "3600",
                "start_timestamp": start_ms,
                "end_timestamp": end_ms,
            },
        )
        try:
            result = payload["result"]
            data = result["data"]
        except (KeyError, TypeError) as exc:
            raise SourceError("deribit", f"unexpected payload (no result.data): {str(payload)[:200]}") from exc
        out.extend(data)
        continuation = result.get("continuation")
        if continuation is None or not data or int(continuation) < start_ms or int(continuation) >= end_ms:
            return out
        end_ms = int(continuation)
    raise SourceError("deribit", f"window starting {start} needed more than {MAX_CONTINUATIONS} continuations")
