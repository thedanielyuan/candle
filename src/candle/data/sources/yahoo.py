"""Yahoo Finance chart API: daily closes of six macro/cross-asset series (unofficial, keyless).

Each row is stamped 00:00 UTC of the session date in the exchange's own timezone.  Only
completed sessions are kept: the session in the API's ``currentTradingPeriod`` counts as
complete once its regular close has passed.  Two quirks seen on the live API (2026-12-11):

* Futures (``GC=F``, ``DX-Y.NYB``) carry an extra element stamped at the latest trade time
  while their session runs (and the session's own element may have a null close).  Both map
  to the running session's date and are dropped until it closes; when several elements share
  a date, the last non-null close wins.
* Weekend-dated elements are never real daily sessions for these series and are dropped.

The API rejects default library User-Agents, so requests carry a browser-like one.  It is
unofficial: an update makes exactly one request per symbol, and a failing symbol does not stop
the others (incremental updates keep its cached history; a full fetch requires all six).
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ...core import utc_index, utc_timestamp
from ..errors import SourceError
from ..spec import FetchRequest, Fetched, timestamp_s

log = logging.getLogger("candle.data")

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
HEADERS = {"User-Agent": "Mozilla/5.0"}
START = utc_timestamp("2010-01-01")

#: Table column -> Yahoo symbol.  us10y is the 10-year Treasury yield in percent.
SYMBOLS: dict[str, str] = {
    "spx": "^GSPC",
    "nasdaq": "^IXIC",
    "dxy": "DX-Y.NYB",
    "vix": "^VIX",
    "gold": "GC=F",
    "us10y": "^TNX",
}
MACRO_COLUMNS: tuple[str, ...] = tuple(SYMBOLS)


def fetch_macro(req: FetchRequest) -> Fetched:
    period1 = timestamp_s(START if req.start is None else max(req.start, START))
    period2 = timestamp_s(req.now)
    series: dict[str, pd.Series] = {}
    failures: list[str] = []
    for column, symbol in SYMBOLS.items():
        url = CHART_URL.format(symbol=quote(symbol, safe=""))
        try:
            payload = req.http.get_json(
                url,
                source="yahoo",
                params={"period1": period1, "period2": period2, "interval": "1d"},
                headers=HEADERS,
            )
            series[column] = parse_chart(payload, req.now, symbol)
        except (SourceError, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("yahoo: %s (%s) failed: %s", column, symbol, exc)
            failures.append(f"{column} ({symbol}): {exc}")
    if not series:
        raise SourceError("yahoo", "every symbol failed: " + " | ".join(failures))
    if failures and req.full:
        raise SourceError("yahoo", "a full fetch needs every symbol, but some failed: " + " | ".join(failures))
    frame = pd.concat(series, axis=1, sort=True).reindex(columns=list(MACRO_COLUMNS)).astype("float64")
    frame.index = utc_index(frame.index)
    return Fetched(frame.sort_index(), "yahoo", warnings=[f"symbol failed: {f}" for f in failures])


def parse_chart(payload: Any, now: pd.Timestamp, symbol: str = "") -> pd.Series:
    """Completed daily closes from a chart payload, indexed by session date (00:00 UTC)."""
    chart = payload["chart"]
    if chart.get("error"):
        raise SourceError("yahoo", f"{symbol}: chart error {chart['error']}")
    result = chart["result"][0]
    meta = result["meta"]
    tz = ZoneInfo(meta["exchangeTimezoneName"])
    stamps = result.get("timestamp") or []
    closes = result["indicators"]["quote"][0].get("close") or []
    if len(stamps) != len(closes):
        raise SourceError("yahoo", f"{symbol}: {len(stamps)} timestamps but {len(closes)} closes")

    regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    current_date: date | None = None
    current_end: pd.Timestamp | None = None
    if "start" in regular and "end" in regular:
        current_date = datetime.fromtimestamp(int(regular["start"]), tz).date()
        current_end = utc_timestamp(pd.Timestamp(int(regular["end"]), unit="s"))

    values: dict[date, float] = {}
    for stamp, close in zip(stamps, closes):
        if close is None or not np.isfinite(close):
            continue
        session = datetime.fromtimestamp(int(stamp), tz).date()
        if session.weekday() >= 5:
            continue
        if not _session_complete(session, current_date, current_end, tz, now):
            continue
        values[session] = float(close)

    days = sorted(values)
    index = utc_index([d.isoformat() for d in days])
    return pd.Series([values[d] for d in days], index=index, dtype="float64")


def _session_complete(
    session: date, current_date: date | None, current_end: pd.Timestamp | None, tz: ZoneInfo, now: pd.Timestamp
) -> bool:
    """Whether the session on ``session`` (exchange-local date) has closed by ``now``."""
    if current_date is not None and current_end is not None:
        if session < current_date:
            return True
        if session == current_date:
            return now >= current_end
    # A session after the advertised trading period, or no period at all: be conservative and
    # require the whole local day to be over.
    local_midnight = datetime.combine(session + timedelta(days=1), time(0), tz)
    return now >= utc_timestamp(local_midnight)
