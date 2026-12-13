"""Offline BTCUSDT USD-M futures depth from Binance daily bookDepth files."""

from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
import pandas as pd

from candle.core import check_time_index, utc_index

_COLUMNS = ("depth_imbalance_1pct", "depth_imbalance_5pct", "depth_total_1pct_btc")
# The archive covers a whole UTC day. Admit it at noon the following day only.
_RELEASE = pd.Timedelta(hours=36)


def archive_day(day: str, payload: bytes, checksum: str, available_at: pd.Timestamp) -> pd.DataFrame:
    """Validate one daily ZIP and return one row indexed by UTC day start.

    Pass the full .CHECKSUM text and the later of the two object modification
    times (or a later recorded receipt time). Never use an exchange tick time.
    """
    start = pd.to_datetime(day, format="%Y-%m-%d", utc=True)
    name = f"BTCUSDT-bookDepth-{day}.zip"
    if checksum.split() != [hashlib.sha256(payload).hexdigest(), name]:
        raise ValueError(f"Invalid SHA256 or archive name for {day}")
    if pd.isna(available_at) or available_at.tzinfo is None or available_at < start + pd.Timedelta("1D"):
        raise ValueError("Expected an aware availability timestamp after the covered day")
    data = pd.read_csv(BytesIO(payload), compression="zip", usecols=["timestamp", "percentage", "depth"])
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True)
    if not data.timestamp.dt.normalize().eq(start).all():
        raise ValueError("Snapshots outside the archive day")
    # Pivot deliberately rejects duplicate levels at a snapshot.
    book = data.pivot(index="timestamp", columns="percentage", values="depth")
    book = book.reindex(columns=[-1, 1, -5, 5]).astype(float)
    valid = (np.isfinite(book) & (book > 0)).all(axis=1)
    book = book[valid & (book[-5] >= book[-1]) & (book[5] >= book[1])]
    values = pd.DataFrame(index=book.index)
    for width, name in zip((1, 5), _COLUMNS[:2], strict=True):
        bids, asks = book[-width], book[width]
        values[name] = (bids - asks) / (bids + asks)
    values[_COLUMNS[2]] = book[-1] + book[1]

    # Weight hours equally even if the cadence varies. Fail closed on thin hours.
    hourly = values.groupby(values.index.floor("h"))
    if hourly.ngroups != 24 or hourly.size().min() < 60:
        raise ValueError(f"Insufficient paired depth snapshots for {day}")
    summary = hourly.median().median().to_frame().T
    summary.index = utc_index([start])
    summary["available_s"] = available_at.ceil("s").timestamp()
    return summary


def features(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Use only the scheduled day's vetted summary. Never bridge missing releases."""
    check_time_index(index.as_unit("ns"))
    table = raw.get("book_depth")
    if table is None or table.empty or not {*_COLUMNS, "available_s"}.issubset(table):
        return pd.DataFrame(index=index, columns=_COLUMNS, dtype=float)

    check_time_index(table.index.as_unit("ns"), what="book_depth index")
    if not table.index.equals(table.index.normalize()):
        raise ValueError("book_depth index must be UTC day starts")
    released = pd.to_datetime(table.available_s, unit="s", utc=True, errors="coerce")
    timely = released.between(table.index + pd.Timedelta("1D"), table.index + _RELEASE)
    values = table.loc[:, _COLUMNS].astype(float)
    valid = np.isfinite(values).all(axis=1) & (values.iloc[:, :2].abs() < 1).all(axis=1)
    valid &= values[_COLUMNS[2]] > 0
    days = (index - _RELEASE).normalize()
    return values.loc[timely & valid].reindex(days).set_axis(index)
