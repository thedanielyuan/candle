"""What a source is: its table schema, how to fetch it, and how to judge its rows.

A source's ``fetch`` function receives a :class:`FetchRequest` and returns a :class:`Fetched`
holding a frame with the table's exact columns, indexed by the source's native stamp.
Everything generic (validation, merging, storage, staleness) is driven by the
:class:`SourceSpec`, so a fetcher only has to speak its API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import utc_index
from .http import Http


@dataclass(frozen=True)
class FetchRequest:
    """What an update asks of a fetcher.

    ``start``
        Earliest stamp wanted; ``None`` means "from the start of the source's history"
        (a full fetch).
    ``now``
        The update's clock (UTC).  Fetchers must return only records completed by ``now``.
    ``source``
        On an incremental update, the upstream that produced the cached table (recorded in
        its metadata), so a table is never extended from a different exchange.
    """

    http: Http
    now: pd.Timestamp
    start: pd.Timestamp | None = None
    source: str | None = None

    @property
    def full(self) -> bool:
        return self.start is None


@dataclass
class Fetched:
    """A fetcher's result: the rows, which upstream served them, and notes for the metadata.

    ``info`` is merged into the table's metadata (e.g. ``{"resolution": "1h"}``); ``warnings``
    describe a partial success (e.g. one of six macro symbols failed) and are reported in the
    update result and the metadata's ``last_error``.
    """

    frame: pd.DataFrame
    source: str
    info: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Rules:
    """Row-level sanity checks applied before a table is written.

    Rows failing ``required``/``positive``/``nonnegative``/``bounds``/``ohlc`` are dropped
    (and counted); cells listed in ``positive_cells`` are blanked to NaN instead, for wide
    tables where one bad cell should not cost the rest of the row.
    """

    required: tuple[str, ...] = ()
    positive: tuple[str, ...] = ()
    nonnegative: tuple[str, ...] = ()
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    ohlc: bool = False
    positive_cells: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceSpec:
    """Everything the update machinery needs to know about one raw table.

    ``record_span``
        A record stamped ``t`` is complete at ``t + record_span`` (1 h for an hourly bar
        stamped at its open, 0 for an event stamped when it happened).  Records not yet
        complete at the update's ``now`` are dropped.
    ``overlap``
        How far before the cached table's last stamp an incremental update starts, so
        revised recent records are picked up.
    ``stale_after``
        :func:`candle.data.status` calls the table stale when its newest stamp is older.
    ``grid``
        The regular spacing of the native stamps, used to report gaps (None: irregular).
    ``resume_per_column``
        Start incremental updates before the last *valid value of every column*, not just
        the last row, so one column that fell behind (a failed symbol) is backfilled.
    """

    name: str
    required: bool
    description: str
    columns: tuple[str, ...]
    fetch: Callable[[FetchRequest], Fetched]
    record_span: pd.Timedelta
    overlap: pd.Timedelta
    stale_after: pd.Timedelta
    grid: pd.Timedelta | None
    rules: Rules = field(default_factory=Rules)
    resume_per_column: bool = False


# --------------------------------------------------------------------------------------
# Helpers shared by the fetchers
# --------------------------------------------------------------------------------------


def to_float(value: Any) -> float:
    """A JSON number or numeric string as float; None, "" and unparsable values become NaN."""
    if value is None or value == "":
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def make_frame(
    stamps: Sequence[Any] | pd.DatetimeIndex,
    data: Mapping[str, Iterable[Any]],
    columns: Sequence[str],
    *,
    unit: str | None = None,
) -> pd.DataFrame:
    """A float64 frame with the canonical time index and exactly ``columns``.

    Columns absent from ``data`` are filled with NaN (e.g. fields an exchange does not
    publish).  Values go through :func:`to_float`.
    """
    index = utc_index(list(stamps) if not isinstance(stamps, pd.DatetimeIndex) else stamps, unit=unit)
    out = {}
    for column in columns:
        if column in data:
            values = [to_float(v) for v in data[column]]
            if len(values) != len(index):
                raise ValueError(f"column {column!r} has {len(values)} values for {len(index)} stamps")
            out[column] = np.asarray(values, dtype="float64")
        else:
            out[column] = np.full(len(index), np.nan)
    return pd.DataFrame(out, index=index, columns=list(columns))


def empty_frame(columns: Sequence[str]) -> pd.DataFrame:
    """A table with no rows but the right index type and columns."""
    return make_frame([], {}, columns)


def ms_to_timestamp(value: Any) -> pd.Timestamp:
    """Epoch milliseconds to a canonical UTC timestamp."""
    return utc_index([int(value)], unit="ms")[0]


def timestamp_ms(ts: pd.Timestamp) -> int:
    """A UTC timestamp as epoch milliseconds."""
    return int(pd.Timestamp(ts).value // 1_000_000)


def timestamp_s(ts: pd.Timestamp) -> int:
    """A UTC timestamp as epoch seconds."""
    return int(pd.Timestamp(ts).value // 1_000_000_000)
