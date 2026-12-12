"""When each raw record becomes knowable, and the one as-of join every feature goes through.

This module is the single home of the "available at" rules.  Each raw table keeps its
source's native stamp (see the raw-table contract); a record stamped ``s`` becomes knowable
at ``s + delay`` for its source.  Every value attached to a bar labelled ``t`` comes from
records with availability ``<= t``:

* :func:`prepare_raw` validates the raw tables and, when building "as if now were ``end``",
  drops every record not yet available at ``end``.
* :func:`asof_join` attaches per-record (native-frequency) feature values to the bar grid
  with a backward as-of join on availability time, and blanks values older than the
  source's staleness cap, so a dead source shows up as missing data rather than as a
  silently frozen value.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from candle.core import ContractError, check_time_index, utc_timestamp

log = logging.getLogger("candle.features")

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class SourceRule:
    """Schema and availability rule of one raw table.

    ``delay``
        A record stamped ``s`` is knowable at ``s + delay``.
    ``daily_delay``
        If set, used instead of ``delay`` when the table holds daily records (median
        spacing of at least 12 hours).  Only ``dvol`` needs this: it may hold hourly or
        daily candles.
    ``max_age``
        Staleness cap.  At time ``t`` a value is used only if the record it comes from
        became available no more than ``max_age`` before ``t``; ``None`` means no cap.
    ``column_delays``
        Columns that become knowable later than the rest of their record (``macro``: the
        futures ``gold`` and ``dxy`` settle after midnight UTC).  Never shorter than
        ``delay``.
    """

    name: str
    columns: tuple[str, ...]
    stamp: str
    delay: pd.Timedelta
    max_age: pd.Timedelta | None
    daily_delay: pd.Timedelta | None = None
    required_columns: tuple[str, ...] = ()
    column_delays: tuple[tuple[str, pd.Timedelta], ...] = ()

    def __post_init__(self) -> None:
        for col, delay in self.column_delays:
            if col not in self.columns or delay < self.delay:
                raise ValueError(f"{self.name}: invalid column delay {col}={delay}")

    @property
    def knowable(self) -> str:
        """The rule in words, for the feature catalogue."""
        text = f"{self.stamp} + {_fmt(self.delay)}"
        if self.daily_delay is not None:
            text += f" ({self.stamp} + {_fmt(self.daily_delay)} for daily candles)"
        for col, delay in self.column_delays:
            text += f" ({col}: {self.stamp} + {_fmt(delay)})"
        if self.max_age is not None:
            text += f"; NaN once the newest usable record is older than {_fmt(self.max_age)}"
        return text


def _fmt(delta: pd.Timedelta) -> str:
    if delta % DAY == pd.Timedelta(0):
        days = delta // DAY
        return f"{days} day" + ("s" if days != 1 else "")
    if delta % HOUR == pd.Timedelta(0):
        return f"{delta // HOUR}h"
    return f"{int(delta / pd.Timedelta(minutes=1))}min"


#: The raw tables and when their records become knowable (see the raw-table contract).
SOURCES: dict[str, SourceRule] = {
    rule.name: rule
    for rule in (
        SourceRule(
            "btc_1h",
            ("open", "high", "low", "close", "volume", "quote_volume", "trades",
             "taker_buy_volume", "taker_buy_quote_volume"),
            "open", HOUR, None,
            required_columns=("open", "high", "low", "close", "volume"),
        ),
        SourceRule(
            "btc_1d_bitstamp", ("open", "high", "low", "close", "volume"), "open", DAY, None,
            required_columns=("open", "high", "low", "close"),
        ),
        SourceRule(
            "onchain",
            ("AdrActCnt", "AdrBalCnt", "BlkCnt", "CapMVRVCur", "CapMrktCurUSD", "FeeTotNtv",
             "FlowInExNtv", "FlowInExUSD", "FlowOutExNtv", "FlowOutExUSD", "HashRate", "IssTotNtv",
             "IssTotUSD", "PriceUSD", "SplyCur", "SplyExNtv", "SplyExUSD", "TxCnt", "TxTfrCnt",
             "volume_reported_spot_usd_1d"),
            "day", 2 * DAY, 10 * DAY,
        ),
        SourceRule("funding", ("funding_rate",), "funding time", pd.Timedelta(minutes=1), 3 * DAY),
        SourceRule("dvol", ("open", "high", "low", "close"), "open", HOUR, 3 * DAY, daily_delay=DAY),
        SourceRule("fng", ("value",), "day", HOUR, 5 * DAY),
        SourceRule("macro", ("spx", "nasdaq", "dxy", "vix", "gold", "us10y"), "session date",
                   22 * HOUR, 7 * DAY, column_delays=(("dxy", 30 * HOUR), ("gold", 30 * HOUR))),
        SourceRule("stablecoins", ("total_usd",), "day", DAY, 10 * DAY),
        SourceRule("wiki", ("views",), "day", 2 * DAY, 10 * DAY),
    )
}

#: Tables whose prices must be finite and positive (rows violating it are dropped).
_PRICE_TABLES = ("btc_1h", "btc_1d_bitstamp")


def is_daily(index: pd.DatetimeIndex) -> bool:
    """True if records are (at least) daily apart.

    With fewer than two records the spacing is unknown and the answer is True, which
    selects the later, conservative availability.
    """
    if len(index) < 2:
        return True
    return bool(np.median(np.diff(index.asi8)) >= (12 * HOUR).value)


def delay_of(name: str, index: pd.DatetimeIndex, column: str | None = None) -> pd.Timedelta:
    """Stamp-to-availability delay for raw table ``name`` (for one ``column`` if given)."""
    rule = SOURCES[name]
    column_delays = dict(rule.column_delays)
    if column in column_delays:
        return column_delays[column]
    if rule.daily_delay is not None and is_daily(index):
        return rule.daily_delay
    return rule.delay


def available_at(name: str, index: pd.DatetimeIndex, column: str | None = None) -> pd.DatetimeIndex:
    """When the records of raw table ``name`` (native stamps ``index``) become knowable.

    Without ``column`` this is when a record first carries any value; with ``column``,
    when that column's value does (later for the columns in ``SourceRule.column_delays``).
    """
    return index + delay_of(name, index, column)


def prepare_raw(raw: Mapping[str, pd.DataFrame], end: Any = None) -> dict[str, pd.DataFrame]:
    """Validate the raw tables and keep only what is knowable at ``end``.

    Returns float64 copies of the known tables that have at least one usable record, with
    every schema column present (a column the source no longer provides becomes NaN, with
    a warning).  Unknown tables are ignored.  ``btc_1h`` is required.

    Raises :class:`ContractError` if ``btc_1h`` is missing or a table violates the raw-table
    contract (index, required columns).
    """
    end_ts = None if end is None else utc_timestamp(end)
    if "btc_1h" not in raw or raw["btc_1h"] is None:
        raise ContractError("raw table 'btc_1h' is required but missing")
    unknown = sorted(set(raw) - set(SOURCES))
    if unknown:
        log.debug("ignoring unknown raw tables %s", unknown)

    out: dict[str, pd.DataFrame] = {}
    for name, rule in SOURCES.items():
        frame = raw.get(name)
        if frame is None:
            continue
        if not isinstance(frame, pd.DataFrame):
            raise ContractError(f"raw table {name!r}: expected a DataFrame, got {type(frame).__name__}")
        check_time_index(frame.index, what=f"raw table {name!r} index")
        missing = [c for c in rule.required_columns if c not in frame.columns]
        if missing:
            raise ContractError(f"raw table {name!r} is missing required columns {missing}")
        absent = [c for c in rule.columns if c not in frame.columns]
        if absent:
            log.warning("raw table %r lacks columns %s; their features will be NaN", name, absent)
        table = pd.DataFrame(
            {c: frame[c].to_numpy(dtype="float64") if c in frame.columns else np.nan for c in rule.columns},
            index=frame.index,
        )
        if name in _PRICE_TABLES:
            prices = table[["open", "high", "low", "close"]].to_numpy()
            ok = (np.isfinite(prices) & (prices > 0)).all(axis=1)
            if not ok.all():
                log.warning("raw table %r: dropping %d rows with non-positive or non-finite prices",
                            name, int((~ok).sum()))
                table = table[ok]
        if end_ts is not None:
            table = table[table.index < end_ts]  # delays are positive: nothing later can be knowable
            table = table[available_at(name, table.index) <= end_ts]
            for col, _ in rule.column_delays:  # values that arrive after the rest of their record
                table.loc[available_at(name, table.index, col) > end_ts, col] = np.nan
        if len(table):
            out[name] = table
        elif name == "btc_1h":
            raise ContractError("raw table 'btc_1h' has no usable record" + ("" if end_ts is None else f" by {end_ts}"))
    return out


def asof_join(
    native: pd.DataFrame, source: str, index: pd.DatetimeIndex, inputs: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Attach native-frequency feature values to ``index`` by availability time.

    ``native`` holds one row per record of raw table ``source`` (same native stamps), one
    column per feature.  For every time ``t`` in ``index`` and every column, the result is
    the value of the newest record with a finite value whose availability is ``<= t`` (a
    backward as-of join), or NaN if that record became available more than the source's
    staleness cap before ``t`` or no such record exists.  ``inputs`` maps a feature to the
    raw column it is computed from, for sources whose columns become knowable at
    different times (``SourceRule.column_delays``).
    """
    inputs = inputs or {}
    t = index.asi8
    cap = SOURCES[source].max_age
    out = {}
    for col in native.columns:
        avail = available_at(source, native.index, inputs.get(col)).asi8
        values = native[col].to_numpy(dtype=float)
        ok = np.isfinite(values)
        a, v = avail[ok], values[ok]
        pos = np.searchsorted(a, t, side="right") - 1  # newest record with availability <= t
        hit = pos >= 0
        if cap is not None and len(a):
            hit &= t - a[np.maximum(pos, 0)] <= cap.value
        joined = np.full(len(t), np.nan)
        joined[hit] = v[pos[hit]]
        out[col] = joined
    return pd.DataFrame(out, index=index, columns=native.columns)


def freshness(tables: Mapping[str, pd.DataFrame], at: pd.Timestamp) -> dict[str, pd.Timestamp | None]:
    """Per table, when the newest record knowable at ``at`` became available (None if none).

    ``at - freshness[name]`` is how old that source's information is at time ``at``.
    """
    out: dict[str, pd.Timestamp | None] = {}
    for name, frame in tables.items():
        avail = available_at(name, frame.index)
        known = avail[avail <= at]
        out[name] = known[-1] if len(known) else None
    return out
