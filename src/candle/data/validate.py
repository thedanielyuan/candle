"""Validation, merging and gap detection for raw tables.

Every frame a fetcher returns passes through :func:`validate` before it can be written:
canonical index, exact float64 columns, no duplicate stamps, no records still in progress,
and no plainly broken rows.  Broken rows are dropped and counted rather than failing the
update, because one bad candle from an exchange should not block a day's data.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from ..core import ContractError, check_time_index, utc_index
from .spec import SourceSpec

log = logging.getLogger("candle.data")

#: Drop reasons that are routine (not a sign of bad data) and therefore not warned about.
ROUTINE_DROPS = frozenset({"duplicate_stamp", "in_progress"})

#: At most this many gaps are listed individually in a table's metadata.
MAX_LISTED_GAPS = 100


def validate(frame: pd.DataFrame, spec: SourceSpec, now: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the cleaned table and the number of rows (or cells) dropped per reason.

    Raises :class:`ContractError` if the columns are not exactly ``spec.columns``: that is a
    fetcher bug, not bad data.
    """
    expected = list(spec.columns)
    if list(frame.columns) != expected:
        missing = [c for c in expected if c not in frame.columns]
        extra = [c for c in frame.columns if c not in expected]
        if missing or extra:
            raise ContractError(f"{spec.name}: columns mismatch (missing {missing}, unexpected {extra})")
        frame = frame[expected]

    dropped: Counter[str] = Counter()
    values = frame.to_numpy(dtype="float64", copy=True)
    values[~np.isfinite(values)] = np.nan  # infinities are never legitimate here
    out = pd.DataFrame(values, index=utc_index(frame.index), columns=expected)

    out = out.sort_index(kind="stable")
    duplicated = out.index.duplicated(keep="last")
    if duplicated.any():
        dropped["duplicate_stamp"] += int(duplicated.sum())
        out = out[~duplicated]

    in_progress = np.asarray(out.index + spec.record_span > now)
    if in_progress.any():
        dropped["in_progress"] += int(in_progress.sum())
        out = out[~in_progress]

    rules = spec.rules
    for column in rules.positive_cells:
        bad = (out[column] <= 0).to_numpy()
        if bad.any():
            dropped["nonpositive_cells"] += int(bad.sum())
            out.loc[bad, column] = np.nan

    keep = np.ones(len(out), dtype=bool)
    for reason, bad in _row_failures(out, spec):
        newly = bad & keep
        if newly.any():
            dropped[reason] += int(newly.sum())
            keep &= ~bad
    out = out[keep]

    empty = out.isna().all(axis=1).to_numpy()
    if empty.any():
        dropped["empty_row"] += int(empty.sum())
        out = out[~empty]

    broken = {k: v for k, v in dropped.items() if k not in ROUTINE_DROPS}
    if broken:
        rows = sum(v for k, v in broken.items() if k != "nonpositive_cells")
        log.warning("%s: dropped %d broken rows / blanked cells %s", spec.name, rows, dict(broken))

    check_time_index(out.index, what=f"{spec.name} index")
    return out, dict(dropped)


def _row_failures(frame: pd.DataFrame, spec: SourceSpec) -> list[tuple[str, np.ndarray]]:
    """(reason, mask of failing rows) for each row-level rule, in reporting priority."""
    rules = spec.rules
    checks: list[tuple[str, np.ndarray]] = []
    if rules.required:
        checks.append(("missing_value", frame[list(rules.required)].isna().any(axis=1).to_numpy()))
    if rules.positive:
        checks.append(("nonpositive_value", (frame[list(rules.positive)] <= 0).any(axis=1).to_numpy()))
    if rules.nonnegative:
        checks.append(("negative_value", (frame[list(rules.nonnegative)] < 0).any(axis=1).to_numpy()))
    if rules.bounds:
        outside = np.zeros(len(frame), dtype=bool)
        for column, (lo, hi) in rules.bounds.items():
            col = frame[column]
            outside |= ((col < lo) | (col > hi)).to_numpy()
        checks.append(("out_of_range", outside))
    if rules.ohlc:
        o, h, lo, c = (frame[k].to_numpy() for k in ("open", "high", "low", "close"))
        with np.errstate(invalid="ignore"):
            consistent = (h >= np.maximum(o, c)) & (lo <= np.minimum(o, c)) & (h >= lo)
        checks.append(("inconsistent_ohlc", ~consistent))
    return checks


def merge_tables(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Combine a cached table with freshly fetched rows; new values win.

    The merge is cell by cell: a new non-NaN value replaces the cached one (picking up
    revisions and values published late), while a NaN in the new rows never erases a cached
    value (so one failed column in a wide table does not wipe its history).
    """
    if old is None or old.empty:
        return new
    if new.empty:
        return old
    merged = new.combine_first(old)[list(old.columns)]
    merged.index = utc_index(merged.index)
    return merged.astype("float64")


def find_gaps(index: pd.DatetimeIndex, grid: pd.Timedelta | None) -> dict[str, Any] | None:
    """Describe holes in a regular grid of stamps (never filled; reported in metadata).

    Returns ``None`` for irregular tables, else the number of gaps, the number of missing
    stamps, the number of steps that are not a multiple of the grid, and the largest gaps
    (up to :data:`MAX_LISTED_GAPS`, in time order).
    """
    if grid is None:
        return None
    step = int(grid.value)
    if len(index) < 2:
        return {"grid": _fmt_td(grid), "count": 0, "missing": 0, "off_grid": 0, "largest": []}
    stamps = index.asi8
    steps = np.diff(stamps)
    at = np.nonzero(steps > step)[0]
    missing = (steps[at] + step - 1) // step - 1
    largest = sorted(np.argsort(-missing, kind="stable")[:MAX_LISTED_GAPS])
    return {
        "grid": _fmt_td(grid),
        "count": int(len(at)),
        "missing": int(missing.sum()),
        "off_grid": int((steps % step != 0).sum()),
        "largest": [
            {"after": iso(index[at[i]]), "before": iso(index[at[i] + 1]), "missing": int(missing[i])}
            for i in largest
        ],
    }


def iso(ts: pd.Timestamp | None) -> str | None:
    """A UTC timestamp as an ISO-8601 string with a ``Z`` suffix (None stays None)."""
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_td(td: pd.Timedelta) -> str:
    seconds = int(td.total_seconds())
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    return f"{seconds}s"
