"""Public entry points: :func:`update`, :func:`load`, :func:`load_all`, :func:`status`.

An update fetches each requested source (different sources concurrently, each one's pages
sequentially), validates the rows, merges them into the cached table and writes it
atomically.  One source failing never stops the others and never damages its cached table:
the failure is recorded in that source's :class:`UpdateResult` and metadata instead.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from ..core import ContractError, check_time_index, utc_timestamp
from .catalog import SOURCES
from .errors import DataMissing, SourceError
from .http import Http
from .spec import FetchRequest, SourceSpec
from .store import TableStore
from .validate import find_gaps, iso, merge_tables, validate

log = logging.getLogger("candle.data")

#: Bumped when the layout of the parquet files or their metadata changes incompatibly; a
#: cached table written under another version is refetched in full.
SCHEMA_VERSION = 1

STATUS_COLUMNS = ("required", "rows", "first", "last", "updated_at", "age_hours", "state", "last_error")


@dataclass(frozen=True)
class UpdateResult:
    """Outcome of updating one source.

    ``ok`` is True when the table was (re)written.  ``error`` explains a failure; on success
    it is None, or a warning about a partial fetch (e.g. one Yahoo symbol failed while the
    others were updated).  ``first``/``last``/``rows_total`` describe the cached table after
    the update (the untouched old table if the update failed).
    """

    name: str
    ok: bool
    rows_added: int
    rows_total: int
    first: pd.Timestamp | None
    last: pd.Timestamp | None
    seconds: float
    error: str | None = None


# --------------------------------------------------------------------------------------
# update
# --------------------------------------------------------------------------------------


def update(
    names: str | Iterable[str] | None = None,
    *,
    full: bool = False,
    settings: Settings | None = None,
) -> dict[str, UpdateResult]:
    """Fetch new data for the named sources (default: all) and cache it under ``raw_dir``.

    Incremental by default: each table is refetched from a little before its last stamp.
    ``full=True`` rebuilds every table from the start of its history.  Never raises because a
    source failed; inspect the returned results (or :func:`status`).  Unknown names raise
    ``KeyError`` before anything is fetched.
    """
    with Http() as http:
        return run_update(names, full=full, settings=settings, http=http)


def run_update(
    names: str | Iterable[str] | None = None,
    *,
    full: bool = False,
    settings: Settings | None = None,
    http: Http,
    now: Any = None,
    max_workers: int | None = None,
) -> dict[str, UpdateResult]:
    """:func:`update` with an explicit HTTP client and clock (used by tests).

    Sources run concurrently, one thread each by default (``max_workers`` caps that); every
    source paginates sequentially and requests to one host are paced by ``http``.
    """
    settings = settings or get_settings()
    specs = select_sources(names)
    now = utc_timestamp(now) if now is not None else utc_now()
    log.info("updating %s (%s) at %s", ", ".join(s.name for s in specs), "full" if full else "incremental", iso(now))

    def one(spec: SourceSpec) -> UpdateResult:
        return _update_source(spec, settings=settings, http=http, now=now, full=full)

    workers = max(1, min(max_workers or len(specs), len(specs)))
    if workers == 1:
        results = [one(spec) for spec in specs]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="candle-data") as pool:
            results = list(pool.map(one, specs))
    return {result.name: result for result in results}


def _update_source(spec: SourceSpec, *, settings: Settings, http: Http, now: pd.Timestamp, full: bool) -> UpdateResult:
    started = time.perf_counter()
    store = TableStore(settings.raw_dir, spec.name)
    meta: dict[str, Any] = {}
    old: pd.DataFrame | None = None
    try:
        meta = store.read_meta()
        old = _usable_cache(store, spec, meta)
        start = None if (full or old is None or old.empty) else _resume_from(old, spec)
        request = FetchRequest(http=http, now=now, start=start, source=meta.get("source") if start is not None else None)
        fetched = spec.fetch(request)
        new, dropped = validate(fetched.frame, spec, now)
        if start is None:
            table = new
        else:
            table = merge_tables(old, new[new.index >= start])
        if table.empty:
            raise SourceError(spec.name, "the source returned no complete records")
        check_time_index(table.index, what=f"{spec.name} index")
        if list(table.columns) != list(spec.columns) or any(dt != np.float64 for dt in table.dtypes):
            raise ContractError(f"{spec.name}: merged table lost its schema {list(spec.columns)}")
        rows_added = len(table) if old is None else int((~table.index.isin(old.index)).sum())
        warning = "; ".join(fetched.warnings) or None
        new_meta = _success_meta(spec, table, fetched.source, fetched.info, dropped, rows_added, now, start, warning)
        new_meta["last_full_at"] = iso(now) if start is None else meta.get("last_full_at")
        store.write(table, new_meta)
        seconds = time.perf_counter() - started
        log.info("%s: %d rows (+%d) %s .. %s from %s in %.1fs", spec.name, len(table), rows_added,
                 iso(table.index[0]), iso(table.index[-1]), fetched.source, seconds)
        return UpdateResult(spec.name, True, rows_added, len(table), table.index[0], table.index[-1], seconds, warning)
    except Exception as exc:  # isolation: one broken source must not stop the others
        message = str(exc) if isinstance(exc, SourceError) else f"{type(exc).__name__}: {exc}"
        log.error("%s: update failed; keeping the cached table: %s", spec.name, message,
                  exc_info=not isinstance(exc, SourceError))
        _record_failure(store, spec, meta, now, message)
        has_rows = old is not None and not old.empty
        return UpdateResult(
            spec.name,
            False,
            0,
            0 if old is None else len(old),
            old.index[0] if has_rows else None,
            old.index[-1] if has_rows else None,
            time.perf_counter() - started,
            message,
        )


def _usable_cache(store: TableStore, spec: SourceSpec, meta: dict[str, Any]) -> pd.DataFrame | None:
    """The cached table if it can be extended incrementally, else None (forcing a full fetch)."""
    if not store.exists():
        return None
    try:
        old = store.read()
    except DataMissing as exc:
        log.warning("%s: %s; refetching in full", spec.name, exc)
        return None
    if list(old.columns) != list(spec.columns) or meta.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        log.warning("%s: cached table has an outdated layout; refetching in full", spec.name)
        return None
    return old


def _resume_from(old: pd.DataFrame, spec: SourceSpec) -> pd.Timestamp | None:
    """Where an incremental fetch starts: a little before the newest cached record."""
    if spec.resume_per_column:
        lasts = [old[column].last_valid_index() for column in old.columns]
        if any(last is None for last in lasts):
            return None
        anchor = min(lasts)
    else:
        anchor = old.index[-1]
    return utc_timestamp(anchor - spec.overlap)


def _success_meta(
    spec: SourceSpec,
    table: pd.DataFrame,
    source: str,
    info: dict[str, Any],
    dropped: dict[str, int],
    rows_added: int,
    now: pd.Timestamp,
    start: pd.Timestamp | None,
    warning: str | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": spec.name,
        "schema_version": SCHEMA_VERSION,
        "description": spec.description,
        "source": source,
        "columns": list(spec.columns),
        "fetched_at": iso(now),
        "last_attempt_at": iso(now),
        "mode": "full" if start is None else "incremental",
        "fetched_from": iso(start),
        "rows": int(len(table)),
        "first": iso(table.index[0]),
        "last": iso(table.index[-1]),
        "rows_added": int(rows_added),
        "dropped_rows": dropped,
        "gaps": find_gaps(table.index, spec.grid),
        "last_error": warning,
    }
    if "volume" in table.columns:
        meta["zero_volume_rows"] = int((table["volume"] == 0).sum())
    meta.update(info)
    return meta


def _record_failure(store: TableStore, spec: SourceSpec, meta: dict[str, Any], now: pd.Timestamp, message: str) -> None:
    failed = dict(meta) if meta else {"name": spec.name, "schema_version": SCHEMA_VERSION, "description": spec.description}
    failed["last_attempt_at"] = iso(now)
    failed["last_error"] = message
    try:
        store.write_meta(failed)
    except OSError as exc:
        log.error("%s: could not record the failure in %s: %s", spec.name, store.meta_path, exc)


# --------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------


def load(name: str, settings: Settings | None = None) -> pd.DataFrame:
    """The cached raw table ``name``; raises :class:`DataMissing` if it was never fetched."""
    spec = get_source(name)
    settings = settings or get_settings()
    frame = TableStore(settings.raw_dir, spec.name).read()
    if list(frame.columns) != list(spec.columns):
        raise DataMissing(f"raw table {name!r} has outdated columns; run candle.data.update(full=True)")
    return frame


def load_meta(name: str, settings: Settings | None = None) -> dict[str, Any]:
    """The metadata sidecar of table ``name`` (``{}`` if it was never fetched).

    Notable keys: ``source`` (which upstream built the table), ``resolution`` (``dvol``),
    ``gaps``, ``dropped_rows``, ``zero_volume_rows``, ``fetched_at``, ``last_error``.
    """
    spec = get_source(name)
    settings = settings or get_settings()
    return TableStore(settings.raw_dir, spec.name).read_meta()


def load_all(settings: Settings | None = None) -> dict[str, pd.DataFrame]:
    """Every cached table; raises :class:`DataMissing` if a REQUIRED table is absent."""
    tables: dict[str, pd.DataFrame] = {}
    for spec in SOURCES.values():
        try:
            tables[spec.name] = load(spec.name, settings)
        except DataMissing:
            if spec.required:
                raise
            log.debug("%s: not cached; skipped by load_all", spec.name)
    return tables


def status(settings: Settings | None = None, *, now: Any = None) -> pd.DataFrame:
    """One row per source: ``required, rows, first, last, updated_at, age_hours, state, last_error``.

    ``age_hours`` is the age of the newest record's native stamp; ``state`` is ``missing``
    (never fetched or unreadable), ``stale`` (older than the source's limit, see
    :mod:`candle.data.catalog`) or ``ok``.
    """
    settings = settings or get_settings()
    now = utc_timestamp(now) if now is not None else utc_now()
    records = []
    for spec in SOURCES.values():
        store = TableStore(settings.raw_dir, spec.name)
        meta = store.read_meta()
        error = meta.get("last_error")
        rows, first, last = 0, pd.NaT, pd.NaT
        try:
            frame = store.read()
        except DataMissing as exc:
            frame = None
            if store.exists():
                error = str(exc)
        if frame is not None and not frame.empty:
            rows, first, last = len(frame), frame.index[0], frame.index[-1]
        age = (now - last) / pd.Timedelta(hours=1) if rows else np.nan
        if not rows:
            state = "missing"
        elif age > spec.stale_after / pd.Timedelta(hours=1):
            state = "stale"
        else:
            state = "ok"
        updated = meta.get("fetched_at")
        records.append(
            {
                "name": spec.name,
                "required": spec.required,
                "rows": rows,
                "first": first,
                "last": last,
                "updated_at": utc_timestamp(updated) if updated else pd.NaT,
                "age_hours": round(float(age), 2) if rows else np.nan,
                "state": state,
                "last_error": error,
            }
        )
    return pd.DataFrame.from_records(records, index="name", columns=["name", *STATUS_COLUMNS])


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def get_source(name: str) -> SourceSpec:
    try:
        return SOURCES[name]
    except KeyError:
        raise KeyError(f"unknown data source {name!r}; known sources: {', '.join(SOURCES)}") from None


def select_sources(names: str | Iterable[str] | None) -> list[SourceSpec]:
    """Specs for ``names`` (None: all), in catalog order; unknown names raise ``KeyError``."""
    if names is None:
        return list(SOURCES.values())
    wanted = {names} if isinstance(names, str) else set(names)
    for name in wanted:
        get_source(name)
    return [spec for spec in SOURCES.values() if spec.name in wanted]


def utc_now() -> pd.Timestamp:
    return utc_timestamp(pd.Timestamp.now(tz="UTC"))
