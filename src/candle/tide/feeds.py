"""Keyless hourly Binance spot bars for Tide's fixed non-BTC basket.

The public monthly archives and the spot REST API publish the same 12 kline
fields. Archive timestamps switched from ms to µs in January 2025. The cache
is one atomic snapshot for all eight symbols. Its rows, like BTC's, are
labelled by UTC *open*. An outage is a hole, never a synthetic flat candle.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from candle.core import check_time_index, utc_index, utc_timestamp
from candle.data import SourceError
from candle.data.http import Http
from candle.data.sources.binance import BTC_1H_COLUMNS, HOUR, KLINE_LIMIT, KLINES_PATH, SPOT_HOSTS
from candle.data.spec import timestamp_ms
from candle.data.store import _atomic_write

SYMBOLS = ("ETH", "BNB", "XRP", "ADA", "SOL", "DOGE", "LTC", "LINK")
START = utc_timestamp("2020-10-01")
_ARCHIVE = "https://data.binance.vision/data/spot/monthly/klines"
_FILE = Path("tide") / "binance-spot-1h.parquet"
_COLUMNS = list(BTC_1H_COLUMNS)
_SOURCE = "Tide Binance spot"
log = logging.getLogger(__name__)


def _validate(frame: pd.DataFrame, symbol: str) -> None:
    check_time_index(frame.index, what=symbol)
    if frame.empty or list(frame.columns) != _COLUMNS or not (frame.dtypes == "float64").all():
        raise ValueError(f"{symbol} invalid or empty bar table")
    if (frame.index.asi8 % HOUR.value).any():
        raise ValueError(f"{symbol} off-grid timestamp")
    values = frame.to_numpy()
    o, h, low, c, vol, quote, trades, buy, buy_quote = values.T
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4:] < 0).any() or (h < np.maximum(o, c)).any()
            or (low > np.minimum(o, c)).any() or (buy > vol).any()
            or (buy_quote > quote).any() or (trades % 1 != 0).any()):
        raise ValueError(f"{symbol} invalid price, volume or trade count")


def _parse(rows: list, symbol: str, *, unit: str) -> pd.DataFrame:
    try:
        if not isinstance(rows, list) or not rows or any(not isinstance(r, list) or len(r) != 12 for r in rows):
            raise ValueError("missing or malformed kline rows")
        opens = np.array([int(r[0]) for r in rows], dtype=np.int64)
        closes = np.array([int(r[6]) for r in rows], dtype=np.int64)
        duration = closes - opens + 1
        hour = 3_600_000 if unit == "ms" else 3_600_000_000
        if (duration <= 0).any() or (duration > hour).any():
            raise ValueError("wrong kline duration")
        frame = pd.DataFrame(
            [r[1:6] + r[7:11] for r in rows], index=utc_index(opens, unit=unit),
            columns=_COLUMNS, dtype="float64",
        )
        # Some maintenance outages have an early close, e.g. 2023-03-24
        # 12:39 UTC. Drop that partial hour along with the missing ones.
        frame = frame.loc[duration == hour]
        _validate(frame, symbol)
        return frame
    except (TypeError, ValueError, OverflowError) as exc:
        raise SourceError(_SOURCE, f"{symbol} malformed klines: {exc}") from exc


def _month(http: Http, symbol: str, start: pd.Timestamp) -> pd.DataFrame:
    name = f"{symbol}USDT-1h-{start:%Y-%m}"
    url = f"{_ARCHIVE}/{symbol}USDT/1h/{name}.zip"
    data = http.get(url, source=_SOURCE).content
    checksum = http.get(url + ".CHECKSUM", source=_SOURCE).text.split()
    if not checksum or checksum[0] != hashlib.sha256(data).hexdigest():
        raise SourceError(_SOURCE, f"{name} failed SHA-256 verification")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo(name + ".csv")
            if info.file_size > 1_000_000:
                raise ValueError("oversize hourly file")
            rows = list(csv.reader(io.StringIO(archive.read(info).decode("ascii"))))
    except (zipfile.BadZipFile, KeyError, ValueError, csv.Error, RuntimeError) as exc:
        raise SourceError(_SOURCE, f"unreadable archive {name}: {exc}") from exc
    frame = _parse(rows, symbol, unit="us" if start.year >= 2025 else "ms")
    if frame.index[0] < start or frame.index[-1] >= start + pd.offsets.MonthBegin():
        raise SourceError(_SOURCE, f"{name} contains rows outside its month")
    return frame


def _rest(http: Http, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch the half-open range [start, end). Both endpoints are hour boundaries."""
    pages = []
    hosts = list(SPOT_HOSTS)
    while start < end:
        params = {
            "symbol": symbol + "USDT", "interval": "1h", "limit": KLINE_LIMIT,
            "startTime": timestamp_ms(start), "endTime": timestamp_ms(end) - 1,
        }
        for host in list(hosts):
            try:
                rows = http.get_json(host + KLINES_PATH, source=_SOURCE, params=params)
                page = _parse(rows, symbol, unit="ms")
                if page.index[0] < start or page.index[-1] >= end:
                    raise SourceError(_SOURCE, f"{symbol} returned bars outside requested interval")
            except SourceError as exc:
                if host == hosts[-1] or exc.status in (418, 429):
                    raise
                hosts.remove(host)
                continue
            break
        pages.append(page)
        start = page.index[-1] + HOUR
    return pd.concat(pages)


def _extend(http: Http, symbol: str, old: pd.DataFrame | None, end: pd.Timestamp) -> pd.DataFrame:
    chunks = []
    if old is None:
        start = START
        while start + pd.offsets.MonthBegin() <= end:
            try:
                chunks.append(_month(http, symbol, start))
            except SourceError as exc:
                if exc.status in (418, 429):
                    raise  # Do not route an exchange throttle to another host.
                # New monthly archives may not have been published yet.
                log.info("%s, fetching remaining bars via REST", exc)
                break
            start += pd.offsets.MonthBegin()
    else:
        start = max(START, old.index[-1] - 3 * HOUR)
    if start < end:
        chunks.append(_rest(http, symbol, start, end))
    new = pd.concat(chunks)
    if old is not None:
        new = pd.concat([old.loc[~old.index.isin(new.index)], new]).sort_index()
    _validate(new, symbol)
    if new.index[0] != START or new.index[-1] != end - HOUR:
        raise SourceError(_SOURCE, f"{symbol} incomplete market history through {end}")
    return new


def _digest(frame: pd.DataFrame) -> str:
    sha = hashlib.sha256(frame.index.asi8.astype("<i8", copy=False).tobytes())
    sha.update(frame.to_numpy(dtype="<f8").tobytes())
    return sha.hexdigest()


def load_market(root: Path) -> dict[str, pd.DataFrame]:
    """Read and verify the complete basket snapshot under settings.raw_dir."""
    path = Path(root) / _FILE
    try:
        panel = pd.read_parquet(path)
        if set(panel.index.get_level_values("symbol")) != set(SYMBOLS):
            raise ValueError("wrong basket constituents")
        result = {}
        for symbol in SYMBOLS:
            frame = panel.xs(symbol, level="symbol")
            frame.attrs.clear()
            _validate(frame, symbol)
            if frame.index[0] != START or _digest(frame) != panel.attrs["sha256"][symbol]:
                raise ValueError(f"{symbol} cache checksum or history mismatch")
            result[symbol] = frame
        if len({frame.index[-1] for frame in result.values()}) != 1:
            raise ValueError("mixed market snapshot deadlines")
        return result
    except Exception as exc:
        raise SourceError(_SOURCE, f"missing or invalid market cache {path}: {exc}") from exc


def update_market(
    root: Path, now: object, *, full: bool = False, http: Http | None = None,
) -> dict[str, pd.DataFrame]:
    """Atomically extend the cache through the last completed hour as of now.

    A past cutoff always reads a slice of a newer valid cache. Otherwise full
    refreshes rebuild all eight histories from START, even at the same hour.
    Incremental extensions re-query the newest four hours for revisions.
    """
    end = utc_timestamp(now).floor("h")
    if pd.isna(end) or end <= START:
        raise SourceError(_SOURCE, f"no completed basket bars at {now}")
    path = Path(root) / _FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a+b") as lock:
            if os.name == "posix":
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            old = {}
            if path.exists():
                try:
                    old = load_market(root)
                except SourceError as exc:
                    log.warning("%s, rebuilding basket", exc)
            if old:
                cached_end = old[SYMBOLS[0]].index[-1] + HOUR
                if end < cached_end or (end == cached_end and not full):
                    return {s: f.loc[f.index < end] for s, f in old.items()}
                if full:
                    old = {}  # Leave the prior file intact until every download succeeds.
            client = http or Http(max_attempts=3, host_intervals={"data.binance.vision": 0.125})
            try:
                with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as pool:
                    jobs = {s: pool.submit(_extend, client, s, old.get(s), end) for s in SYMBOLS}
                    frames = {s: job.result() for s, job in jobs.items()}
            finally:
                if http is None:
                    client.close()
            panel = pd.concat(frames, names=["symbol", "time"])
            panel.attrs["sha256"] = {s: _digest(f) for s, f in frames.items()}
            _atomic_write(path, lambda tmp: panel.to_parquet(tmp, engine="pyarrow"))
            return frames
    except (OSError, ValueError) as exc:
        raise SourceError(_SOURCE, f"could not update basket: {exc}") from exc
