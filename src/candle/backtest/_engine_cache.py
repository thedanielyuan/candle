"""On-disk cache of completed walk-forward blocks.

Layout: ``<cache_dir>/<model>/<key digest>/`` holds ``manifest.json`` (the key in readable
form) and one ``block_NNNNN.parquet`` per completed block (``ForecastSet.to_frame()``).  The
key digest covers everything that determines a block's forecasts besides the data: model
name, forecaster version, first origin, refit interval and the caller's ``data_key``.  Block
``k`` therefore always means the same origins, and a cached block is reused only if the file
holds exactly the origins the current run expects.

The data is checked block by block: :func:`data_digests` hashes the dataset in time order,
and each block file stores (in its Parquet metadata) the digest of every row up to the block's
last origin, which is all the data the block's forecasts could depend on.  A block is reused
only if that digest still matches, so appending rows keeps every completed block, while a
revised value invalidates exactly the blocks that could have seen it.  Files without a digest
(written before digests existed) never match.

Files are written to a temporary name and renamed into place, so a reader never sees a
half-written file and an interrupted run leaves no corrupt block behind.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..core import HORIZONS, Dataset, ForecastSet

log = logging.getLogger("candle.backtest.engine")

_FORMAT = 1
_DIGEST_KEY = b"candle.data_digest"


def data_digests(ds: Dataset, ends: Sequence[pd.Timestamp]) -> list[str]:
    """SHA-256 of ``ds`` from its first row up to and including each of ``ends`` (increasing).

    One pass over the data: the hash first takes the column names and dtypes of ``bars`` and
    ``features``, then row by row in time order the index and every bars and features value,
    and a copy of its state is read off at each end.  ``ds.meta`` is not included.
    """
    header = {part: [[str(c), str(frame[c].dtype)] for c in frame.columns] for part, frame in _parts(ds)}
    running = hashlib.sha256(json.dumps(header).encode())
    words = [ds.index.asi8.view(np.uint64)]
    for _, frame in _parts(ds):
        words.extend(_words(frame[c]) for c in frame.columns)
    rows = np.ascontiguousarray(np.column_stack(words).astype("<u8", copy=False))
    out, done = [], 0
    for end in ends:
        stop = ds.pos(end) + 1
        if stop < done:
            raise ValueError("data_digests needs increasing ends")
        running.update(rows[done:stop])
        done = stop
        out.append(running.copy().hexdigest())
    return out


def _parts(ds: Dataset) -> list[tuple[str, pd.DataFrame]]:
    return [("bars", ds.bars), ("features", ds.features)]


def _words(col: pd.Series) -> np.ndarray:
    """One 64-bit word per row that changes whenever the row's value does."""
    if isinstance(col.dtype, np.dtype) and col.dtype.kind == "f":
        values = col.to_numpy(dtype=np.float64, copy=True)
        values[np.isnan(values)] = np.nan  # one bit pattern for every NaN
        return values.view(np.uint64)
    if isinstance(col.dtype, np.dtype) and col.dtype.kind in "iub":
        return col.to_numpy().astype(np.int64).view(np.uint64)
    return pd.util.hash_pandas_object(col, index=False).to_numpy(dtype=np.uint64)


class BlockCache:
    """Cached blocks of one model under one key."""

    def __init__(
        self, root: Path, model: str, version: str, start: pd.Timestamp, refit_every: int, data_key: str
    ) -> None:
        self.model = model
        self.key = {
            "format": _FORMAT,
            "model": model,
            "version": version,
            "start": start.isoformat(),
            "refit_every": refit_every,
            "data_key": data_key,
        }
        digest = hashlib.sha256(json.dumps(self.key, sort_keys=True).encode()).hexdigest()[:16]
        self.dir = Path(root) / _safe_name(model) / digest

    def load(self, block: int, origins: pd.DatetimeIndex, data_digest: str) -> tuple[ForecastSet | None, bool]:
        """``(forecasts, stale)`` for block ``block``.

        ``forecasts`` is the cached ForecastSet if a file exists, was computed on data with
        digest ``data_digest`` and holds exactly ``origins``; otherwise None.  ``stale`` is
        True when a readable file exists but was computed on other data (or has no digest).
        """
        path = self._path(block)
        if not path.exists():
            return None, False
        try:
            stored = (pq.read_schema(path).metadata or {}).get(_DIGEST_KEY)
            if stored != data_digest.encode():
                return None, True
            fs = ForecastSet.from_frame(pd.read_parquet(path), self.model)
        except Exception as exc:
            log.warning("ignoring unreadable cache file %s (%s: %s)", path, type(exc).__name__, exc)
            return None, False
        if fs.horizons != HORIZONS or not fs.origins.equals(origins):
            log.warning("ignoring cache file %s: it does not hold the origins of block %d", path, block)
            return None, False
        return fs, False

    def store(self, block: int, fs: ForecastSet, data_digest: str) -> None:
        """Write one completed block with the digest of the data it was computed on (atomically).

        A failed write (disk full, permissions) is logged and otherwise ignored: the cache only
        saves time, and the block is simply recomputed by the next run.
        """
        manifest = self.dir / "manifest.json"
        try:
            if not manifest.exists():
                _atomic_write(manifest, lambda tmp: tmp.write_text(json.dumps(self.key, indent=2, sort_keys=True)))
            _atomic_write(self._path(block), lambda tmp: _write_parquet(fs.to_frame(), tmp, data_digest))
        except OSError as exc:
            log.warning("could not cache block %d of %r in %s: %s", block, self.model, self.dir, exc)

    def clear(self) -> None:
        """Delete every cached block under this key (``fresh=True``)."""
        if self.dir.exists():
            for path in self.dir.glob("block_*.parquet"):
                path.unlink()

    def _path(self, block: int) -> Path:
        return self.dir / f"block_{block:05d}.parquet"


def _safe_name(name: str) -> str:
    """``name`` usable as a directory name (the full name is part of the digest anyway)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "_"


def _write_parquet(frame: pd.DataFrame, path: Path, data_digest: str) -> None:
    """Parquet with the data digest in the schema metadata.

    No column statistics or dictionaries: neither helps 199 columns of random floats, and
    dropping them makes a block file ~15% smaller and faster to write.
    """
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), _DIGEST_KEY: data_digest.encode()})
    pq.write_table(table, path, write_statistics=False, use_dictionary=False)


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
