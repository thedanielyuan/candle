"""On-disk storage of raw tables: ``<raw_dir>/<name>.parquet`` plus ``<name>.meta.json``.

Both files are written atomically (a temporary file in the same directory, fsynced, then
renamed over the target), so an interrupted update leaves the previous table intact.  The
parquet file is written before the metadata; readers rely only on the parquet file for data.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ..core import utc_index
from .errors import DataMissing

log = logging.getLogger("candle.data")

#: Permissions of written tables and metadata (rw-r--r--).
FILE_MODE = 0o644


class TableStore:
    """Read and write one raw table and its metadata sidecar."""

    def __init__(self, raw_dir: Path, name: str) -> None:
        self.raw_dir = Path(raw_dir)
        self.name = name
        self.path = self.raw_dir / f"{name}.parquet"
        self.meta_path = self.raw_dir / f"{name}.meta.json"

    def exists(self) -> bool:
        return self.path.exists()

    def read(self) -> pd.DataFrame:
        """The cached table; raises :class:`DataMissing` if absent or unreadable."""
        if not self.path.exists():
            raise DataMissing(
                f"raw table {self.name!r} has never been fetched (no {self.path}); run candle.data.update()"
            )
        try:
            frame = pd.read_parquet(self.path)
        except Exception as exc:  # a damaged file must not crash callers with a pyarrow error
            raise DataMissing(f"raw table {self.name!r} at {self.path} is unreadable: {exc}") from exc
        frame.index = utc_index(frame.index)
        return frame.astype("float64")

    def read_meta(self) -> dict[str, Any]:
        """The metadata sidecar, or ``{}`` if it is absent or damaged."""
        if not self.meta_path.exists():
            return {}
        try:
            meta = json.loads(self.meta_path.read_text())
        except (OSError, ValueError) as exc:
            log.warning("%s: ignoring unreadable metadata %s: %s", self.name, self.meta_path, exc)
            return {}
        return meta if isinstance(meta, dict) else {}

    def write(self, frame: pd.DataFrame, meta: dict[str, Any]) -> None:
        """Atomically replace the table, then its metadata."""
        _atomic_write(self.path, lambda tmp: frame.to_parquet(tmp, engine="pyarrow", index=True))
        self.write_meta(meta)

    def write_meta(self, meta: dict[str, Any]) -> None:
        """Atomically replace the metadata sidecar."""
        text = json.dumps(meta, indent=2, default=str) + "\n"
        _atomic_write(self.meta_path, lambda tmp: tmp.write_text(text))


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    """Write via ``write(tmp_path)`` to a temporary sibling file, fsync it, rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write(tmp)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.chmod(tmp, FILE_MODE)  # mkstemp creates owner-only files; tables are ordinary data
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
