"""candle.data: fetch and cache free, keyless data sources as raw tables.

Each raw table is stored as ``<settings.raw_dir>/<name>.parquet`` (canonical UTC nanosecond
index named ``time`` carrying the source's native stamp; float64 columns) with a
``<name>.meta.json`` sidecar.  See :data:`SOURCES` for the tables and
:mod:`candle.data.catalog` for staleness limits.

>>> from candle import data
>>> results = data.update()          # incremental; data.update(full=True) rebuilds
>>> bars = data.load("btc_1h")
>>> data.status()
"""

from .api import UpdateResult, load, load_all, load_meta, status, update
from .catalog import SOURCES
from .errors import DataMissing, SourceError
from .live import LivePrice, latest_price
from .spec import SourceSpec

__all__ = [
    "SOURCES",
    "SourceSpec",
    "UpdateResult",
    "LivePrice",
    "DataMissing",
    "SourceError",
    "update",
    "load",
    "load_all",
    "load_meta",
    "status",
    "latest_price",
]
