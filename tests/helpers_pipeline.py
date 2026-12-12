"""Helpers for the ledger, pipeline and CLI tests.

* :func:`grid_quantiles`, :func:`record_at`, :func:`hourly_closes` build small hand-made ledger
  inputs.
* :func:`write_raw_cache` writes the features module's synthetic raw tables into a temporary
  ``CANDLE_HOME`` exactly as ``candle.data`` would have cached them.
* :data:`FAST_MODELS` is the reduced forecaster set the end-to-end tests run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtri

from candle.config import Settings
from candle.core import HORIZONS, QUANTILE_LEVELS, utc_index, utc_timestamp
from candle.data.store import TableStore
from candle.ledger import make_record

from .helpers_features import make_raw_tables

#: Benchmarks plus two quick members: enough for every stage of the pipeline in seconds.
FAST_MODELS = ("rw_hist", "rw_ewma", "garch", "har")

#: "Now" for the synthetic cache: the newest complete hourly bar closes at 03:00 UTC.
SYNTH_NOW = "2021-01-01 03:00"


def grid_quantiles(mu: float, sigma: float) -> np.ndarray:
    """Normal quantiles ``mu + sigma * z`` on the full grid."""
    return mu + sigma * ndtri(QUANTILE_LEVELS)


def record_at(
    origin: Any,
    *,
    issued_at: Any = None,
    price: float = 50_000.0,
    mu: float = 0.0,
    sigma: float = 0.03,
    prob_up: float = 0.52,
    shift: float = 0.0,
) -> dict:
    """A ledger record issued at ``origin`` (+5 minutes unless given), normal quantiles per horizon."""
    origin = utc_timestamp(origin)
    q = {h: grid_quantiles(mu * h + shift, sigma * np.sqrt(h)) for h in HORIZONS}
    return make_record(
        issued_at=issued_at if issued_at is not None else origin + pd.Timedelta(minutes=5),
        origin=origin,
        origin_price=price,
        anchor_hour=origin.hour,
        quantiles=q,
        prob_up={h: prob_up for h in HORIZONS},
        tool_version="0.1.0",
        model_versions={"garch": "1", "har": "1"},
        ensemble_as_of=origin.floor("D"),
        weights={h: {"garch": 0.5, "har": 0.5} for h in HORIZONS},
    )


def hourly_closes(stamps: Any, closes: Any) -> pd.DataFrame:
    """A ``btc_1h``-shaped table (stamped at bar open) with the given closes."""
    idx = utc_index(stamps)
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": np.ones(len(idx))},
        index=idx,
    )


def write_raw_cache(home: Path, *, now: str = SYNTH_NOW, seed: int = 0, **kwargs: Any) -> dict[str, pd.DataFrame]:
    """Write synthetic raw tables under ``home/data/raw`` as the data module caches them."""
    raw = make_raw_tables(now=now, seed=seed, **kwargs)
    settings = Settings(home=Path(home))
    for name, frame in raw.items():
        meta = {
            "name": name,
            "schema_version": 1,
            "source": "binance" if name == "btc_1h" else "synthetic",
            "columns": list(frame.columns),
            "fetched_at": pd.Timestamp(now, tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rows": len(frame),
            "last_error": None,
        }
        TableStore(settings.raw_dir, name).write(frame, meta)
    return raw
