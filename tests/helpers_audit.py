"""Helpers for the independent audit's regression tests (and its scratch experiments).

Everything here is written from the documented rules (``raw_tables.md``, ``core.py``), not
from the implementation under test, so that a check built on it is an independent check.

* :data:`DOC_DELAYS` and :func:`knowable_raw` cut raw tables to what was knowable at a time,
  following the documented availability rules.
* :func:`frame_mismatch` compares two frames value by value (NaN equal to NaN).
* :func:`crps`, :func:`coverage`, :func:`ewc_pvalue`, :func:`nw_pvalue` and
  :func:`batch_pvalue` are short re-implementations of the scores the tool reports.
* :class:`LeakyEWMA` and :func:`add_leaky_feature` are deliberate leaks (positive controls).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from candle.core import QUANTILE_LEVELS, Dataset, ForecastSet
from candle.models.stat import RandomWalkEWMA

PROJECT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT / "data" / "raw"
ARTIFACTS = PROJECT / "artifacts"

H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)

#: Documented availability delay of each raw table (``raw_tables.md``, "When a record becomes
#: knowable").  ``macro`` is the documented 22 h for the whole row.
DOC_DELAYS: dict[str, pd.Timedelta] = {
    "btc_1h": H,
    "btc_1d_bitstamp": D,
    "onchain": 2 * D,
    "funding": pd.Timedelta(minutes=1),
    "dvol": H,
    "fng": H,
    "macro": 22 * H,
    "stablecoins": D,
    "wiki": 2 * D,
}


def real_cache_available() -> bool:
    """True when the project's real raw cache and saved run exist (slow audit tests need them)."""
    return (RAW_DIR / "btc_1h.parquet").exists() and (ARTIFACTS / "current.json").exists()


def load_real_raw() -> dict[str, pd.DataFrame]:
    """Every cached raw table, read directly from the parquet files (read-only)."""
    out = {}
    for path in sorted(RAW_DIR.glob("*.parquet")):
        out[path.stem] = pd.read_parquet(path)
    return out


def knowable_raw(raw: Mapping[str, pd.DataFrame], t: pd.Timestamp, delays: Mapping[str, pd.Timedelta] = DOC_DELAYS) -> dict[str, pd.DataFrame]:
    """The raw tables cut to the records knowable at ``t`` under the documented rules."""
    out = {}
    for name, frame in raw.items():
        if name not in delays:
            continue
        keep = (frame.index + delays[name]) <= t
        out[name] = frame.loc[keep].copy()
    return out


def frame_mismatch(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, tuple[int, float, pd.Timestamp | None]]:
    """Per column of ``a``: (rows that differ, max abs difference, first differing row).

    Rows and columns are aligned on ``a``; a value differs unless both are NaN or both are
    finite and exactly equal.  Only columns with at least one difference are returned.
    """
    b = b.reindex(index=a.index, columns=a.columns)
    out = {}
    for col in a.columns:
        x = a[col].to_numpy(dtype=float)
        y = b[col].to_numpy(dtype=float)
        same = (np.isnan(x) & np.isnan(y)) | (x == y)
        if not same.all():
            bad = ~same
            both = bad & np.isfinite(x) & np.isfinite(y)
            diff = float(np.max(np.abs(x[both] - y[both]))) if both.any() else math.inf
            out[col] = (int(bad.sum()), diff, a.index[np.argmax(bad)])
    return out


# --------------------------------------------------------------------------------------
# independent scoring
# --------------------------------------------------------------------------------------


def crps(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2 x mean pinball loss over the 199 grid levels, per row."""
    d = np.asarray(y, dtype=float)[:, None] - np.asarray(q, dtype=float)
    tau = QUANTILE_LEVELS[None, :]
    return 2.0 * np.mean(np.maximum(tau * d, (tau - 1.0) * d), axis=1)


def level_col(level: float) -> int:
    return int(round(level / 0.005)) - 1


def coverage(q: np.ndarray, y: np.ndarray, cov: float) -> np.ndarray:
    """Boolean per row: ``y`` inside the central ``cov`` interval (inclusive)."""
    lo, hi = level_col((1 - cov) / 2), level_col(1 - (1 - cov) / 2)
    return (q[:, lo] <= y) & (y <= q[:, hi])


def ewc_pvalue(d: np.ndarray, h: int, span: int = 200) -> tuple[float, int]:
    """Two-sided p-value of mean(d)=0 with the equal-weighted cosine estimator, B = n // max(span, 5h)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    b = n // max(span, 5 * h)
    e = d - d.mean()
    t = np.arange(n)
    lam = np.array([math.sqrt(2.0 / n) * np.sum(np.cos(math.pi * j * (t + 0.5) / n) * e) for j in range(1, b + 1)])
    se = math.sqrt(np.mean(lam**2) / n)
    stat = d.mean() / se
    return float(2 * stats.t.sf(abs(stat), b)), b


def nw_pvalue(d: np.ndarray, lags: int) -> float:
    """Two-sided p-value of mean(d)=0 with a Newey-West (Bartlett) variance, normal reference."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    e = d - d.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0.0) / n)
    return float(2 * stats.norm.sf(abs(d.mean() / se)))


def batch_pvalue(d: np.ndarray, block: int) -> tuple[float, int]:
    """Two-sided batch-means t test with non-overlapping blocks of ``block`` origins."""
    d = np.asarray(d, dtype=float)
    k = len(d) // block
    m = d[: k * block].reshape(k, block).mean(axis=1)
    t = m.mean() / (m.std(ddof=1) / math.sqrt(k))
    return float(2 * stats.t.sf(abs(t), k - 1)), k


# --------------------------------------------------------------------------------------
# positive controls: deliberate leaks
# --------------------------------------------------------------------------------------


class LeakyEWMA(RandomWalkEWMA):
    """rw_ewma whose scale at origin ``t`` peeks at the squared return of bar ``t+1``.

    Only possible when the dataset given to ``predict`` extends past ``t`` (the engine hands
    every origin of a block the data up to the block's last origin).  The leak replaces the
    one-day EWMA variance by a 50/50 mix with the next bar's squared return.
    """

    name = "leaky_ewma"
    version = "leak-1"

    def _scales(self, x):  # type: ignore[override]
        scales = super()._scales(x)
        nxt = np.r_[x.ret[1:] ** 2, np.nan]
        base = scales[0, :, 0] ** 2
        mixed = np.where(np.isfinite(nxt), 0.5 * base + 0.5 * nxt, base)
        h = np.asarray([1.0, 7.0, 30.0])
        return np.sqrt(np.maximum(mixed, 1e-10)[None, :, None] * h[None, None, :])


def add_leaky_feature(ds: Dataset, name: str = "vol_leak_next") -> Dataset:
    """A copy of ``ds`` with a feature equal to the absolute log return of the NEXT bar."""
    feats = ds.features.copy()
    r = np.log(ds.close / ds.close.shift(1))
    feats[name] = r.shift(-1).abs().astype("float64")
    return Dataset(ds.bars, feats, dict(ds.meta))


def forecast_frame_to_set(frame: pd.DataFrame, model: str) -> ForecastSet:
    """A cached block parquet (origin, horizon, q...) as a ForecastSet."""
    return ForecastSet.from_frame(frame, model)
