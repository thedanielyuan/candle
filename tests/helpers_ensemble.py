"""Helpers for the ensemble tests: member forecast sets with known defects, and scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from candle.core import Dataset, ForecastSet, interval_levels, level_index, pinball_loss, utc_index
from candle.testing import NaiveForecaster

#: First row with a NaiveForecaster forecast (it needs 60 bars of history).
FIRST = 60


def make_iid_normal_dataset(n: int = 2200, sigma: float = 0.03, seed: int = 0) -> Dataset:
    """A Dataset whose daily log returns are iid ``N(0, sigma^2)``.

    Here a zero-mean normal forecast with the right volatility is exactly calibrated at every
    horizon, which the GARCH/Student-t synthetic dataset cannot offer (its shocks are fat
    tailed, so a normal forecast is mis-shaped there).
    """
    rng = np.random.default_rng(seed)
    ret = sigma * rng.standard_normal(n)
    close = 20_000.0 * np.exp(np.cumsum(ret))
    open_ = np.r_[20_000.0, close[:-1]]
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.5 * sigma, size=n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.5 * sigma, size=n)))
    gk_var = np.maximum(0.5 * np.log(high / low) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(close / open_) ** 2, 1e-12)
    index = utc_index(pd.date_range("2019-01-01", periods=n, freq="D", tz="UTC"))
    bars = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.full(n, 1e4), "rv": np.full(n, sigma**2), "gk_var": gk_var},
        index=index,
    )
    return Dataset(bars, pd.DataFrame(index=index, dtype="float64"), {"synthetic": True})


def naive_member(ds: Dataset, name: str, first: int = FIRST, **defects: float) -> ForecastSet:
    """Forecasts of a ``NaiveForecaster`` variant for every row of ``ds`` from position ``first``.

    ``defects`` are passed to ``NaiveForecaster`` (``vol_mult``, ``shift``, ``lam``).  The
    forecaster is causal (an EWMA filter), so forecasts recomputed on a corrupted copy of
    ``ds`` differ only after the corruption point.
    """
    fc = NaiveForecaster(name=name, **defects).fit(ds, ds.index[FIRST])
    return fc.predict(ds, ds.index[first:])


def naive_members(ds: Dataset, specs: dict[str, dict], first: int = FIRST) -> dict[str, ForecastSet]:
    """One :func:`naive_member` per entry of ``specs`` (name -> defect keyword arguments)."""
    return {name: naive_member(ds, name, first, **kw) for name, kw in specs.items()}


def with_nan(fs: ForecastSet, origins: pd.DatetimeIndex, horizons: tuple[int, ...] | None = None) -> ForecastSet:
    """A copy of ``fs`` with no forecast at ``origins`` (for the given horizons, default all)."""
    q = fs.q.copy()
    rows = fs.origins.isin(origins)
    cols = [fs.hpos(h) for h in (horizons or fs.horizons)]
    for j in cols:
        q[rows, j, :] = np.nan
    return ForecastSet(fs.model, fs.origins, q, fs.horizons)


def perturbed(fs: ForecastSet, origin: pd.Timestamp, h: int, factor: float) -> ForecastSet:
    """A copy of ``fs`` whose horizon-``h`` forecast at ``origin`` is scaled by ``factor``."""
    q = fs.q.copy()
    i = fs.origins.get_loc(origin)
    q[i, fs.hpos(h), :] *= factor
    return ForecastSet(fs.model, fs.origins, q, fs.horizons)


def scored_origins(fs: ForecastSet, ds: Dataset, h: int, start: pd.Timestamp) -> pd.DatetimeIndex:
    """Origins from ``start`` on where ``fs`` has a forecast and the outcome is known."""
    y = ds.target(h).reindex(fs.origins).to_numpy()
    ok = np.isfinite(fs.hslice(h)).all(axis=-1) & np.isfinite(y) & np.asarray(fs.origins >= start)
    return fs.origins[ok]


def mean_crps(fs: ForecastSet, ds: Dataset, h: int, origins: pd.DatetimeIndex) -> float:
    """Mean CRPS (twice the grid-averaged pinball loss) over ``origins``."""
    sel = fs.select(origins)
    y = ds.target(h).reindex(sel.origins).to_numpy()
    return float(2.0 * pinball_loss(sel.hslice(h), y).mean())


def coverage(fs: ForecastSet, ds: Dataset, h: int, cov: float, origins: pd.DatetimeIndex) -> float:
    """Share of outcomes inside the central ``cov`` interval over ``origins``."""
    sel = fs.select(origins)
    lo, hi = (level_index(x) for x in interval_levels(cov))
    q = sel.hslice(h)
    y = ds.target(h).reindex(sel.origins).to_numpy()
    return float(((y >= q[:, lo]) & (y <= q[:, hi])).mean())
