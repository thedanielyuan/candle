"""Helpers shared by the gradient-boosted model tests (tests/test_gbm_*.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from candle.core import Dataset, ForecastSet, pinball_loss

#: Pure-noise columns of the synthetic dataset, used as gbm_ridge predictors in the null test.
NOISE_PREDICTORS: tuple[str, ...] = ("x_noise_1", "x_noise_2", "x_noise_3", "x_noise_4")


def split_origins(ds: Dataset, train_frac: float = 0.7) -> tuple[pd.Timestamp, pd.DatetimeIndex]:
    """``train_end`` at ``train_frac`` of the rows, and every later origin whose 30-day label is realized."""
    p = int(len(ds) * train_frac)
    return ds.index[p], ds.index[p + 1 : len(ds) - 30]


def mean_pinball(fs: ForecastSet, ds: Dataset, h: int) -> float:
    """Mean pinball loss over the quantile grid and all origins with a realized outcome."""
    y = ds.target(h).reindex(fs.origins).to_numpy()
    q = fs.hslice(h)
    ok = np.isfinite(y) & np.isfinite(q).all(axis=1)
    return float(pinball_loss(q[ok], y[ok]).mean())


def coverage(fs: ForecastSet, ds: Dataset, h: int, level: float) -> float:
    """Share of realized outcomes inside the central interval with the given coverage."""
    y = ds.target(h).reindex(fs.origins)
    iv = fs.interval(h, level)
    ok = y.notna() & iv["lo"].notna()
    return float(((y[ok] >= iv["lo"][ok]) & (y[ok] <= iv["hi"][ok])).mean())


def hit_rate(fs: ForecastSet, ds: Dataset, h: int) -> float:
    """Share of origins where the forecast leans (prob_up != 0.5) the way the outcome went."""
    y = ds.target(h).reindex(fs.origins).to_numpy()
    lean = fs.prob_up(h).to_numpy() - 0.5
    ok = np.isfinite(y) & np.isfinite(lean) & (lean != 0.0) & (y != 0.0)
    return float((np.sign(lean[ok]) == np.sign(y[ok])).mean())


def without_columns(ds: Dataset, columns: list[str]) -> Dataset:
    """A copy of ``ds`` whose feature matrix lacks ``columns``."""
    return Dataset(ds.bars, ds.features.drop(columns=columns), dict(ds.meta))


def with_extra_columns(ds: Dataset, extra: dict[str, np.ndarray]) -> Dataset:
    """A copy of ``ds`` with additional float feature columns (replacing same-named ones)."""
    added = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in extra.items()}, index=ds.features.index)
    feats = pd.concat([ds.features.drop(columns=[c for c in extra if c in ds.features.columns]), added], axis=1)
    return Dataset(ds.bars, feats, dict(ds.meta))
