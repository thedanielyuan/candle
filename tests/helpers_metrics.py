"""Builders for small, hand-checkable datasets and forecast sets used by the metrics tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtri

from candle.core import QUANTILE_LEVELS, Dataset, ForecastSet, utc_index


def dataset_from_returns(returns: Sequence[float], start: str = "2021-01-01", close0: float = 100.0) -> Dataset:
    """A minimal Dataset whose one-bar log returns are exactly ``returns``.

    It has ``len(returns) + 1`` rows, so ``target(1)`` at row ``i`` equals ``returns[i]``.
    """
    r = np.asarray(returns, dtype=float)
    close = close0 * np.exp(np.r_[0.0, np.cumsum(r)])
    index = utc_index(pd.date_range(start, periods=len(close), freq="D", tz="UTC"))
    open_ = np.r_[close0, close[:-1]]
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": np.ones(len(close)),
            "rv": np.full(len(close), np.nan),
            "gk_var": np.full(len(close), 1e-4),
        },
        index=index,
    )
    return Dataset(bars, pd.DataFrame(index=index), {})


def uniform_forecasts(
    origins: pd.DatetimeIndex, centers: Sequence[float], *, model: str = "m", horizons: tuple[int, ...] = (1,)
) -> ForecastSet:
    """Forecasts of a uniform distribution of width 1 centred on ``centers`` (per origin).

    The quantile at level ``p`` is ``center + p - 0.5``, so intervals, medians, CDF values and
    the probability of a positive return can all be written down by hand.
    """
    c = np.asarray(centers, dtype=float)
    q = c[:, None, None] + (QUANTILE_LEVELS - 0.5)[None, None, :]
    return ForecastSet(model, origins, np.repeat(q, len(horizons), axis=1), horizons)


def normal_forecasts(
    origins: pd.DatetimeIndex,
    sigma: Sequence[float] | float,
    *,
    mu: Sequence[float] | float = 0.0,
    model: str = "m",
    horizons: tuple[int, ...] = (1,),
) -> ForecastSet:
    """Normal forecasts ``N(mu, sigma**2)`` per origin, identical for every horizon."""
    n = len(origins)
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    loc = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    q = loc[:, None] + sig[:, None] * ndtri(QUANTILE_LEVELS)[None, :]
    return ForecastSet(model, origins, np.repeat(q[:, None, :], len(horizons), axis=1), horizons)
