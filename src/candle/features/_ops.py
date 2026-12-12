"""Guarded numeric building blocks for the feature transforms.

Every transform here is causal: a value at row/stamp ``s`` depends only on rows at or
before ``s``.  Divisions and logs never produce infinities (invalid inputs give NaN).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: A standard deviation below this fraction of the mean's magnitude is treated as zero
#: (rolling algorithms leave rounding noise on windows of identical values).
_SD_RTOL = 1e-9


def finite(x: pd.Series) -> pd.Series:
    """``x`` with infinities replaced by NaN."""
    return x.where(np.isfinite(x))


def safe_log(x: pd.Series) -> pd.Series:
    """Natural log; NaN where ``x`` is not positive."""
    return np.log(x.where(x > 0))


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """``a / b``; NaN where ``b`` is zero or the result is not finite."""
    return finite(a / b.where(b != 0))


def zscore(x: pd.Series, mean: pd.Series, sd: pd.Series) -> pd.Series:
    """``(x - mean) / sd``; NaN where the dispersion is zero (up to rounding noise)."""
    usable = (sd > 0) & (sd > _SD_RTOL * mean.abs())
    return finite((x - mean) / sd.where(usable))


def roll_z(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Z-score of each value against the trailing ``window`` rows (including itself)."""
    r = x.rolling(window, min_periods=min_periods)
    return zscore(x, r.mean(), r.std())


def time_mean(x: pd.Series, days: float, min_periods: int) -> pd.Series:
    """Mean over the stamps in ``(s - days, s]``; needs ``min_periods`` finite values."""
    return x.rolling(pd.Timedelta(days=days), min_periods=min_periods).mean()


def time_sum(x: pd.Series, days: float, min_periods: int) -> pd.Series:
    """Sum over the stamps in ``(s - days, s]``; needs ``min_periods`` finite values."""
    return x.rolling(pd.Timedelta(days=days), min_periods=min_periods).sum()


def time_z(x: pd.Series, days: float, min_periods: int) -> pd.Series:
    """Z-score of each value against the values stamped in ``(s - days, s]``."""
    r = x.rolling(pd.Timedelta(days=days), min_periods=min_periods)
    return zscore(x, r.mean(), r.std())


def lag(x: pd.Series, delta: pd.Timedelta) -> pd.Series:
    """The value stamped exactly ``delta`` earlier, aligned to ``x``'s stamps (NaN if absent)."""
    return pd.Series(x.reindex(x.index - delta).to_numpy(), index=x.index)


def mask_missing(x: pd.Series, *inputs: pd.Series) -> pd.Series:
    """``x`` blanked wherever any of ``inputs`` has no value at the same stamp.

    A native record without a value produces no feature value, so the as-of join falls
    back to the newest record that has one (subject to the staleness cap).
    """
    ok = np.ones(len(x), dtype=bool)
    for s in inputs:
        ok &= np.isfinite(s.to_numpy(dtype=float))
    return x.where(ok)
