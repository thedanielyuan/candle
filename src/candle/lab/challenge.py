"""Exploratory, paired historical Brier comparisons for one frozen horizon.

Weeks are the sampling unit. Dependence across weeks or previous exposure to
outcomes can invalidate inference. Correction covers this contest's Brier
comparisons only, not the project's prior search or post hoc subsets.
"""
import numpy as np
import pandas as pd

from .frame import BARRIERS, validate

_DRAWS = 19_999
_BASELINES = ("v2", "coin")
_TARGETS = ("direction", "risk")


def compare(y: pd.DataFrame, predictions: dict[str, np.ndarray]) -> dict:
    """Negative deltas favor the model. Intervals are marginal, tests one-sided."""
    idx = y.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or idx.hasnans
            or not idx.is_unique or not idx.is_monotonic_increasing or not len(idx)):
        raise ValueError("Need ordered, unique, timezone-aware forecast times")
    if not set(_BASELINES).issubset(predictions):
        raise ValueError("Need coin and v2 references")
    truth = y[["up", "pump", "dump"]].to_numpy(dtype=float)
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("Need complete binary labels")
    dates = idx.tz_convert("UTC").tz_localize(None)
    week, weeks = pd.factorize(dates.to_period("W-SUN"))
    month, months = pd.factorize(dates.to_period("M"))
    n, k = len(idx), len(weeks)
    if k < 2:
        raise ValueError("Need at least two UTC weeks")
    scores = {}
    for name, forecast in predictions.items():
        loss = (validate(forecast, n)[:, [0, 4, 5]] - truth) ** 2
        scores[name] = np.column_stack((loss[:, 0], loss[:, 1:].mean(axis=1)))

    # Budget for all 11 entrants even if a fit failed. Counting self comparisons
    # and duplicates is conservative. Never reduce the budget for correlated fits.
    family = max(11, len(scores)) * len(_BASELINES) * len(_TARGETS) * len(BARRIERS)
    keys = [(name, base, target) for name in sorted(scores) for base in _BASELINES
            if name != base for target in _TARGETS]
    diff = np.column_stack([
        scores[name][:, _TARGETS.index(target)] - scores[base][:, _TARGETS.index(target)]
        for name, base, target in keys
    ])
    delta = diff.mean(axis=0)

    def totals(group, count):
        sums = np.zeros((count, diff.shape[1]))
        np.add.at(sums, group, diff)
        return sums, np.bincount(group)[:, None]

    def worst_omission(sums, sizes):
        return ((sums.sum(axis=0) - sums) / (n - sizes)).max(axis=0)

    sums, sizes = totals(week, k)
    omit_week = worst_omission(sums, sizes)
    omit_month = worst_omission(*totals(month, len(months))) if len(months) > 1 else None
    # Resample identical calendar blocks for all forecasts. Partial weeks
    # contribute in proportion to their row count, including in each replicate.
    rng = np.random.default_rng(4931)
    weights = rng.multinomial(k, np.full(k, 1 / k), size=_DRAWS).astype(float)
    draws = (weights @ sums) / (weights @ sizes)
    bounds = np.quantile(draws, [.025, .975], axis=0)
    # Under equality of expected losses, center bootstrap differences at zero.
    p = (1 + (draws - delta <= delta).sum(axis=0)) / (_DRAWS + 1)
    rows = []
    for i, (name, base, target) in enumerate(keys):
        adjusted = min(1., float(p[i]) * family)
        rows.append(dict(model=name, baseline=base, target=target,
                         delta=float(delta[i]), ci95=bounds[:, i].tolist(),
                         p=float(p[i]), p_adjusted=adjusted,
                         significant=bool(delta[i] < 0 and adjusted < .05),
                         worst_leave_week_out=float(omit_week[i]),
                         worst_leave_month_out=None if omit_month is None else float(omit_month[i])))
    return dict(n=n, weeks=k, family_size=family, draws=_DRAWS, comparisons=rows)
