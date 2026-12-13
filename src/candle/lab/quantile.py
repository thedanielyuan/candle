"""Empirical paths rescaled by forecast range and reweighted by closing sign."""

import numpy as np
import pandas as pd

from .frame import BARRIERS


def _features(x, h):
    # Only the clock advances here. No future market features enter the fit.
    hour = x.index.hour.to_numpy()
    clock = hour[:, None] + np.arange(h)
    weekday = (x.index.dayofweek.to_numpy()[:, None] + clock // 24) % 7 < 5
    us = weekday & (clock % 24 >= 13) & (clock % 24 < 21)
    ranges = np.log(x[["s1", "s6", "s24", "s168", "sigma"]].to_numpy().clip(1e-6))
    scale = np.column_stack([
        ranges, x.volume.clip(-3, 3), np.abs(x.z1).clip(0, 5),
        weekday.mean(axis=1), us.mean(axis=1), np.eye(24)[hour],
        np.eye(7)[x.index.dayofweek],
    ])

    z = x[["z1", "z4", "z24"]].to_numpy()
    flow = x.reindex(columns=["flow_imbalance_1h", "flow_imbalance_4h",
                              "flow_absorption_1h"], fill_value=0).to_numpy()
    # Give small moves and large shocks separate slopes. Emphasize the
    # horizon-matched reversal effect while shrinking slower lags harder.
    side = np.column_stack([
        np.tanh(3 * x[f"z{h}"]), np.tanh(1.5 * z), z.clip(-4, 4) / 4,
        2 * x.position - 1, np.tanh(flow * [6, 8, 12]),
    ])
    return scale, side


def _ridge(a, target, penalty):
    return np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ target)


def _range(a, b, y, h):
    log_range = np.log((y.high - y.low).to_numpy().clip(1e-6))
    center = np.median(log_range)
    target = (log_range - center).clip(-3, 3)
    offset = center + target.mean()
    avg = a.mean(axis=0)
    weights = _ridge(a - avg, target - target.mean(), 35 * np.sqrt(h))

    def fitted(x):
        return np.exp(offset + ((x - avg) @ weights).clip(-3, 3))

    return fitted(a), fitted(b)


def predict(train: pd.DataFrame, y: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Mix two empirical distributions of standardized move, high and low."""
    a, u = _features(train, h)
    b, v = _features(test, h)
    scale, size = _range(a, b, y, h)
    up = y.up.to_numpy(dtype=bool)
    signed = up.astype(float) - 0.5
    avg = u.mean(axis=0)
    # Overlapping training windows reduce effective sample size.
    penalty = 1800 * np.sqrt(h)
    coef = _ridge(u - avg, signed - signed.mean(), penalty)
    p = (0.5 + signed.sum() / (len(u) + penalty) + (v - avg) @ coef).clip(.01, .99)

    paths = y[["move", "high", "low"]].to_numpy() / scale[:, None]
    threshold = (BARRIERS[h] - 1e-12) / size
    mean, pump, dump = np.zeros((3, len(test)))
    tails = []
    for mask, weight in ((~up, 1 - p), (up, p)):
        move, high, low = (paths[mask] if mask.any() else np.zeros_like(paths)).T
        # Winsorize only the first moment to limit the influence of crashes.
        mean += weight * np.clip(move, -5, 5).mean()
        for extreme, risk in ((high, pump), (-low, dump)):
            rank = np.searchsorted(np.sort(extreme), threshold, side="left")
            risk += weight * (len(move) - rank + 0.5) / (len(move) + 1)
        tails.append(np.sort(move))

    # Invert the mixture CDF exactly within each sign's empirical support.
    def empirical(values, q):
        rank = np.ceil(q * len(values)).astype(int)
        return values[rank.clip(1, len(values)) - 1]

    def quantile(q):
        left = empirical(tails[0], q / (1 - p))
        right = empirical(tails[1], (q - (1 - p)) / p)
        return size * np.where(q <= 1 - p, left, right)

    return np.column_stack([p, size * mean, quantile(.1), quantile(.9), pump, dump])
