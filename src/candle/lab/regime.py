"""Soft switching between quiet markets and range expansions.

Each state can learn continuation or reversal independently at each lag.
Ridge penalties pull both states toward a common, nearly neutral forecast.
All state probabilities are functions of just the current forecast origin.
"""

import numpy as np
import pandas as pd
from scipy.special import expit


def _inputs(frame: pd.DataFrame, h: int):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    def optional(name):
        return col(name) if name in frame else np.zeros(len(frame))

    sigma = np.maximum(col("sigma"), 1e-6)
    hourly = np.maximum(col("s1"), 1e-6)
    recent = np.maximum(col("s6"), 1e-6)
    daily = np.maximum(col("s24"), 1e-6)
    weekly = np.maximum(col("s168"), 1e-6)
    surprise = np.log(recent / weekly).clip(-2, 2)
    jump = np.log(hourly / daily).clip(-2, 2)
    busy = expit(3 * surprise + jump)
    unit = np.sqrt(h) * np.sqrt(weekly * sigma / 1.5)

    # Fit corrections to a weekly scale using realized forward excursions.
    vol = np.column_stack([
        np.ones(len(frame)), np.log(unit / 0.01).clip(-4, 4), surprise, jump,
        np.log(daily / weekly).clip(-2, 2), np.log(weekly / sigma).clip(-2, 2),
        col("volume").clip(-3, 3), busy * surprise, np.abs(col("z1")).clip(0, 4),
        optional("sess_hour_sin"), optional("sess_hour_cos"),
        optional("sess_weekend"), optional("sess_new_york"), optional("sess_london"),
    ])

    # Disjoint return windows keep a one-hour shock out of the longer lags.
    r1, r4, r24 = col("r1"), col("r4"), col("r24")
    lags = np.column_stack([
        col("z1"), (r4 - r1) / (sigma * np.sqrt(3)),
        (r24 - r4) / (sigma * np.sqrt(20)), (col("r168") - r24) / (12 * sigma),
    ])
    signal = np.column_stack([
        np.tanh(lags), np.tanh(2 * col("z4")), np.tanh(col("z24")),
        2 * col("position") - 1, np.tanh(4 * optional("flow_imbalance_1h")),
        np.tanh(6 * optional("flow_absorption_1h")),
    ])
    # Shared slope plus opposite deviations gives partial pooling across states.
    changes = (2 * busy[:, None] - 1) * signal
    side = np.column_stack([np.ones(len(frame)), signal, changes, lags.clip(-4, 4) / 3])
    return unit, vol, side


def _ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def _touch(scale, side, y, h, future_scale, future_side):
    """Joint logistic regression with a common volatility curve for both tails."""
    threshold = {1: 0.01, 4: 0.02, 24: 0.05}[h]

    def design(s, x, sign):
        log_ratio = np.log(s / threshold).clip(-4, 3)
        return np.column_stack([
            np.ones(len(s)), log_ratio, np.maximum(log_ratio, 0),
            sign * x[:, :5] * 0.25,
        ])

    x = np.vstack([design(scale, side, sign) for sign in (1, -1)])
    events = np.concatenate([y["pump"], y["dump"]]).astype(float)
    penalty = np.diag([1, 3, 8, 20, 20, 20, 20, 20]) * np.sqrt(h)
    beta = np.zeros(x.shape[1])
    for _ in range(10):
        p = expit(x @ beta)
        info = (x.T * (p * (1 - p))) @ x + penalty
        step = np.linalg.solve(info, x.T @ (events - p) - penalty @ beta)
        beta += step
        if np.max(np.abs(step)) < 1e-6:
            break
    return [expit(design(future_scale, future_side, sign) @ beta) for sign in (1, -1)]


def predict(train: pd.DataFrame, y: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Forecast direction, mean, central 80% interval and two independent touches."""
    unit, vol, side = _inputs(train, h)
    next_unit, next_vol, next_side = _inputs(test, h)
    excursion = np.maximum(y["high"].to_numpy(), -y["low"].to_numpy())
    log_size = np.log((excursion / unit).clip(0.05, 15))
    correction = _ridge(vol, log_size, 25 * np.sqrt(h))
    scale = unit * np.exp((vol @ correction).clip(-2, 2))
    next_scale = next_unit * np.exp((next_vol @ correction).clip(-2, 2))

    # Longer horizons have fewer independent labels per monthly fit.
    move = y["move"].to_numpy() / scale
    target = np.column_stack([y["up"].to_numpy() - 0.5, move.clip(-6, 6)])
    coefficients = _ridge(side, target, 900 * np.sqrt(h))
    direction, mean = (next_side @ coefficients).T
    q10, q90 = np.quantile(move - side @ coefficients[:, 1], [0.1, 0.9])
    pump, dump = _touch(scale, side, y, h, next_scale, next_side)
    return np.column_stack([
        (0.5 + direction).clip(0.01, 0.99), mean * next_scale,
        (mean + q10) * next_scale, (mean + q90) * next_scale, pump, dump,
    ])
