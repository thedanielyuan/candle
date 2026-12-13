"""Signed taker pressure and price response, with a shared two-sided risk model."""

import numpy as np
from scipy.special import expit


def _features(x):
    # All signed features reverse under simultaneous buyer/seller and price reversal.
    # Saturation limits the influence of individual liquidations on direction.
    pressure = x.flow_imbalance_1h.to_numpy()
    signed = np.tanh(np.column_stack([
        x.z1, x.z4, x.z24, 2 * x.position - 1,
        8 * pressure, 12 * x.flow_imbalance_4h, 20 * x.flow_imbalance_24h,
        2 * x.flow_persistence_6h, 20 * x.flow_absorption_1h,
        30 * x.flow_absorption_4h, x.flow_effort_1h, x.flow_excess_effort_1h,
        8 * pressure * np.tanh(x.volume),
    ]))
    # Unsigned activity, range and time of day can affect both barriers equally.
    risk = np.column_stack([
        np.log(np.maximum(x[["s1", "s6", "s24", "s168", "sigma"]].to_numpy(), 1e-7)),
        x.volume, x.flow_gross_24h, np.abs(pressure), np.abs(signed[:, 10]),
        x.sess_hour_sin, x.sess_hour_cos, x.sess_weekend, x.sess_new_york,
    ])
    return signed, risk


def _design(a, b):
    scale = a.std(axis=0)
    scale[scale < 1e-8] = 1
    center = a.mean(axis=0)

    def transform(x):
        return np.column_stack([np.ones(len(x)), np.clip((x - center) / scale, -4, 4)])

    return transform(a), transform(b)


def _ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ y)


def predict(train, y, test, h):
    """Return direction, mean, central 80% interval and two touch probabilities."""
    a, b = _features(train)
    c, d = _features(test)
    x, xt = _design(a, c)
    v, vt = _design(b, d)
    n = len(x)
    # Longer labels overlap more, warranting stronger shrinkage toward neutral.
    penalty = n * np.sqrt(h) * np.full(x.shape[1], 0.36)
    penalty[0] *= 0.4
    up = y.up.to_numpy(dtype=float)
    # One Fisher scoring step at even odds for a weak directional signal.
    direction = expit(4 * (xt @ _ridge(x, up - 0.5, penalty)))

    # Estimate conditional scale in log space, then learn residual quantiles
    # empirically. A common multiplicative bias in scale cancels on rescaling.
    move = y.move.to_numpy()
    shrink = n * np.full(v.shape[1], 0.04 * np.sqrt(h))
    shrink[0] = 0
    vol = _ridge(v, np.log(np.maximum(np.abs(move), 1e-5)), shrink)
    scale = np.exp(np.clip(v @ vol, -12, 0))
    future = np.exp(np.clip(vt @ vol, -12, 0))
    standardized = move / scale
    beta = _ridge(x, standardized.clip(-8, 8), 3 * penalty)
    mean = future * (xt @ beta)
    lo, hi = np.quantile(standardized - x @ beta, [0.1, 0.9])

    # Share activity coefficients between upper and lower events. A separate
    # signed component shifts their log odds equally in opposite directions.
    pump, dump = y[["pump", "dump"]].to_numpy(dtype=float).T
    rate = (pump + dump) / 2
    risk = np.zeros(v.shape[1])
    risk[0] = np.log((rate.sum() + 1) / (n - rate.sum() + 1))
    reg = shrink / 15
    reg[0] = 0.1
    for _ in range(6):
        p = expit(v @ risk)
        info = v.T @ (v * (p * (1 - p))[:, None])
        risk += np.linalg.solve(info + np.diag(reg), v.T @ (rate - p) - reg * risk)
    p = expit(v @ risk)
    # One scoring step for the more weakly identified asymmetry.
    info = x.T @ (x * (p * (1 - p))[:, None])
    skew = np.linalg.solve(info + np.diag(0.12 * penalty), x.T @ ((pump - dump) / 2))
    common, shift = vt @ risk, xt @ skew
    return np.column_stack([
        direction, mean, mean + lo * future, mean + hi * future,
        expit(common + shift), expit(common - shift),
    ])
