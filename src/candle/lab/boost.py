"""Shallow boosted trees with separate models for activity and direction."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


def _features(frame: pd.DataFrame, h: int) -> np.ndarray:
    """Add changes in range without estimating statistics on the forecast batch."""
    cols = [frame.to_numpy(dtype=float)]
    if {"s1", "s6", "s24", "s168"} <= set(frame):
        fast = frame["s1" if h == 1 else "s6"]
        cols.extend([
            (fast / frame.s24.clip(lower=1e-8)).to_numpy()[:, None],
            (frame.s24 / frame.s168.clip(lower=1e-8)).to_numpy()[:, None],
        ])
    return np.ascontiguousarray(np.column_stack(cols))


def predict(train: pd.DataFrame, y: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Return direction, mean move, central 80% interval, and touch probabilities."""
    if test.empty:
        return np.empty((0, 6))

    x = _features(train, h)
    future = _features(test[train.columns], h)
    # Hourly rows share outcomes at longer horizons. Require broader leaves
    # and shrink estimates of signed effects more aggressively as overlap grows.
    overlap = np.sqrt(h)
    params = dict(
        max_depth=2, num_leaves=4, max_bin=31, min_data_in_leaf=int(320 * overlap),
        feature_fraction=0.65, feature_pre_filter=False, force_col_wise=True,
        num_threads=1, seed=203, deterministic=True, verbosity=-1, metric="None",
    )
    data = lgb.Dataset(x, params=params)

    def fit(target, objective, rounds, rate, penalty):
        # Reuse the feature bins across all five targets in this refit.
        data.set_label(np.asarray(target, dtype=float))
        model = lgb.train(
            dict(params, objective=objective, learning_rate=rate, lambda_l2=penalty),
            data, num_boost_round=rounds,
        )
        return model.predict(future, num_threads=1), model

    up, _ = fit(y.up, "binary", 32, .045 / np.sqrt(overlap), 100 * overlap)
    # A transformed magnitude target reduces the influence of isolated jumps.
    # Estimate asymmetric tails from empirical standardized training returns.
    move = y.move.to_numpy(dtype=float)
    magnitude, model = fit(np.sqrt(np.abs(move)), "regression", 44, .09, 80 * overlap)
    floor = max(np.mean(np.abs(move)) * .10, 1e-9)
    scale = np.maximum(magnitude**2, floor)
    train_scale = np.maximum(model.predict(x, num_threads=1)**2, floor)
    normalized = move / train_scale
    lower, upper = np.quantile(normalized, [.1, .9])
    mean, _ = fit(np.clip(normalized, -6, 6), "regression", 24, .035 / np.sqrt(overlap), 400 * overlap)

    # Share information across the two touch events. The common component
    # mostly tracks volatility. Give the noisier side difference less capacity.
    pump, dump = y.pump.to_numpy(float), y.dump.to_numpy(float)
    common, _ = fit((pump + dump) / 2, "cross_entropy", 52, .1, 12 * overlap)
    skew, _ = fit((pump - dump) / 2, "regression", 22, .04 / np.sqrt(overlap), 300 * overlap)
    return np.column_stack([
        np.clip(up, 1e-5, 1 - 1e-5), mean * scale, lower * scale, upper * scale,
        np.clip(common + skew, 1e-5, 1 - 1e-5), np.clip(common - skew, 1e-5, 1 - 1e-5),
    ])
