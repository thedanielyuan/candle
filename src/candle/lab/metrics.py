"""Frozen contest scores with percentile intervals over whole UTC weeks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .frame import validate


def score(y: pd.DataFrame, a: np.ndarray) -> dict:
    """Score aligned non-overlapping forecasts. Each interval is [point, low, high].

    Flat closes count as up=0 for probability scoring and incur trading costs.
    Only direction hits and their confidence bands exclude them. Report no
    interval if the relevant denominator has support in fewer than two weeks.
    """
    p, mean, lo, hi, p_pump, p_dump = validate(a, len(y)).T
    move, up, pump, dump = y[["move", "up", "pump", "dump"]].to_numpy(dtype=float).T
    if not np.isfinite([move, up, pump, dump]).all():
        raise ValueError("Expected completed labels")

    monday = pd.Timestamp("2020-01-06", tz="UTC")
    weeks, week = np.unique((y.index - monday).days // 7, return_inverse=True)
    k = len(weeks)
    # Row zero uses every week once. All metrics share the same 500 draws.
    weights = np.ones((501, k))
    if k:
        rng = np.random.default_rng(20261213)
        weights[1:] = rng.multinomial(k, np.full(k, 1 / k), size=500)

    def interval(sums, counts):
        if not counts.any():
            return [None, None, None]
        totals = weights @ counts
        valid = totals > 0
        estimates = sums[valid] / totals[valid]
        bounds = [None, None]
        if np.count_nonzero(counts) >= 2:
            bounds = np.quantile(estimates[1:], [.025, .975]).tolist()
        return [float(estimates[0]), *bounds]

    def weekly(values):
        return np.bincount(week, weights=values, minlength=k)

    all_rows = np.ones(len(y), dtype=bool)

    def average(values, mask=all_rows):
        return interval(weights @ weekly(values * mask), weekly(mask))

    # ECE needs the absolute gap *after* pooling each resampled 5% bin.
    bins = np.searchsorted(np.arange(1, 20) / 20, p, side="right")
    gaps = np.bincount(20 * week + bins, weights=up - p, minlength=20 * k)
    ece = np.abs(weights @ gaps.reshape(k, 20)).sum(axis=1)

    nonflat = move != 0
    hit = np.where(p == .5, .5, (p > .5) == up)
    confidence = np.maximum(p, 1 - p)
    trade = confidence >= .6
    assigned = np.where(up == 1, p, 1 - p)
    result = {
        "n": len(y),
        "accuracy": average(hit, nonflat),
        "brier": average((p - up) ** 2),
        "logloss": average(-np.log(assigned.clip(min=1e-15))),
        "ece": interval(ece, weekly(all_rows)),
        "mae": average(np.abs(mean - move)),
        "coverage": average((lo <= move) & (move <= hi)),
        "risk_brier": average(((p_pump - pump) ** 2 + (p_dump - dump) ** 2) / 2),
        "trades": int(trade.sum()),
        "net": average(np.where(p > .5, move, -move) - .002, trade),
        "bands": [],
    }
    for left, right in ((.5, .55), (.55, .6), (.6, np.inf)):
        mask = nonflat & (confidence >= left) & (confidence < right)
        result["bands"].append({
            "n": int(mask.sum()),
            "accuracy": average(hit, mask),
            "confidence": float(confidence[mask].mean()) if mask.any() else None,
        })

    for name, prob, event in (("pump", p_pump, pump), ("dump", p_dump, dump)):
        alert = prob >= .2
        result[f"{name}_alerts"] = int(alert.sum())
        result[f"{name}_hit"] = average(event, alert)
        result[f"{name}_false"] = average(1 - event, alert)
        result[f"{name}_fpr"] = average(alert, event == 0)
        result[f"{name}_recall"] = average(alert, event == 1)
    return result
