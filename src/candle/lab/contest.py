"""Frozen common walk-forward protocol. Candidate modules only receive the current split."""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .frame import BARRIERS, STEP, design, labels, training, validate
from .reference import baselines

CANDIDATES = ("boost", "sequence", "regime", "micro", "quantile", "barrier")
REFERENCES = ("coin", "persistence", "v1", "v2")
DEV = ("2023-01-01", "2026-01-01")
TEST = ("2026-01-01", "2026-12-01")


def predict(train, y, test, h, names):
    """No forward labels or earlier predictions are passed to learners."""
    forecasts = {}
    if set(REFERENCES).intersection(names):
        forecasts.update(baselines(train, y, test, h))
    for name in CANDIDATES:
        if name in names:
            model = importlib.import_module("." + name, __package__)
            forecasts[name] = validate(model.predict(train.copy(), y.copy(), test.copy(), h), len(test))
    return forecasts


def average(a, selection):
    d = sum(a[k] for k in selection["direction"]) / 2
    r = sum(a[k] for k in selection["risk"]) / 2
    d[:,0] = np.clip(.5 + selection["slope"] * (d[:,0] - .5), .001, .999)
    d[:,4:6] = r[:,4:6]
    return validate(d, len(d))


def select(y, forecasts):
    eligible = [k for k in forecasts if k not in ("coin", "persistence", "ensemble")]
    up = y.up.to_numpy()
    touches = y[["pump","dump"]].to_numpy()
    direction = sorted(eligible, key=lambda k: np.mean((forecasts[k][:,0]-up)**2))[:2]
    risk = sorted(eligible, key=lambda k: np.mean((forecasts[k][:,4:6]-touches)**2))[:2]
    deviation = sum(forecasts[k][:,0] for k in direction)/2 - .5
    slope = (deviation @ (up-.5)) / max(deviation @ deviation, 1e-12)
    return {"direction": direction, "risk": risk, "slope": float(np.clip(slope, 0, 1.5))}


def replay(hourly, partition, *, names=REFERENCES+CANDIDATES):
    start, end = (pd.Timestamp(s, tz="UTC") for s in partition)
    bars, x = design(hourly, end - STEP)
    if bars.index[-1] < end - STEP:
        raise ValueError("Incomplete partition")
    with threadpool_limits(limits=1):
        for h in BARRIERS:
            y = labels(bars, h)
            observed, predictions = [], {name: [] for name in names}
            for month in pd.date_range(start, end, freq="MS", inclusive="left"):
                fit, past = training(x, y, month, h)
                if len(fit) < 4320:
                    raise ValueError(f"Insufficient training history at {month}")
                grid = pd.date_range(month, month + pd.offsets.MonthBegin(), freq=f"{h}h", inclusive="left")
                test = x.reindex(grid.as_unit("ns")).dropna()
                if test.empty:
                    continue
                # Issue predictions before filtering labels for later gaps or partition boundaries.
                actual = y.loc[test.index]
                scored = actual.notna().all(axis=1)
                values = predict(fit, past, test, h, names)
                observed.append(actual.loc[scored])
                for name in names:
                    predictions[name].append(validate(values[name], len(test))[scored.to_numpy()])
            yield h, pd.concat(observed), {k: np.vstack(v) for k,v in predictions.items()}
