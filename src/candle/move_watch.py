"""Monthly, independent probabilities of crossing upper and lower BTC barriers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data.validate import iso
from .direction import _logit, _monthly_splits

# A fixed operating point for every horizon. Flags can coexist, since price
# can cross both barriers. Even at the trigger, misses can greatly outnumber hits.
TRIGGER = 0.20
SIDES = ("pump", "dump")


def predictors(bars: pd.DataFrame) -> np.ndarray:
    """Ranges and moves through the observed close, plus the UTC clock."""
    spread = np.log(bars.high / bars.low)
    log_price = np.log(bars.close)
    clock = bars.index.hour * (2 * np.pi / 24)
    return np.column_stack([
        *(np.log(spread.rolling(n).mean().clip(lower=1e-6)) for n in (1, 6, 24, 168)),
        *(log_price.diff(n) for n in (1, 4, 24)),
        np.sin(clock), np.cos(clock), bars.index.dayofweek >= 5,
    ])


def replay(
    times: pd.DatetimeIndex, features: np.ndarray, outcomes: np.ndarray,
    usable: np.ndarray, hours: int,
) -> np.ndarray:
    """NaN means the classifier abstained. The final row needs no future bar."""
    valid = np.isfinite(features).all(axis=1)
    predictions = np.full((len(times), 2), np.nan)
    # A month can start with a missing hour. The split uses the full grid,
    # eligibility requires every future hour only for training and scoring.
    for fit, test in _monthly_splits(times, valid, np.where(usable, 1., np.nan), hours):
        y = outcomes[fit]
        if len(fit) < 180 * 24 or np.minimum(y.sum(axis=0), (~y).sum(axis=0)).min() < 20:
            continue
        for i in range(2):
            predictions[test, i] = _logit(features[fit], y[:, i].astype(float), features[test], ridge=0.005)
    return predictions


def score(probability: np.ndarray, outcome: np.ndarray) -> dict:
    """Report both meanings of 'false alarm' with their actual denominators."""
    fired = probability >= TRIGGER
    hits = int((fired & outcome).sum())
    alarms, events = int(fired.sum()), int(outcome.sum())
    false = alarms - hits
    negatives = len(outcome) - events
    return {
        "n": len(outcome), "events": events, "alerts": alarms, "hits": hits,
        "false_alarms": false, "missed": events - hits,
        "hit_rate": hits / alarms if alarms else None,
        "false_share": false / alarms if alarms else None,
        "false_alarm_rate": false / negatives if negatives else None,
        "recall": hits / events if events else None,
        "event_rate": events / len(outcome) if len(outcome) else None,
        "brier": float(np.mean((probability - outcome) ** 2)) if len(outcome) else None,
    }


def record(
    times: pd.DatetimeIndex, predictions: np.ndarray, outcomes: np.ndarray,
    usable: np.ndarray, hours: int,
) -> dict | None:
    """Evaluate only disjoint, fixed UTC windows after the first monthly fit."""
    use = usable & np.isfinite(predictions).all(axis=1) & (times.hour % hours == 0)
    if not use.any():
        return None
    return {
        "start": iso(times[use][0]), "end": iso(times[use][-1]),
        **{side: score(predictions[use, i], outcomes[use, i]) for i, side in enumerate(SIDES)},
    }
