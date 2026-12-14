"""Point-in-time, paired experiments for the hourly direction model.

Each experiment adds one numerical reading to a freshly fitted control on
exactly the same rows. These scores never change a live model or select inputs.
"""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .core import utc_timestamp
from .intelligence import SIGNALS, _time, valid_feature

log = logging.getLogger(__name__)
_INVALID = (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError)


def _history(path: Path, cutoff: pd.Timestamp) -> dict:
    """Keep real observations only. For identical receipt times the last line wins."""
    snapshots = {}
    try:
        with path.open("rb") as file:
            for line in file:
                try:
                    row = json.loads(line)
                    seen = _time(row["observed_at"])
                    if row["format"] == 1 and isinstance(row["signals"], dict) and seen <= cutoff:
                        snapshots[seen] = row["signals"]
                except _INVALID:
                    continue  # Includes a torn line from an interrupted refresh.
    except OSError as exc:
        log.debug("No market observations available: %s", exc)
    return snapshots


def _joined(times: pd.DatetimeIndex, snapshots: dict) -> dict[str, np.ndarray]:
    """Use the last whole snapshot available by each close, including missing readings."""
    columns = {k: np.full(len(times), np.nan) for k in SIGNALS}
    if not snapshots:
        return columns
    receipts = sorted(snapshots)
    positions = pd.DatetimeIndex(receipts).searchsorted(times, side="right") - 1
    lifetimes = {k: timedelta(minutes=ttl) for k, (_, _, ttl) in SIGNALS.items()}
    for i in np.flatnonzero(positions >= 0):
        close, seen = times[i], receipts[positions[i]]
        for key, item in snapshots[seen].items():
            if key not in SIGNALS:
                continue
            try:
                value = item["values"][SIGNALS[key][1]]
                if item.get("status", "ok") != "ok" or not valid_feature(key, value):
                    continue
                if key == "economic_calendar" and item["values"].get("complete") != 1:
                    continue
                stamp, check, expiry = (_time(item[k]) for k in ("as_of", "checked_at", "expires_at"))
                # The lower bound also limits the age of the check and receipt.
                # A long or forged expiry cannot extend the feed's declared TTL.
                if close - lifetimes[key] < stamp <= check <= seen <= close < expiry:
                    columns[key][i] = value
            except _INVALID:
                continue
    return columns


def _empty(h: int) -> dict:
    return {"hours": h, "n": 0, "base_brier": None, "extended_brier": None, "delta_brier": None}


def _paired(
    times: pd.DatetimeIndex, control: np.ndarray, treatment: np.ndarray, move: np.ndarray, h: int,
) -> dict:
    from . import direction

    base, _ = direction._walk_forward(times, control, move, h)
    extended, _ = direction._walk_forward(times, treatment, move, h)
    # UTC boundaries keep target windows disjoint. Only fully realised paths count.
    use = (
        (times >= direction._TEST_START) & (times.hour % h == 0)
        & np.isfinite(base) & np.isfinite(extended) & np.isfinite(move)
    )
    if not use.any():
        return _empty(h)
    higher = (move[use] > 0).astype(float)
    before = float(np.mean((base[use] - higher) ** 2))
    after = float(np.mean((extended[use] - higher) ** 2))
    return {
        "hours": h, "n": int(use.sum()), "base_brier": before,
        "extended_brier": after, "delta_brier": after - before,
    }


def evaluate_signals(path: Path, hourly: pd.DataFrame, *, as_of: Any) -> dict:
    """Replay archived signals offline. A negative Brier delta means lower error in this sample.

    Eligible hours count paired feature rows before checking target maturity.
    Monthly fits need 2,160 valid, matured training labels in the preceding two years.
    """
    from . import direction

    cutoff = utc_timestamp(as_of)
    snapshots = _history(path, cutoff)
    signals = {
        key: {"feature": feature, "eligible_hours": 0, "horizons": [_empty(h) for h in direction.HORIZONS]}
        for key, (_, feature, _) in SIGNALS.items()
    }
    result = {"observations": len(snapshots), "signals": signals}
    if not snapshots or hourly is None or hourly.empty:
        return result
    bars = direction._bars(hourly, cutoff)
    if bars is None:
        return result
    log_price = np.log(bars.close)
    features, _, _ = direction._features(bars, log_price)
    valid = np.isfinite(features).all(axis=1)
    moves = {
        h: log_price.diff(h).where(log_price.rolling(h).count() == h).shift(-h).to_numpy()
        for h in direction.HORIZONS
    }
    for key, extra in _joined(bars.index, snapshots).items():
        paired = valid & np.isfinite(extra)
        count = int(paired.sum())
        signals[key]["eligible_hours"] = count
        if count <= direction._MIN_TRAIN:
            continue  # At least one additional hour is needed for a test prediction.
        control = features.copy()
        control[~paired] = np.nan
        treatment = np.column_stack([control, extra])
        signals[key]["horizons"] = [
            _paired(bars.index, control, treatment, move, h) for h, move in moves.items()
        ]
    return result
