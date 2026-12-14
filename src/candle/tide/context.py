"""Read-only BTC direction scores grouped by which context was visible at the close."""
from __future__ import annotations

import numpy as np
import pandas as pd

from candle.config import Settings
from candle.core import utc_index, utc_timestamp
from candle.intel_eval import _history, _joined
from candle.intelligence import SIGNALS
from .forward import _read
from .frame import COLUMNS, HOUR, SHORT, _closed
from .law import MODEL


def _scores(loss: np.ndarray, eligible: np.ndarray, hours: int) -> dict:
    selected = loss[eligible & np.isfinite(loss)]
    brier = float(selected.mean()) if selected.size else None
    return {
        "hours": hours, "n": int(selected.size), "brier": brier,
        "base_brier": .25 if selected.size else None,
        "delta_brier": brier - .25 if selected.size else None,
    }


def evaluate_context(settings: Settings, hourly: pd.DataFrame, *, as_of) -> dict:
    """Score existing issues only. The signal value never enters a forecast."""
    cutoff = utc_timestamp(as_of)
    if pd.isna(cutoff):
        raise ValueError("Missing context evaluation time")
    snapshots = _history(settings.artifacts_dir / "intelligence.jsonl", cutoff)
    _, log = _read(settings.artifacts_dir / "tide.jsonl")
    records = [r for r in log if r["model"] == MODEL and r["issued_at"] <= cutoff]
    # An offline review must not choose its fit from a later on-disk snapshot.
    total = len(records)
    fit = records[-1].get("fit_sha256") if records else None
    records = [r for r in records if r.get("fit_sha256") == fit]
    origins = utc_index([r["origin"] for r in records])
    reference = np.array([r["btc"]["price"] for r in records], dtype=float)

    close = pd.Series(index=origins[:0], dtype=float)
    if records and hourly is not None and not hourly.empty and set(COLUMNS) <= set(hourly):
        end = min(cutoff.floor("h"), origins[-1] + max(SHORT) * HOUR)
        grid = pd.date_range(origins[0], end, freq="h")
        # An unrelated duplicate in a forming or future bar cannot invalidate a past window.
        close = _closed(hourly.loc[hourly.index.isin(grid - HOUR)], grid).close
    matches = np.isclose(close.reindex(origins).to_numpy(), reference, rtol=1e-12, atol=0)
    losses = {}
    for h in SHORT:
        # Require each intervening bar, even though the target uses only the terminal close.
        complete = close.where(close.rolling(h).count() == h)
        actual = complete.shift(-h).reindex(origins).to_numpy()
        p = np.array([r["btc"]["windows"][str(h)]["prob_up"] for r in records], dtype=float)
        use = (origins.hour % h == 0) & np.isfinite(actual)
        losses[h] = np.where(use, (p - (actual > reference)) ** 2, np.nan)

    signals = {}
    for key, readings in _joined(origins, snapshots).items():
        eligible = matches & np.isfinite(readings)
        signals[key] = {
            "feature": SIGNALS[key][1], "eligible_hours": int(eligible.sum()),
            "horizons": [_scores(losses[h], eligible, h) for h in SHORT],
        }
    return {
        "model": MODEL, "as_of": cutoff.isoformat(), "observations": len(snapshots),
        "issued": len(records), "fit_sha256": fit, "other_fits": total - len(records), "signals": signals,
        "comparison": (
            "BTC Brier score for Tide's issued probability of a strictly higher close minus "
            "0.25 for even odds. Negative values favor Tide on these dates. Grouping by signal "
            "availability cannot establish whether using that signal would improve forecasts."
        ),
        "eligibility": (
            "Only the most recent on-time fit as of the review is included. "
            "Eligible hours have an on-time issue, a matching BTC close and a valid reading "
            "available by that close. Scores use complete, non-overlapping windows aligned "
            "to midnight UTC at each horizon. The same issue can appear in several groups."
        ),
    }
