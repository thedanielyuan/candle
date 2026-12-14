"""Score complete forecasts without fitting anything to outcomes.

All rates (including MAPE) and skills are fractions. Skill is one minus the ratio
of aggregate losses on the same rows. Probability baselines are supplied by the
forecaster and must have been estimated before the test period. Rank statistics
(AP and ROC AUC) require both classes and are descriptive only.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

_PRICES = ("price", "actual", "median", "lo_80", "hi_80")
_PROBS = ("prob_up", "prob_pump", "prob_dump", "baseline_up", "baseline_pump", "baseline_dump")
_FLAGS = ("pump", "dump", "warn_pump", "warn_dump")
EITHER_FIELDS = ("prob_either", "baseline_either", "warn_either")
_SIGNALS = ("Up", "Down", "No clear signal")
_MIN_BLOCKS = 12
_SEED = 1729


def _validate(frame: pd.DataFrame, hours: int) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Never silently drop bad forecasts, skip missing outcomes or count overlapping windows."""
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("forecast origins must be timezone-aware timestamps")
    times = frame.index.tz_convert("UTC")
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("forecast origins must be complete, distinct and increasing")
    if not times.equals(times.floor("h")) or ((times[1:] - times[:-1]) % pd.Timedelta(hours=hours)).any():
        raise ValueError("origins must be on a non-overlapping hourly grid at the forecast horizon")

    if not frame.columns.is_unique:
        raise ValueError("duplicate forecast columns")
    values = {}
    either = any(k in frame for k in EITHER_FIELDS)
    probabilities = (*_PROBS, "prob_either", "baseline_either") if either else _PROBS
    flags = (*_FLAGS, "warn_either") if either else _FLAGS
    for key in (*_PRICES, *probabilities, *flags):
        if key not in frame:
            raise ValueError(f"missing forecast column {key}")
        if pd.api.types.is_complex_dtype(frame[key]) or (key in _PRICES and pd.api.types.is_bool_dtype(frame[key])):
            raise ValueError(f"{key} must contain real numeric values")
        col = frame[key].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(col).all():
            raise ValueError(f"{key} must be complete and finite")
        if key in _PRICES and (col <= 0).any():
            raise ValueError(f"{key} must be positive")
        if key in probabilities and ((col < 0) | (col > 1)).any():
            raise ValueError(f"{key} must be a probability")
        if key in flags and not ((col == 0) | (col == 1)).all():
            raise ValueError(f"{key} must be binary")
        values[key] = col.astype(bool) if key in flags else col
    if either:
        if not np.array_equal(values["warn_either"], values["prob_either"] >= 0.5):
            raise ValueError("warn_either requires prob_either >= 0.5")
        values["either"] = values["pump"] | values["dump"]
    if (values["median"] < values["lo_80"]).any() or (values["median"] > values["hi_80"]).any():
        raise ValueError("forecast must satisfy lo_80 <= median <= hi_80")
    if "signal" in frame and not frame["signal"].isin(_SIGNALS).all():
        raise ValueError(f"signal must be one of {_SIGNALS}")
    return times, values


class _Blocks:
    """Resample contiguous UTC blocks once and share the draws across all comparisons.

    Sums by block are sufficient for means, skills and conditional rates. Each
    bootstrap draw samples entire blocks, including abstentions, with replacement.
    Recompute every denominator on that draw, even when gaps make block sizes differ.
    """

    def __init__(self, times: pd.DatetimeIndex, hours: int, resamples: int):
        length = max(7 * 24, 2 * hours)
        offsets = (times - times[0]) // pd.Timedelta(hours=length) if len(times) else []
        bins, self.groups = np.unique(offsets, return_inverse=True)
        n = len(bins)
        draws = resamples if n >= _MIN_BLOCKS else 0
        self.info = {
            "method": "paired percentile bootstrap of contiguous UTC blocks from first origin",
            "block_hours": length, "blocks": n, "min_blocks": _MIN_BLOCKS,
            "confidence": 0.95, "resamples": draws, "seed": _SEED,
        }
        self.weights = None
        if draws:
            rng = np.random.default_rng(_SEED)
            self.weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)

    def _interval(self, num: np.ndarray, den: np.ndarray) -> list[float] | None:
        if self.weights is None:
            return None
        counts = np.bincount(self.groups, weights=den)
        if np.count_nonzero(counts) < _MIN_BLOCKS:
            return None
        denominators = self.weights @ counts
        valid = denominators > 0
        if valid.mean() < 0.95:
            return None
        numerators = self.weights @ np.bincount(self.groups, weights=num)
        low, high = np.quantile(numerators[valid] / denominators[valid], (0.025, 0.975))
        if np.isclose(low, high, rtol=1e-12, atol=1e-15):
            return None  # Degenerate resamples give no useful uncertainty estimate.
        return [float(low), float(high)]

    def add(self, out: dict, key: str, num: np.ndarray, den: np.ndarray | None = None) -> None:
        """Add an empirical mean or ratio of sums and its paired confidence interval."""
        if den is None:
            den = np.ones(len(num))
        total = den.sum()
        out[key] = float(num.sum() / total) if total else None
        out.setdefault("ci95", {})[key] = self._interval(num, den)


def _probabilities(blocks: _Blocks, event: np.ndarray, prob: np.ndarray, baseline: np.ndarray) -> dict:
    mixed = event.any() and not event.all()
    out = {
        "events": int(event.sum()),
        "average_precision": float(average_precision_score(event, prob)) if mixed else None,
        "auc": float(roc_auc_score(event, prob)) if mixed else None,
    }
    loss, base = (prob - event) ** 2, (baseline - event) ** 2
    blocks.add(out, "rate", event)
    blocks.add(out, "mean_probability", prob)
    blocks.add(out, "baseline_probability", baseline)
    blocks.add(out, "brier", loss)
    blocks.add(out, "baseline_brier", base)
    blocks.add(out, "brier_skill", base - loss, base)
    return out


def _direction(blocks: _Blocks, x: dict) -> dict:
    higher = x["actual"] > x["price"]
    moved = x["actual"] != x["price"]
    p = x["prob_up"]
    hit = np.where(p == 0.5, 0.5, (p > 0.5) == higher)
    out = _probabilities(blocks, higher, p, x["baseline_up"])
    out.update(n=len(p), nonflat=int(moved.sum()), flat=int((~moved).sum()), up=int(higher.sum()),
               tied=int((p == 0.5).sum()), even_accuracy=0.5, even_brier=0.25)
    blocks.add(out, "accuracy", hit)
    blocks.add(out, "nonflat_accuracy", hit * moved, moved)
    blocks.add(out, "always_up", higher)
    blocks.add(out, "accuracy_gain", hit - higher)
    blocks.add(out, "brier_skill_vs_even", 1 - 4 * (p - higher) ** 2)
    return out


def _prices(blocks: _Blocks, x: dict) -> dict:
    actual, lo, hi = x["actual"], x["lo_80"], x["hi_80"]
    error, naive = abs(x["median"] - actual), abs(x["price"] - actual)
    # Central 80% Winkler score, with a 2/0.2 penalty per unit outside the range.
    miss = np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)
    out = {
        "mdape": float(np.median(error / actual)) if len(actual) else None,
        "no_change_mdape": float(np.median(naive / actual)) if len(actual) else None,
    }
    blocks.add(out, "mae", error)
    blocks.add(out, "no_change_mae", naive)
    blocks.add(out, "mae_skill", naive - error, naive)
    blocks.add(out, "mape", error / actual)
    blocks.add(out, "no_change_mape", naive / actual)
    blocks.add(out, "coverage_80", miss == 0)
    blocks.add(out, "width_80", hi - lo)
    blocks.add(out, "interval_score_80", hi - lo + 10 * miss)
    return out


def _warning(blocks: _Blocks, x: dict, side: str) -> dict:
    event, alert = x[side], x["warn_" + side]
    hit, false = event & alert, ~event & alert
    out = _probabilities(blocks, event, x["prob_" + side], x["baseline_" + side])
    out.update(alerts=int(alert.sum()), hits=int(hit.sum()), false_alarms=int(false.sum()),
               misses=int((event & ~alert).sum()))
    blocks.add(out, "alert_rate", alert)
    blocks.add(out, "precision", hit, alert)
    blocks.add(out, "recall", hit, event)
    blocks.add(out, "false_alarm_rate", false, ~event)
    blocks.add(out, "false_share", false, alert)
    return out


def _signals(blocks: _Blocks, frame: pd.DataFrame, higher: np.ndarray) -> dict:
    signal = frame["signal"].to_numpy() if "signal" in frame else np.full(len(frame), "")
    up, down = signal == "Up", signal == "Down"
    called = up | down
    hit = (up & higher) | (down & ~higher)
    out = {"calls": int(called.sum()), "up": int(up.sum()), "down": int(down.sum()), "hits": int(hit.sum())}
    blocks.add(out, "coverage", called)
    blocks.add(out, "precision", hit, called)
    blocks.add(out, "always_up", called & higher, called)
    blocks.add(out, "accuracy_gain", hit.astype(float) - (called & higher), called)
    return out


def _sections(frame: pd.DataFrame, x: dict, blocks: _Blocks) -> dict:
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            sections = {
                "direction": _direction(blocks, x),
                "price": _prices(blocks, x),
                "pump": _warning(blocks, x, "pump"),
                "dump": _warning(blocks, x, "dump"),
                "signal": _signals(blocks, frame, x["actual"] > x["price"]),
            }
            if "either" in x:
                sections["either"] = _warning(blocks, x, "either")
            return sections
    except FloatingPointError as exc:
        raise ValueError("forecast values outside the numerical range for scoring") from exc


def issued_summary(frame: pd.DataFrame) -> dict:
    """Descriptive scores over all issued hours. Windows may overlap, so no CIs."""
    times, x = _validate(frame, 1)
    sections = _sections(frame, x, _Blocks(times, 1, 0))

    def select(section, *keys):
        return {k: sections[section][k] for k in keys}

    warning = ("events", "alerts", "hits", "false_alarms", "precision", "recall", "brier")
    summary = {
        "n": len(frame),
        **select("direction", "accuracy", "always_up", "brier"),
        **select("price", "mae", "no_change_mae", "mape", "coverage_80"),
        "pump": select("pump", *warning),
        "dump": select("dump", *warning),
        "signal": select("signal", "calls", "hits", "coverage", "precision"),
    }
    if "either" in sections:
        summary["either"] = select("either", *warning)
    return summary


def evaluate(frame: pd.DataFrame, hours: int, *, resamples: int = 2000) -> dict:
    """Return strictly JSON-compatible scores for one instrument and one horizon.

    Index by forecast origin with timezone. A gap can omit one or more full windows.
    Price columns are positive levels in common units. Up means actual > price and
    flats count as non-up. Direction p=0.5 gets half credit. Optional signals are
    scored only on explicit Up/Down calls. Pump and dump may both occur. When
    the three EITHER_FIELDS are present, either side touching counts once. The
    issued union probability must reflect joint risk and its alert cutoff is 0.5.

    CIs are marginal and approximate. Short-range dependence is preserved within
    blocks. Unsupported ratios, one-class rankings and unreliable intervals are
    returned as None. Set resamples=0 to skip uncertainty estimation.
    """
    if not isinstance(hours, Integral) or isinstance(hours, bool) or hours <= 0:
        raise ValueError("hours must be a positive integer")
    if not isinstance(resamples, Integral) or isinstance(resamples, bool) or resamples < 0:
        raise ValueError("resamples must be a nonnegative integer")
    hours = int(hours)
    times, x = _validate(frame, hours)
    blocks = _Blocks(times, hours, int(resamples))
    return {
        "hours": hours, "n": len(frame),
        "first_origin": times[0].strftime("%Y-%m-%dT%H:%M:%SZ") if len(times) else None,
        "last_origin": times[-1].strftime("%Y-%m-%dT%H:%M:%SZ") if len(times) else None,
        "uncertainty": blocks.info,
        **_sections(frame, x, blocks),
    }
