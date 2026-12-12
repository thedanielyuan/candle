"""Experimental hourly close forecasts, kept separate from the daily ensemble.

At each UTC month boundary, fit one logistic regression per horizon on up to
two years of *completed* returns. Historical forecasts use the same fitting
clock and features as live forecasts. The regime is descriptive only. The
interval forecasts use their own rolling, volatility-adjusted return history.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from .core import check_time_index, utc_timestamp
from .data.validate import iso

MODEL = "hourly_logit_v1"
HORIZONS = (1, 4, 24)
CONFIDENCE = 0.60
_HOUR = pd.Timedelta(hours=1)
_WEEK = 7 * 24
_MIN_TRAIN = 90 * 24
_TEST_START = utc_timestamp("2021-01-01")
_COLUMNS = ["open", "high", "low", "close", "volume", "taker_buy_volume"]


def _bars(hourly: pd.DataFrame, as_of: Any) -> pd.DataFrame | None:
    if not set(_COLUMNS).issubset(hourly.columns) or not hourly.columns.is_unique:
        return None  # The fallback venue does not publish buyer-initiated volume.
    check_time_index(hourly.index, what="btc_1h index")
    cutoff = utc_timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    if pd.isna(cutoff):
        raise ValueError("as_of must be a valid timestamp")
    bars = hourly.loc[:cutoff - _HOUR, _COLUMNS].astype(float)
    # A missing latest taker reading cannot invalidate earlier research rows.
    if len(bars) < _MIN_TRAIN:
        return None
    if (bars.index.asi8 % _HOUR.value).any():
        raise ValueError("btc_1h timestamps must be aligned to the hour")
    o, hi, lo, c, volume, buy = bars.to_numpy().T
    valid = (
        np.isfinite(bars.iloc[:, :5].to_numpy()).all(axis=1)
        & (lo > 0) & (lo <= np.minimum(o, c)) & (hi >= np.maximum(o, c)) & (volume > 0)
    )
    bars.loc[~valid, :] = np.nan
    bars.loc[~((buy >= 0) & (buy <= volume)), "taker_buy_volume"] = np.nan
    bars.index = bars.index + _HOUR  # the raw index stamps the open
    return bars.asfreq("h")  # never join opposite sides of an outage


def _features(bars: pd.DataFrame, log_price: pd.Series) -> tuple[np.ndarray, pd.Series, str]:
    """Seven predictors at each close, a fast scale and the latest market description."""
    sigma = log_price.diff().rolling(_WEEK).std()
    volume, buy = bars.volume, bars.taker_buy_volume
    x = np.column_stack([
        *(log_price.diff(h) / (np.sqrt(h) * sigma) for h in HORIZONS),
        buy / volume,
        buy.rolling(4).sum() / volume.rolling(4).sum(),
        np.log(volume / volume.rolling(_WEEK).mean()),
        (bars.close - bars.low) / (bars.high - bars.low),
    ])
    spread = np.log(bars.high / bars.low)
    fast, day, week = (spread.rolling(n).mean() for n in (6, 24, _WEEK))
    scale = (fast + day + week) / 3
    if day.iloc[-1] >= 1.5 * week.iloc[-1]:
        regime = "High volatility"
    elif x[-1, 2] >= 1:
        regime = "Bullish"
    elif x[-1, 2] <= -1:
        regime = "Bearish"
    else:
        regime = "Sideways"
    return x, scale.where(scale > 0), regime


def _logit(train: np.ndarray, up: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Newton steps on mean logistic loss plus 0.05 times the squared slopes."""
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std < 1e-12] = 1.0

    def design(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(x)), np.clip((x - mean) / std, -5, 5)])

    x = design(train)
    penalty = np.eye(x.shape[1]) * (0.1 * len(x))
    penalty[0, 0] = 0  # unpenalized intercept
    beta = np.zeros(x.shape[1])
    for _ in range(6):
        p = expit(x @ beta)
        hessian = x.T @ (x * (p * (1 - p))[:, None]) + penalty
        beta += np.linalg.solve(hessian, x.T @ (up - p) - penalty @ beta)
    return expit(design(test) @ beta)


def _walk_forward(
    times: pd.DatetimeIndex, x: np.ndarray, move: np.ndarray, hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Issue predictions without requiring or using the test rows' future prices."""
    p = np.full(len(times), np.nan)
    baseline = np.full(len(times), np.nan)
    valid = np.isfinite(x).all(axis=1)
    complete = valid & np.isfinite(move)
    first = min(times[-1], max(times[0], _TEST_START)).normalize().replace(day=1)
    for start in pd.date_range(first, times[-1], freq="MS"):
        # An origin at start - hours is eligible: its last label closes at start.
        left = times.searchsorted(start - pd.DateOffset(years=2))
        right = times.searchsorted(start - hours * _HOUR, side="right")
        fit = np.flatnonzero(complete[left:right]) + left
        if len(fit) < _MIN_TRAIN:
            continue
        begin = times.searchsorted(start)
        end = times.searchsorted(start + pd.offsets.MonthBegin())
        test = np.flatnonzero(valid[begin:end]) + begin
        if not len(test):
            continue
        up = (move[fit] > 0).astype(float)
        baseline[test] = up.mean()
        p[test] = _logit(x[fit], up, x[test])
    return p, baseline


def _intervals(move: pd.Series, scale: pd.Series, hours: int) -> tuple[np.ndarray, np.ndarray]:
    """Paired adaptive and unscaled central 80% log-return intervals.

    Shift by the full horizon before rolling, so even an outcome that matures
    during the current month enters the sample only at its closing hour.
    """
    matured = move.where(scale.notna()).shift(hours)
    standardized = matured / scale.shift(hours)

    def bounds(values: pd.Series) -> np.ndarray:
        history = values.rolling(90 * 24, min_periods=30 * 24)
        return np.column_stack([history.quantile(0.10), history.quantile(0.90)])

    return bounds(standardized) * scale.to_numpy()[:, None], bounds(matured)


def _interval_score(interval: np.ndarray, actual: np.ndarray) -> float:
    """Central 80% interval score in log-return units. Smaller is better."""
    lo, hi = interval.T
    miss = np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)
    return float(np.mean(hi - lo + 10 * miss))


def reliability(prob: np.ndarray, up: np.ndarray) -> list[dict]:
    """Observed frequencies by forecast probability. The outer bins match the signal rule."""
    prob, up = np.asarray(prob, dtype=float), np.asarray(up, dtype=float)
    bucket = np.select(
        [prob <= 0.40, prob < 0.45, prob < 0.50, prob < 0.55, prob < 0.60],
        [0, 1, 2, 3, 4], default=5,
    )
    rows = []
    for i, label in enumerate(("≤40%", "40–45%", "45–50%", "50–55%", "55–60%", "≥60%")):
        use = (bucket == i) & np.isfinite(prob) & np.isfinite(up)
        if use.any():
            rows.append({
                "bucket": label, "n": int(use.sum()),
                "mean_prob_up": float(prob[use].mean()), "observed_up": float(up[use].mean()),
            })
    return rows


def _score_rows(
    times: pd.DatetimeIndex, hours: int, move: np.ndarray, p: np.ndarray,
    interval: np.ndarray, unscaled: np.ndarray,
) -> np.ndarray:
    # Fixed UTC boundaries give disjoint returns and a stable sample as the clock advances.
    return (
        (times >= _TEST_START) & (times.hour % hours == 0)
        & np.isfinite(move) & np.isfinite(p)
        & np.isfinite(interval).all(axis=1) & np.isfinite(unscaled).all(axis=1)
    )


def _backtest(
    times: pd.DatetimeIndex, hours: int, move: np.ndarray, p: np.ndarray, baseline: np.ndarray,
    reversal: np.ndarray, interval: np.ndarray, unscaled: np.ndarray,
) -> dict | None:
    use = _score_rows(times, hours, move, p, interval, unscaled)
    if not use.any():
        return None
    actual, prob = move[use], p[use]
    up = (actual > 0).astype(float)
    nonflat = actual != 0
    if not nonflat.any():
        return None
    hit = np.where(prob == 0.5, 0.5, (prob > 0.5) == up)
    signal = nonflat & ((prob >= CONFIDENCE) | (prob <= 1 - CONFIDENCE))
    lo, hi = interval[use].T
    ref_lo, ref_hi = unscaled[use].T
    stamps = times[use]
    return {
        "start": iso(stamps[0]), "end": iso(stamps[-1]), "n": len(stamps),
        "n_direction": int(nonflat.sum()),
        "hit_rate": float(hit[nonflat].mean()),
        "always_up_hit_rate": float(up[nonflat].mean()),
        "reversal_hit_rate": float((reversal[use] == up)[nonflat].mean()),
        "signal_n": int(signal.sum()),
        "signal_hit_rate": float(hit[signal].mean()) if signal.any() else None,
        "brier": float(np.mean((prob - up) ** 2)),
        "baseline_brier": float(np.mean((baseline[use] - up) ** 2)),
        "reliability": reliability(prob, up),
        "coverage_80": float(np.mean((lo <= actual) & (actual <= hi))),
        "baseline_coverage_80": float(np.mean((ref_lo <= actual) & (actual <= ref_hi))),
        "mean_width_pct": float(100 * np.mean(np.exp(hi) - np.exp(lo))),
        "interval_score": _interval_score(interval[use], actual),
        "baseline_interval_score": _interval_score(unscaled[use], actual),
    }


def _signal(prob: float) -> str:
    if prob >= CONFIDENCE:
        return "Up"
    if prob <= 1 - CONFIDENCE:
        return "Down"
    return "No clear signal"


def forecast_direction(hourly: pd.DataFrame, *, as_of: Any = None) -> dict | None:
    """Return experimental forecasts from the latest completed hour, or None.

    The source is the open-stamped raw btc_1h table. All three horizons need
    sufficient history and complete current features. Missing hours stay missing.

    lo_80 and hi_80 are adaptive price levels in the same quote currency as
    origin_price. baseline_lo_80 and baseline_hi_80 use the same completed returns
    without rescaling. Backtest interval scores use log returns. mean_width_pct
    is the average full interval width as a percentage of the origin price.
    Probabilities, hit rates and coverage are fractions between zero and one.
    """
    return _run(hourly, as_of, diagnostics=False)


def diagnose_direction(hourly: pd.DataFrame, *, as_of: Any = None) -> dict | None:
    """Offline only. Refit each historical forecast without one predictor group at a time.

    Positive delta_brier means the full model scored better. This diagnostic never
    changes model fitting or selects predictors for the forecast. There must be
    at least one completed test window per horizon.
    """
    return _run(hourly, as_of, diagnostics=True)


def _ablate(
    times: pd.DatetimeIndex, x: np.ndarray, hours: int, move: np.ndarray, p: np.ndarray, use: np.ndarray,
) -> dict:
    """Pair both fit and test rows, so dropping a sparse column cannot add examples."""
    groups = {"returns": (0, 1, 2), "buyer_share": (3, 4), "volume": (5,), "close_position": (6,)}
    missing = ~np.isfinite(x).all(axis=1)
    up = (move[use] > 0).astype(float)
    full_loss = (p[use] - up) ** 2
    rows = []
    for name, columns in groups.items():
        reduced = np.delete(x, columns, axis=1)
        reduced[missing] = np.nan
        pred, _ = _walk_forward(times, reduced, move, hours)
        loss = (pred[use] - up) ** 2
        rows.append({
            "group": name, "brier_without": float(loss.mean()),
            "delta_brier": float(np.mean(loss - full_loss)),
        })
    return {"hours": hours, "n": len(up), "brier": float(full_loss.mean()), "groups": rows}


def _run(hourly: pd.DataFrame, as_of: Any, *, diagnostics: bool) -> dict | None:
    bars = _bars(hourly, as_of)
    if bars is None:
        return None
    log_price = np.log(bars.close)
    x, scale, regime = _features(bars, log_price)
    if not np.isfinite(scale.iloc[-1]) or (not diagnostics and not np.isfinite(x[-1]).all()):
        return None
    times = bars.index
    origin, price = times[-1], float(bars.close.iloc[-1])
    rows = []
    for hours in HORIZONS:
        # A gap anywhere inside a path excludes that entire training or scoring label.
        previous = log_price.diff(hours).where(log_price.rolling(hours).count() == hours)
        future = previous.shift(-hours)
        move = future.to_numpy()
        reversal = previous.to_numpy() < 0
        p, baseline = _walk_forward(times, x, move, hours)
        if not diagnostics and not np.isfinite(p[-1]):
            return None
        interval, unscaled = _intervals(future, scale, hours)
        if diagnostics:
            use = _score_rows(times, hours, move, p, interval, unscaled)
            if not use.any():
                return None
            rows.append(_ablate(times, x, hours, move, p, use))
            continue
        low, high = (price * np.exp(interval[-1])).tolist()
        ref_low, ref_high = (price * np.exp(unscaled[-1])).tolist()
        if not (0 < low <= high < np.inf and 0 < ref_low <= ref_high < np.inf):
            return None
        rows.append({
            "hours": hours, "target_time": iso(origin + hours * _HOUR),
            "prob_up": float(p[-1]), "signal": _signal(p[-1]),
            "baseline_up": float(baseline[-1]), "reversal_up": bool(reversal[-1]),
            "lo_80": low, "hi_80": high,
            "baseline_lo_80": ref_low, "baseline_hi_80": ref_high,
            "backtest": _backtest(times, hours, move, p, baseline, reversal, interval, unscaled),
        })
    if diagnostics:
        return {"origin": iso(origin), "model": MODEL, "horizons": rows}
    return {
        "origin": iso(origin), "origin_price": price, "model": MODEL,
        "regime": regime, "horizons": rows,
    }
