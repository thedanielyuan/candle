"""Hourly BTC price ranges and probabilities of touching either of two barriers.

At an hourly close, replay the last year's completed paths after scaling their log
moves to today's volatility. The terminal return gives a price forecast. The two
touch events use the highest high and lowest low during each path, so a reversal
can trigger both events even if the closing price hardly moves.

The closing ranges use these scenarios. For touches, two regularized classifiers
learn from completed paths when enough history is available. Both methods use
the same maturity cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import move_watch
from .core import check_time_index, utc_timestamp
from .data.validate import iso

# Each threshold is relative to the forecast origin price, in either direction.
WINDOWS = ((1, 0.01), (4, 0.02), (24, 0.05))
_HOUR = pd.Timedelta(hours=1)
_HISTORY = 365 * 24
_MIN_SAMPLES = 90 * 24
_TEST_DAYS = 365
_WEEK = 7 * 24
_OHLC = ["open", "high", "low", "close"]


def _bars(hourly: pd.DataFrame, as_of: Any) -> pd.DataFrame:
    """Return a bounded hourly grid indexed by close, with holes left as NaNs."""
    if not set(_OHLC).issubset(hourly.columns) or not hourly.columns.is_unique:
        raise ValueError("btc_1h needs open, high, low and close columns")
    check_time_index(hourly.index, what="btc_1h index")
    cutoff = utc_timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    if pd.isna(cutoff):
        raise ValueError("as_of must be a valid timestamp")
    bars = hourly.loc[:cutoff - _HOUR]
    if bars.empty:
        return bars

    # Limit both computation and the size of the grid if there is a long outage.
    span = (_TEST_DAYS * 24 + _HISTORY + _WEEK + max(h for h, _ in WINDOWS)) * _HOUR
    # Two years of training before the first 2021 test, plus a week of features.
    first = utc_timestamp("2019-01-01") - _WEEK * _HOUR
    bars = bars.loc[min(first, bars.index[-1] - span):]
    if (bars.index.asi8 % _HOUR.value).any():
        raise ValueError("btc_1h timestamps must be aligned to the hour")
    prices = bars[_OHLC].astype(float)
    o, hi, lo, c = prices.to_numpy().T
    valid = (
        np.isfinite(prices.to_numpy()).all(axis=1)
        & (lo > 0) & (lo <= np.minimum(o, c)) & (hi >= np.maximum(o, c))
    )
    if "volume" in bars:
        # Bitstamp can report flat zero-volume candles during outages.
        valid &= (bars["volume"] > 0).fillna(False).to_numpy(dtype=bool)
    prices.loc[~valid] = np.nan
    prices.index = prices.index + _HOUR
    return prices.asfreq("h")


def _volatility(bars: pd.DataFrame) -> np.ndarray:
    """Causal scale proxy giving equal weight to the last day and the last week."""
    spread = np.log(bars.high / bars.low)
    day = spread.rolling(24).mean()
    week = spread.rolling(_WEEK).mean()
    return ((day + week) / 2).where(day > 0).to_numpy()


@dataclass(frozen=True)
class _Paths:
    hours: int
    threshold: float
    scale: np.ndarray
    peak: np.ndarray
    trough: np.ndarray
    terminal: np.ndarray
    usable: np.ndarray


def _paths(bars: pd.DataFrame, scale: np.ndarray, hours: int, threshold: float) -> _Paths:
    """Forward log moves at each origin i. Require every bar i+1 through i+h."""
    peak = np.log(bars.high.rolling(hours).max().shift(-hours) / bars.close).to_numpy()
    trough = np.log(bars.low.rolling(hours).min().shift(-hours) / bars.close).to_numpy()
    terminal = np.log(bars.close.shift(-hours) / bars.close).to_numpy()
    usable = np.isfinite(scale) & np.isfinite(peak) & np.isfinite(trough) & np.isfinite(terminal)
    return _Paths(hours, threshold, scale, peak, trough, terminal, usable)


def _touches(peak, trough, threshold):
    return np.array([peak >= np.log(1 + threshold), trough <= np.log(1 - threshold)])


@dataclass(frozen=True)
class _Prediction:
    quantiles: np.ndarray
    probabilities: np.ndarray
    baseline: np.ndarray
    samples: int


def _predict(paths: _Paths, at: int) -> _Prediction | None:
    # Only paths with targets at or before 'at' have matured, including in replay.
    stop = at - paths.hours + 1
    if stop < _MIN_SAMPLES or not np.isfinite(paths.scale[at]):
        return None
    start = max(0, stop - _HISTORY)
    idx = np.flatnonzero(paths.usable[start:stop]) + start
    if len(idx) < _MIN_SAMPLES:
        return None
    # Limit extrapolation when comparing very calm and very turbulent regimes.
    ratio = np.clip(paths.scale[at] / paths.scale[idx], 1 / 3, 3)
    peak, trough = paths.peak[idx], paths.trough[idx]
    touches = _touches(peak * ratio, trough * ratio, paths.threshold)
    baseline = _touches(peak, trough, paths.threshold)
    # The same half-count smoothing on both models avoids asserting certainty.
    return _Prediction(
        np.quantile(paths.terminal[idx] * ratio, [0.1, 0.5, 0.9]),
        (touches.sum(axis=1) + 0.5) / (len(idx) + 1),
        (baseline.sum(axis=1) + 0.5) / (len(idx) + 1),
        len(idx),
    )


def _warning_odds(
    times: pd.DatetimeIndex, features: np.ndarray, paths: _Paths,
) -> tuple[np.ndarray, np.ndarray]:
    events = _touches(paths.peak, paths.trough, paths.threshold).T
    forecasts = move_watch.replay(times, features, events, paths.usable, paths.hours)
    # Apply the same availability gate as the issued path forecast. A gap can
    # knock out the recent year even when there is enough older training data.
    matured = pd.Series(paths.usable).shift(paths.hours, fill_value=False)
    enough = matured.rolling(_HISTORY, min_periods=1).sum().to_numpy() >= _MIN_SAMPLES
    forecasts[~enough | ~np.isfinite(paths.scale)] = np.nan
    return events, forecasts


def _backtest(paths: _Paths, times: pd.DatetimeIndex, forecasts: np.ndarray | None) -> dict | None:
    """One origin per day at the forecast hour, so evaluation paths never overlap."""
    latest = len(times) - 1
    scores = []
    origins = []
    for at in range(latest - _TEST_DAYS * 24, latest, 24):
        if at < 0 or not paths.usable[at]:
            continue
        if forecasts is not None and not np.isfinite(forecasts[at]).all():
            continue
        pred = _predict(paths, at)
        if pred is None:
            continue
        actual = _touches(paths.peak[at], paths.trough[at], paths.threshold)
        covered = pred.quantiles[0] <= paths.terminal[at] <= pred.quantiles[2]
        odds = forecasts[at] if forecasts is not None else pred.probabilities
        scores.append((
            covered,
            np.mean((odds - actual) ** 2),
            np.mean((pred.baseline - actual) ** 2),
            *actual, np.mean((pred.probabilities - actual) ** 2),
        ))
        origins.append(times[at])
    if not scores:
        return None
    keys = ("coverage_80", "brier", "baseline_brier", "pump_rate", "dump_rate", "scenario_brier")
    return {
        "n": len(scores), "start": iso(origins[0]), "end": iso(origins[-1]),
        **dict(zip(keys, np.mean(scores, axis=0).tolist(), strict=True)),
    }


def forecast_intraday(hourly: pd.DataFrame, *, as_of: Any = None) -> dict | None:
    """Forecast from the latest complete BTC hour available by as_of (default now).

    Input is the raw, open-stamped btc_1h table. The result is JSON-ready.
    Times are UTC, probabilities and thresholds are fractions. The caller should
    compare the returned origin to the clock before describing a forecast as current.
    Return None if any horizon lacks enough history or recent bars are missing.
    Schema and index errors raise ValueError.
    """
    bars = _bars(hourly, as_of)
    if bars.empty:
        return None
    origin, price = bars.index[-1], float(bars.close.iloc[-1])
    scale = _volatility(bars)
    features = move_watch.predictors(bars)
    horizons = []
    for hours, threshold in WINDOWS:
        paths = _paths(bars, scale, hours, threshold)
        pred = _predict(paths, len(bars) - 1)
        if pred is None:
            return None
        low, median, high = (price * np.exp(pred.quantiles)).tolist()
        if not (0 < low <= median <= high < np.inf):
            return None
        outcomes, forecasts = _warning_odds(bars.index, features, paths)
        if not np.isfinite(forecasts[-1]).all():
            forecasts = None
        odds = forecasts[-1] if forecasts is not None else pred.probabilities
        history = _backtest(paths, bars.index, forecasts)
        if forecasts is not None and history is not None:
            history["warnings"] = move_watch.record(bars.index, forecasts, outcomes, paths.usable, hours)
        horizons.append({
            "hours": hours,
            "target_time": iso(origin + hours * _HOUR),
            "threshold": threshold,
            "pump_price": price * (1 + threshold),
            "dump_price": price * (1 - threshold),
            "prob_pump": float(odds[0]),
            "warning_cutoff": move_watch.TRIGGER if forecasts is not None else None,
            "warn_pump": bool(odds[0] >= move_watch.TRIGGER) if forecasts is not None else None,
            "warn_dump": bool(odds[1] >= move_watch.TRIGGER) if forecasts is not None else None,
            "prob_dump": float(odds[1]),
            "baseline_pump": float(pred.baseline[0]),
            "baseline_dump": float(pred.baseline[1]),
            "median": median, "lo_80": low, "hi_80": high,
            "samples": pred.samples,
            "backtest": history,
        })
    return {"origin": iso(origin), "origin_price": price, "model": "intraday_v2", "horizons": horizons}
