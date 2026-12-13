"""One UTC data and target contract for every contestant and the local live forecast."""
from __future__ import annotations

import numpy as np
import pandas as pd

from candle.direction import _bars
from . import flow, sessions

STEP = pd.Timedelta(hours=1)
BARRIERS = {1: .01, 4: .02, 24: .05}


def design(hourly: pd.DataFrame, end) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = _bars(hourly, end)
    if bars is None:
        raise ValueError("Need complete BTC OHLCV and taker data")
    r = np.log(bars.close)
    span = np.log(bars.high / bars.low)
    sigma = r.diff().rolling(168).std()
    valid = bars.notna().all(axis=1).rolling(169).min().eq(1)
    frame = pd.DataFrame({
        **{f"r{n}": r.diff(n) for n in (1, 4, 24, 168)},
        **{f"z{n}": r.diff(n) / (sigma * np.sqrt(n)) for n in BARRIERS},
        "sigma": sigma, **{f"s{n}": span.rolling(n).mean() for n in (1, 6, 24, 168)},
        "position": (bars.close - bars.low) / (bars.high - bars.low),
        "volume": np.log(bars.volume / bars.volume.rolling(168).mean()),
    }, index=bars.index)
    frame = pd.concat([frame, flow.features(bars), sessions.features(bars)], axis=1)
    return bars, frame.where(valid).replace([np.inf, -np.inf], np.nan)


def labels(bars: pd.DataFrame, h: int) -> pd.DataFrame:
    high = bars.high.rolling(h).max().shift(-h) / bars.close - 1
    low = bars.low.rolling(h).min().shift(-h) / bars.close - 1
    move = bars.close.shift(-h) / bars.close - 1
    threshold = BARRIERS[h]
    return pd.DataFrame({
        "move": move, "up": move > 0, "pump": high >= threshold - 1e-12,
        "dump": low <= -threshold + 1e-12, "high": high, "low": low,
    }, dtype=float).where(high.notna() & low.notna() & move.notna())


def training(x, y, month, h):
    # Final observed training label at or before month boundary minus an extra day.
    stop = month - (24 + h) * STEP
    start = month - pd.DateOffset(years=2)
    a = x.loc[start:stop].dropna()
    b = y.loc[a.index].dropna()
    return a.loc[b.index], b


def validate(a, n):
    a = np.asarray(a, dtype=float)
    if a.shape != (n, 6) or not np.isfinite(a).all():
        raise ValueError(f"Invalid forecast matrix {a.shape} expected {(n,6)} finite")
    if (a[:, 1:4] <= -1).any():
        raise ValueError("Forecast implies nonpositive price")
    probabilities = a[:, [0, 4, 5]]
    if (probabilities < 0).any() or (probabilities > 1).any() or (a[:, 2] > a[:, 3]).any():
        raise ValueError("Invalid probabilities or crossing quantiles")
    return a
