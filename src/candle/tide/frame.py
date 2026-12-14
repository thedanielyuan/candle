"""Market states and future paths. Only paths() looks beyond a row's close."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from candle.core import utc_timestamp
from .feeds import START, SYMBOLS

HOUR = pd.Timedelta(hours=1)
BARRIERS = {1: .01, 4: .02, 24: .05, 168: .10, 720: .20}
SHORT = (1, 4, 24)
COLUMNS = ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume")


@dataclass(frozen=True)
class Panel:
    asset: str
    price: pd.Series
    high: pd.Series
    low: pd.Series
    impulse: pd.DataFrame
    environment: pd.DataFrame

    def paths(self, hours: int) -> pd.DataFrame:
        """Next h bars, excluding the bar at the origin. Gaps invalidate the entire path."""
        p = self.price
        # Min/max require h complete observations and propagate NaNs across outages.
        high = self.high.rolling(hours).max().shift(-hours)
        low = self.low.rolling(hours).min().shift(-hours)
        terminal = p.shift(-hours)
        if self.asset == "btc":
            price, actual = p, terminal
        else:
            price, actual = pd.Series(100., index=p.index), 100. * (terminal / p)
        return pd.DataFrame({
            "price": price, "actual": actual,
            "end": np.log(terminal / p), "peak": np.log(high / p).clip(lower=0),
            "trough": np.log(low / p).clip(upper=0),
        }).where(p.notna() & high.notna() & low.notna())


def _closed(raw: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    if not isinstance(raw.index, pd.DatetimeIndex) or raw.index.tz is None:
        raise ValueError("Tide requires timezone-aware hourly opens")
    if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
        raise ValueError("Tide requires unique increasing hourly opens")
    if not raw.index.equals(raw.index.floor("h")):
        raise ValueError("Open timestamp is off the hourly grid")
    bars = raw.reindex(grid - HOUR)[list(COLUMNS)].astype("float64")
    bars.index = grid
    valid = (
        np.isfinite(bars).all(axis=1) & (bars.low > 0)
        & (bars.low <= bars.open) & (bars.open <= bars.high)
        & (bars.low <= bars.close) & (bars.close <= bars.high)
        & (bars.volume > 0) & (bars.quote_volume > 0) & (bars.trades > 0)
        & bars.taker_buy_volume.between(0, bars.volume)
    )
    return bars.where(valid)


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Time at which the *next* bar opens. Time zone conversions include DST."""
    ny = index.tz_convert("America/New_York")
    london = index.tz_convert("Europe/London")
    weekday = ny.day_of_week < 5
    time = {
        "us_open": weekday & (ny.hour == 9),
        "us_data": weekday & (ny.hour == 8),
        "us_close": weekday & (ny.hour == 15),
        "us_session": weekday & (ny.hour >= 9) & (ny.hour < 16),
        "london": (london.day_of_week < 5) & (london.hour >= 8) & (london.hour < 16),
        "weekend": index.day_of_week >= 5, "sunday_open": (ny.day_of_week == 6) & (ny.hour >= 18),
        "midnight": index.hour == 0, "funding": index.hour % 8 == 0,
        **{f"weekday{d}": index.day_of_week == d for d in range(7)},
    }
    for k in (1, 2, 3, 4):
        phase = 2 * np.pi * k * index.hour / 24
        time[f"sin{k}"], time[f"cos{k}"] = np.sin(phase), np.cos(phase)
    return pd.DataFrame(time, index=index, dtype=float)


def calendar(index: pd.DatetimeIndex, hours: int) -> pd.DataFrame:
    """Fraction of a known future clock window exposed to each trading session."""
    if hours >= 168:
        return pd.DataFrame(index=index)
    clock = _calendar(pd.date_range(index.min(), index.max() + (hours - 1) * HOUR, freq="h"))
    return clock.rolling(hours).mean().shift(1-hours).reindex(index)


def _state(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Price displacement, execution pressure and range, in comparable units across assets."""
    r = np.log(bars.close).diff()
    span = np.log(bars.high / bars.low).clip(lower=1e-6)
    unit = span.rolling(48, min_periods=44).mean().clip(lower=1e-5)
    flow = 2 * bars.taker_buy_volume / bars.volume - 1
    vwap = bars.quote_volume / bars.volume
    midpoint = (np.log(bars.high) + np.log(bars.low)) * .5
    imbalance = flow - flow.rolling(72, min_periods=68).mean()
    impulse = {
        "flow": flow, "innovation": imbalance,
        "position": (np.log(bars.close) - midpoint) / span,
        "vwap": np.log(bars.close / vwap) / unit,
        "inbar": (np.log(vwap) - midpoint) / span,
        "impact": r / span, "sign": np.sign(r),
    }
    scale = {
        "return": r.abs() / unit,
        "abs_flow": imbalance.abs(),
        "sign_run": np.sign(r).rolling(6).mean().abs(),
    }
    for n in (1, 2, 4, 8, 12, 24, 72, 168):
        z = r.rolling(n).sum() / (unit * np.sqrt(n))
        impulse[f"z{n}"] = z.clip(-4, 4)
        impulse[f"pulse{n}"] = np.tanh(2 * z)
        if n in (4, 12, 24):
            impulse[f"flow{n}"] = flow.rolling(n).mean()
    for n in (1, 4, 12, 24, 72, 168, 672):
        roll = span.rolling(n, min_periods=n if n <= 24 else int(.95 * n))
        scale[f"range{n}"] = np.log(roll.mean())
        if n in (4, 24, 168):
            scale[f"max{n}"] = np.log(roll.max())
            scale[f"realized{n}"] = np.log(r.abs().rolling(n).mean().clip(lower=1e-6))
    for name, measure in (("volume", bars.quote_volume), ("trades", bars.trades)):
        normal = measure.rolling(168, min_periods=160).median()
        for n in (1, 4, 24):
            scale[f"{name}{n}"] = np.log(measure.rolling(n).mean() / normal)
    return pd.DataFrame(impulse), pd.DataFrame(scale), r


def _average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    # A missing constituent never silently changes the weights or basket membership.
    return pd.DataFrame(np.mean([f.to_numpy() for f in frames], axis=0),
                        columns=frames[0].columns, index=frames[0].index)


def panels(btc: pd.DataFrame, basket: Mapping[str, pd.DataFrame], *, through,
           start=START) -> dict[str, Panel]:
    """One close-indexed regular UTC grid. Do not include an unfinished hourly bar."""
    end = utc_timestamp(through).floor("h")
    grid = pd.date_range(utc_timestamp(start) + HOUR, end, freq="h", name="origin")
    if grid.empty or set(basket) != set(SYMBOLS):
        raise ValueError("Tide needs BTC and all eight basket assets over a non-empty window")
    base = _closed(btc, grid)
    x, v, r = _state(base)
    alts = [_closed(basket[symbol], grid) for symbol in SYMBOLS]
    assets = [_state(bars) for bars in alts]
    a, b = (_average([item[k] for item in assets]) for k in (0, 1))
    log_returns = pd.concat([item[2] for item in assets], axis=1)
    # At each hour's open invest equal amounts. Compare only simultaneous closes.
    simple = np.expm1(log_returns).mean(axis=1, skipna=False)
    # Rebase across gaps for storage only. paths() rejects all windows spanning them.
    index = (1 + simple).cumprod()
    breadth, dispersion = {}, {}
    for n in (1, 4, 24):
        sums = log_returns.rolling(n).sum()
        breadth[f"breadth{n}"] = np.sign(sums).mean(axis=1, skipna=False)
        breadth[f"relative{n}"] = np.sign(sums.sub(r.rolling(n).sum(), axis=0)).mean(axis=1, skipna=False)
        dispersion[f"spread{n}"] = np.log(sums.std(axis=1, skipna=False).clip(lower=1e-6))
    basket_r = np.log1p(simple)
    for n in (4, 24, 168):
        dispersion[f"basket_rv{n}"] = np.log(basket_r.abs().rolling(n).mean().clip(lower=1e-6))
    dispersion["correlation"] = r.rolling(48).corr(basket_r).clip(-1, 1)
    pressure = pd.concat([x.add_prefix("btc_"), a.add_prefix("alt_"), pd.DataFrame(breadth)], axis=1)
    # Slow rotation between the basket and Bitcoin. Compare mean log prices
    # over one and four weeks to a twelve-week reference, in volatility units.
    relative = np.log(pd.concat([bars.close for bars in alts], axis=1)).mean(axis=1, skipna=False)
    relative = relative - np.log(base.close)
    reference = relative.rolling(2016, min_periods=1916).mean()
    units = np.exp(v.range672).clip(lower=.001) * np.sqrt(2016) / 1.6
    for n in (168, 672):
        excess = relative.rolling(n, min_periods=int(.95 * n)).mean() - reference
        pressure[f"rotation{n}"] = np.tanh(1.5 * excess / units)
    environ = pd.concat([v.add_prefix("btc_"), b.add_prefix("alt_"), pd.DataFrame(dispersion)], axis=1)
    return {
        "btc": Panel("btc", base.close, base.high, base.low, pressure, environ),
        "market": Panel("market", index, index, index, pressure, environ),
    }
