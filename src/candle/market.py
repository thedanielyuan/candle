"""Market context at a forecast's UTC origin, using only the cached raw tables.

Raw bars carry open times. Every chart point and return here is labelled by close.
All changes and funding rates are fractions, DVOL is an annualized percentage and
Fear & Greed is a score out of 100. These are observations, not model predictions.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .core import utc_index, utc_timestamp
from .data.catalog import SOURCES
from .data.validate import iso
from .features.availability import DAY, HOUR, delay_of
from .tide.frame import BARRIERS, SHORT

_SIGNALS = {"funding": "funding_rate", "dvol": "close", "fng": "value"}
WINDOWS = tuple((hours, BARRIERS[hours]) for hours in SHORT)


def price_history(raw: Mapping[str, pd.DataFrame], origin: Any, exchange: str) -> pd.DataFrame:
    """All completed OHLCV bars up to the forecast, with actual (unadjusted) prices.

    Older daily bars stop before the hourly series starts. Missing hours stay missing.
    """
    columns = ["open", "high", "low", "close", "volume"]
    end = utc_timestamp(origin)
    hourly = raw["btc_1h"].loc[:end - HOUR, columns].copy()
    hourly.index = utc_index(hourly.index) + HOUR
    hourly["period"] = "1h"
    hourly["market"] = exchange
    if "btc_1d_bitstamp" in raw and len(hourly):
        daily = raw["btc_1d_bitstamp"].loc[:hourly.index[0] - HOUR - DAY, columns].copy()
        daily.index = utc_index(daily.index) + DAY
        daily["period"] = "1d"
        daily["market"] = "Bitstamp BTC/USD"
        hourly = pd.concat([daily, hourly])
    return hourly.rename_axis("close_time_utc").rename(columns={"volume": "volume_btc"})


def _signal(frame: pd.DataFrame | None, name: str, origin: pd.Timestamp) -> dict[str, Any] | None:
    """Apply the same publication delays as the model, then report cache staleness."""
    column = _SIGNALS[name]
    if frame is None or column not in frame or frame.empty:
        return None
    values = frame[column].copy()
    values.index = utc_index(values.index)
    values = values[values.index < origin]
    delay = delay_of(name, values.index)
    valid = np.isfinite(values)
    if name == "dvol":
        valid &= values > 0
    else:
        valid &= values.between(*SOURCES[name].rules.bounds[column])
    values = values[valid & (values.index + delay <= origin)]
    if values.empty:
        return None
    stamp = values.index[-1]
    # Daily DVOL candles can appear in older caches and have a full day's delay.
    limit = 50 * HOUR if delay == DAY else SOURCES[name].stale_after
    return {"value": float(values.iloc[-1]), "as_of": iso(stamp + delay), "stale": origin - stamp > limit}


def _points(series: pd.Series) -> list[list[int | float]]:
    seconds = series.index.as_unit("s").asi8.tolist()
    return [[stamp, price] for stamp, price in zip(seconds, series.tolist())]


def _history(close: pd.Series, bitstamp: pd.DataFrame | None) -> dict[str, list]:
    """Hourly, daily and weekly samples, retaining the first and latest actual closes."""
    end = close.index[-1]
    # Sample the year at the origin's hour. Weekly samples come from the last
    # actual daily close in each week, so gaps never shift later samples.
    yearly = close.loc[end - 365 * DAY:]
    yearly = yearly[yearly.index.hour == end.hour]
    daily = close[close.index.hour == 0]
    if bitstamp is not None and "close" in bitstamp and not bitstamp.empty:
        # The chart shows recorded exchange prices, including unadjusted Bitstamp
        # USD closes strictly before the hourly history began.
        older = bitstamp["close"].copy()
        older.index = utc_index(older.index) + DAY
        older = older[(older.index < close.index[0]) & np.isfinite(older) & (older > 0)]
        daily = pd.concat([older, daily])
    full = pd.concat([daily, close.iloc[[0, -1]]]).sort_index()
    full = full[~full.index.duplicated()]
    weeks = (end - full.index) // (7 * DAY)
    weekly = full[(~weeks.duplicated(keep="last")) | (full.index == full.index[0])]
    return {
        "24H": _points(close.loc[end - DAY:]),
        "7D": _points(close.loc[end - 7 * DAY:]),
        "30D": _points(close.loc[end - 30 * DAY:]),
        "1Y": _points(yearly),
        "All": _points(weekly),
    }


def _moves(close: pd.Series) -> list[dict[str, Any]]:
    """Six most recent large close-to-close moves ending in the last seven days."""
    events = []
    for hours, threshold in WINDOWS:
        returns = close.pct_change(hours, fill_method=None)
        # Never report a move across a gap in exchange data.
        full = close.rolling(hours + 1).count() == hours + 1
        hits = returns[full & (returns.abs() >= threshold)].loc[close.index[-1] - 7 * DAY + HOUR:]
        for time, change in hits.tail(6).items():
            events.append({"time": iso(time), "hours": hours, "change": float(change)})
    return sorted(events, key=lambda event: event["time"], reverse=True)[:6]


def market_snapshot(raw: Mapping[str, pd.DataFrame], origin: Any) -> dict[str, Any] | None:
    """Return JSON-ready context from `data.load_all()`, or None without an origin close.

    Price changes need both exact endpoint closes. High, low and volume require the
    full 24 hours. Volume ratio is the multiple of the median BTC volume in the
    preceding 30 non-overlapping 24-hour periods, excluding the latest period.
    """
    end = utc_timestamp(origin)
    hourly = raw.get("btc_1h")
    if hourly is None or "close" not in hourly or hourly.empty:
        return None
    bars = hourly.reindex(columns=["close", "high", "low", "volume", "taker_buy_volume"])
    bars.index = utc_index(bars.index) + HOUR
    bars = bars[(bars.index <= end) & np.isfinite(bars["close"]) & (bars["close"] > 0)]
    if bars.empty or bars.index[-1] != end:
        return None
    price = float(bars["close"].iloc[-1])
    # A regular grid makes missing hours explicit instead of shifting lookbacks.
    recent = bars.reindex(pd.date_range(end=end, periods=31 * 24, freq="h"))
    day = recent.tail(24)
    high, low = day["high"], day["low"]
    volume = recent["volume"].to_numpy().reshape(31, 24)
    totals = np.where(np.isfinite(volume) & (volume >= 0), volume, np.nan).sum(axis=1)
    typical = np.median(totals[:-1])
    latest = float(totals[-1]) if np.isfinite(totals[-1]) else None

    # Aggressors cross the spread. Missing taker volume (e.g. Bitstamp)
    # must never be interpreted as zero buying.
    four = recent.tail(4)
    buy, total = four.taker_buy_volume, four.volume
    flow_ok = (np.isfinite(total) & (total > 0) & buy.between(0, total)).all()
    buyer_share = float(buy.sum() / total.sum()) if flow_ok else None

    def change(hours: int) -> float | None:
        base = recent["close"].iloc[-1 - hours]
        return float(price / base - 1) if np.isfinite(base) else None

    return {
        "as_of": iso(end),
        "price": price,
        "change_1h": change(1),
        "change_4h": change(4),
        "buyer_share_4h": buyer_share,
        "change_24h": change(24),
        "change_7d": change(168),
        "high_24h": float(high.max()) if (np.isfinite(high) & (high >= day["close"])).all() else None,
        "low_24h": float(low.min()) if ((low > 0) & (low <= day["close"])).all() else None,
        "volume_btc_24h": latest,
        "volume_ratio": float(latest / typical) if latest is not None and typical > 0 else None,
        "history": _history(bars["close"], raw.get("btc_1d_bitstamp")),
        "signals": {name: _signal(raw.get(name), name, end) for name in _SIGNALS},
        "moves": _moves(recent["close"]),
    }
