"""Features computed from the daily bars alone: price action, volatility, volume, calendar.

Every value at row ``t`` uses bars ``<= t`` only (trailing windows, causal recursions).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from candle.core import utc_timestamp, variance_proxy

from ._ops import finite, roll_z, safe_div, safe_log
from .catalog import HALVING_CYCLE_DAYS, HALVINGS

Series = pd.Series


def bar_features(bars: pd.DataFrame) -> dict[str, Series]:
    """All ``px_``, ``vol_``, ``vlm_`` (bar-based) and ``cal_`` features."""
    out: dict[str, Series] = {}
    out.update(price_features(bars))
    out.update(volatility_features(bars))
    out.update(volume_features(bars))
    out.update(calendar_features(bars.index))
    return out


def _cc_vol(r: Series) -> tuple[Series, Series]:
    """Trailing 90- and 365-bar close-to-close daily vol (the momentum denominators)."""
    return r.rolling(90, min_periods=30).std(), r.rolling(365, min_periods=120).std()


def price_features(bars: pd.DataFrame) -> dict[str, Series]:
    c, h, l = bars["close"], bars["high"], bars["low"]
    lc = np.log(c)
    r = lc.diff()
    out: dict[str, Series] = {}
    for k in (1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365):
        out[f"px_ret_{k}d"] = lc - lc.shift(k)
    cc90, cc365 = _cc_vol(r)
    for k, base in ((7, cc90), (30, cc90), (90, cc365), (180, cc365), (365, cc365)):
        out[f"px_mom_z_{k}d"] = safe_div(out[f"px_ret_{k}d"], base * np.sqrt(k))
    for n in (7, 20, 50, 100, 200):
        out[f"px_ma{n}_dist"] = lc - safe_log(c.rolling(n, min_periods=n).mean())
    for n in (20, 50, 200):
        lo = l.rolling(n, min_periods=n).min()
        hi = h.rolling(n, min_periods=n).max()
        out[f"px_range_pos_{n}d"] = safe_div(c - lo, hi - lo).clip(0.0, 1.0)
    out["px_drawdown"] = lc - np.log(c.cummax())
    up = r.clip(lower=0.0)
    down = (-r).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_down = down.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    out["px_rsi_14"] = safe_div(avg_up, avg_up + avg_down)
    macd = c.ewm(span=12, adjust=False, min_periods=12).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["px_macd_hist"] = safe_div(macd - signal, c)
    out["px_ret_max_30d"] = r.rolling(30, min_periods=30).max()
    out["px_ret_min_30d"] = r.rolling(30, min_periods=30).min()
    out["px_clv"] = safe_div(2.0 * c - h - l, h - l).clip(-1.0, 1.0)
    return out


def volatility_features(bars: pd.DataFrame) -> dict[str, Series]:
    r = np.log(bars["close"]).diff()
    proxy = variance_proxy(bars)
    measured = proxy.where(bars["var_imputed"] == 0.0)  # imputed variances are not observations
    gk = bars["gk_var"]
    out: dict[str, Series] = {}
    out["vol_rv_1d"] = np.sqrt(proxy)
    for n, mp in ((7, 7), (30, 30), (90, 60)):
        out[f"vol_rv_{n}d"] = np.sqrt(proxy.rolling(n, min_periods=mp).mean())
    for n, mp in ((7, 7), (30, 30), (90, 30), (365, 120)):
        out[f"vol_cc_{n}d"] = r.rolling(n, min_periods=mp).std()
    for n in (7, 30):
        out[f"vol_gk_{n}d"] = np.sqrt(gk.rolling(n, min_periods=n).mean())
    out["vol_ewma"] = np.sqrt(proxy.ewm(alpha=0.06, adjust=False, min_periods=30).mean())
    out["vol_ratio_1d_30d"] = safe_log(np.sqrt(measured)) - safe_log(out["vol_rv_30d"])
    out["vol_ratio_7d_30d"] = safe_log(out["vol_rv_7d"]) - safe_log(out["vol_rv_30d"])
    out["vol_ratio_30d_90d"] = safe_log(out["vol_rv_30d"]) - safe_log(out["vol_rv_90d"])
    out["vol_ratio_cc_30d_365d"] = safe_log(out["vol_cc_30d"]) - safe_log(out["vol_cc_365d"])
    log_vol = 0.5 * safe_log(measured)
    for n, mp in ((30, 20), (90, 60)):
        out[f"vol_volvol_{n}d"] = log_vol.rolling(n, min_periods=mp).std()
    for n, mp in ((30, 30), (90, 60)):
        out[f"vol_skew_{n}d"] = finite(r.rolling(n, min_periods=mp).skew())
    for n, mp in ((30, 30), (90, 60)):
        out[f"vol_kurt_{n}d"] = finite(r.rolling(n, min_periods=mp).kurt())
    r2 = r**2
    neg = r2 * (r < 0).astype(float)
    for n, mp in ((30, 30), (90, 60)):
        out[f"vol_down_share_{n}d"] = safe_div(
            neg.rolling(n, min_periods=mp).sum(), r2.rolling(n, min_periods=mp).sum()
        ).clip(0.0, 1.0)
    return out


def _by_venue(bars: pd.DataFrame, x: Series, fn: Callable[[Series], Series]) -> Series:
    """Apply ``fn`` separately to Binance-measured and Bitstamp-measured values of ``x``.

    Volume levels differ by an order of magnitude between the two exchanges, so trailing
    windows must not mix them.  Bars without trades (synthetic fillers, Bitstamp's flat
    zero-volume outage bars) count for neither.  Each row takes the result computed on its
    own venue's values.
    """
    traded = bars["volume"] > 0
    binance = (bars["n_hours"] > 0) & traded
    bitstamp = (bars["n_hours"] == 0) & (bars["bitstamp"] == 1) & traded
    return fn(x.where(binance)).combine_first(fn(x.where(bitstamp)))


def volume_features(bars: pd.DataFrame) -> dict[str, Series]:
    c, v = bars["close"], bars["volume"]
    r = np.log(c).diff()
    binance = bars["n_hours"] > 0
    out: dict[str, Series] = {}
    out["vlm_z_30d"] = _by_venue(bars, v, lambda x: roll_z(safe_log(x), 30, 20))
    out["vlm_z_90d"] = _by_venue(bars, v, lambda x: roll_z(safe_log(x), 90, 60))
    out["vlm_trend_7d_30d"] = _by_venue(
        bars, v, lambda x: safe_log(x.rolling(7, min_periods=5).mean()) - safe_log(x.rolling(30, min_periods=20).mean())
    )
    out["vlm_trend_30d_90d"] = _by_venue(
        bars, v, lambda x: safe_log(x.rolling(30, min_periods=20).mean()) - safe_log(x.rolling(90, min_periods=60).mean())
    )
    out["vlm_usd_z_90d"] = _by_venue(bars, v, lambda x: roll_z(safe_log(c * x), 90, 60))
    vb = v.where(binance)
    taker = bars["taker_buy_volume"].where(binance)
    share = safe_div(taker, vb).clip(0.0, 1.0)
    out["vlm_taker_share_1d"] = share
    out["vlm_taker_share_7d"] = safe_div(
        taker.rolling(7, min_periods=7).sum(), vb.rolling(7, min_periods=7).sum()
    ).clip(0.0, 1.0)
    out["vlm_taker_z_90d"] = roll_z(share, 90, 60)
    out["vlm_trades_z_30d"] = roll_z(safe_log(bars["trades"].where(binance)), 30, 20)
    out["vlm_illiq_z_365d"] = _by_venue(
        bars, v, lambda x: roll_z(safe_log(safe_div(r.abs(), c * x).rolling(7, min_periods=5).mean()), 365, 120)
    )
    return out


def calendar_features(index: pd.DatetimeIndex) -> dict[str, Series]:
    phase = (index.dayofweek + index.hour / 24.0 + index.minute / 1440.0) / 7.0
    out: dict[str, Series] = {
        "cal_dow_sin": pd.Series(np.sin(2.0 * np.pi * phase), index=index),
        "cal_dow_cos": pd.Series(np.cos(2.0 * np.pi * phase), index=index),
        "cal_weekend": pd.Series((index.dayofweek >= 5).astype(float), index=index),
    }
    halvings = np.array([utc_timestamp(d).value for d in HALVINGS])
    t = index.asi8
    pos = np.searchsorted(halvings, t, side="right") - 1
    days = np.where(pos >= 0, (t - halvings[np.maximum(pos, 0)]) / pd.Timedelta(days=1).value, np.nan)
    out["cal_halving_days"] = pd.Series(days, index=index)
    out["cal_halving_frac"] = pd.Series(days / HALVING_CYCLE_DAYS, index=index)
    return out
