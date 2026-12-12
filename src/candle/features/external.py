"""Features from the non-price sources, computed on each source's native series.

Each ``*_native`` function returns one row per raw record (same native stamps), one column
per feature.  A value at stamp ``s`` uses only records stamped ``<= s`` (trailing time
windows, exact-stamp lags), so joining it to the bar grid by availability
(:func:`.availability.asof_join`) keeps every feature causal by construction.  A record
without a value for an input produces no feature value (see :func:`._ops.mask_missing`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._ops import lag, mask_missing, roll_z, safe_div, safe_log, time_mean, time_sum, time_z
from .availability import DAY, HOUR, is_daily

#: Tolerance when looking up the BTC price at a US equity close (hourly bars may be missing).
_CLOSE_TOLERANCE = 6 * HOUR


def _frame(index: pd.DatetimeIndex, columns: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame({k: v.to_numpy(dtype=float) for k, v in columns.items()}, index=index)


def onchain_native(table: pd.DataFrame) -> pd.DataFrame:
    """``oc_*`` features and ``vlm_spot_z_30d`` on the daily Coin Metrics series."""
    x = table
    out: dict[str, pd.Series] = {}
    mvrv = x["CapMVRVCur"]
    out["oc_mvrv"] = mvrv
    out["oc_mvrv_z"] = mask_missing(time_z(mvrv, 1461, 365), mvrv)
    for key, col, growth in (("adract", "AdrActCnt", (7, 30)), ("tx", "TxCnt", (7, 30)),
                             ("hash", "HashRate", (30,)), ("fee", "FeeTotNtv", (30,))):
        lm7 = safe_log(time_mean(x[col], 7, 5))
        for k in growth:
            out[f"oc_{key}_growth_{k}d"] = mask_missing(lm7 - lag(lm7, k * DAY), x[col])
        out[f"oc_{key}_z_365d"] = mask_missing(time_z(lm7, 365, 180), x[col])
    hash_rate = x["HashRate"]
    out["oc_hash_ribbon"] = mask_missing(
        safe_log(time_mean(hash_rate, 30, 20)) - safe_log(time_mean(hash_rate, 60, 40)), hash_rate
    )
    netflow = x["FlowInExNtv"] - x["FlowOutExNtv"]
    supply = x["SplyCur"]
    out["oc_exflow_1d"] = safe_div(netflow, supply)
    for k in (7, 30):
        out[f"oc_exflow_{k}d"] = mask_missing(safe_div(time_sum(netflow, k, k), supply), netflow)
    log_share = safe_log(safe_div(x["SplyExNtv"], supply))
    for k in (7, 30):
        out[f"oc_exshare_chg_{k}d"] = log_share - lag(log_share, k * DAY)
    iss_usd = x["IssTotUSD"]
    out["oc_puell"] = mask_missing(safe_div(iss_usd, time_mean(iss_usd, 365, 300)), iss_usd)
    fees7 = time_sum(x["FeeTotNtv"], 7, 7)
    out["oc_fee_share_7d"] = mask_missing(
        safe_div(fees7, fees7 + time_sum(x["IssTotNtv"], 7, 7)), x["FeeTotNtv"], x["IssTotNtv"]
    )
    bal7 = safe_log(time_mean(x["AdrBalCnt"], 7, 5))
    out["oc_adrbal_growth_30d"] = mask_missing(bal7 - lag(bal7, 30 * DAY), x["AdrBalCnt"])
    spot = safe_log(x["volume_reported_spot_usd_1d"])
    out["vlm_spot_z_30d"] = mask_missing(time_z(spot, 30, 20), spot)
    return _frame(x.index, out)


def funding_native(table: pd.DataFrame) -> pd.DataFrame:
    """``drv_funding*`` on the 8-hourly funding series (windows by funding time)."""
    f = table["funding_rate"]
    out = {
        "drv_funding": f,
        "drv_funding_1d": mask_missing(time_mean(f, 1, 2), f),
        "drv_funding_7d": mask_missing(time_mean(f, 7, 14), f),
        "drv_funding_30d": mask_missing(time_mean(f, 30, 60), f),
        "drv_funding_z_90d": mask_missing(time_z(f, 90, 135), f),
    }
    return _frame(table.index, out)


def dvol_native(table: pd.DataFrame) -> pd.DataFrame:
    """``drv_dvol*`` on DVOL candle closes (hourly or daily candles)."""
    v = table["close"]
    per_day = 1 if is_daily(table.index) else 24
    lv = safe_log(v)
    out = {
        "drv_dvol": v / 100.0 / np.sqrt(365.0),
        "drv_dvol_chg_1d": lv - lag(lv, DAY),
        "drv_dvol_chg_7d": lv - lag(lv, 7 * DAY),
        "drv_dvol_z_90d": mask_missing(time_z(lv, 90, 45 * per_day), lv),
    }
    return _frame(table.index, out)


def fng_native(table: pd.DataFrame) -> pd.DataFrame:
    """``sent_fng*`` on the daily Fear & Greed index."""
    v = table["value"]
    out = {
        "sent_fng": v / 100.0,
        "sent_fng_chg_7d": (v - lag(v, 7 * DAY)) / 100.0,
        "sent_fng_z_90d": mask_missing(time_z(v, 90, 60), v),
    }
    return _frame(table.index, out)


def wiki_native(table: pd.DataFrame) -> pd.DataFrame:
    """``sent_wiki_*`` on daily Wikipedia pageviews."""
    views = table["views"].where(table["views"] > 0)
    lv = safe_log(views)
    lm7 = safe_log(time_mean(views, 7, 5))
    out = {
        "sent_wiki_dev_30d": lv - safe_log(time_mean(views, 30, 20)),
        "sent_wiki_dev_90d": lv - safe_log(time_mean(views, 90, 60)),
        "sent_wiki_chg_1d": lv - lag(lv, DAY),
        "sent_wiki_chg_7d": mask_missing(lm7 - lag(lm7, 7 * DAY), views),
    }
    return _frame(table.index, out)


def stablecoins_native(table: pd.DataFrame) -> pd.DataFrame:
    """``stb_growth_*`` on the daily total stablecoin supply."""
    lt = safe_log(table["total_usd"])
    return _frame(table.index, {f"stb_growth_{k}d": lt - lag(lt, k * DAY) for k in (7, 30, 90)})


_MACRO_PRICES = (("spx", "spx"), ("nasdaq", "ndx"), ("dxy", "dxy"), ("gold", "gold"))

#: The raw ``macro`` column each ``mac_*`` feature is computed from.  The as-of join needs
#: it because columns become knowable at different times (see ``SOURCES["macro"]``).
MACRO_INPUTS: dict[str, str] = {
    **{f"mac_{key}_ret_{k}d": col for col, key in _MACRO_PRICES for k in (1, 5, 20)},
    "mac_vix_z_252d": "vix",
    "mac_vix_chg_5d": "vix",
    "mac_us10y_chg_5d": "us10y",
    "mac_us10y_chg_20d": "us10y",
    "mac_corr_ndx_60d": "nasdaq",
}


def macro_native(table: pd.DataFrame, btc_1h: pd.DataFrame) -> pd.DataFrame:
    """``mac_*`` features; each instrument on its own sessions (its NaN days are holidays)."""
    out: dict[str, pd.Series] = {}
    for col, key in _MACRO_PRICES:
        lp = safe_log(table[col]).dropna()
        for k in (1, 5, 20):
            out[f"mac_{key}_ret_{k}d"] = lp - lp.shift(k)
    lvix = safe_log(table["vix"]).dropna()
    out["mac_vix_z_252d"] = roll_z(lvix, 252, 126)
    out["mac_vix_chg_5d"] = lvix - lvix.shift(5)
    y = table["us10y"].dropna()
    out["mac_us10y_chg_5d"] = y - y.shift(5)
    out["mac_us10y_chg_20d"] = y - y.shift(20)
    out["mac_corr_ndx_60d"] = _btc_nasdaq_corr(table["nasdaq"].dropna(), btc_1h, window=60, min_periods=40)
    return pd.DataFrame(out).reindex(table.index).astype("float64")


def _us_close_utc(session_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """16:00 New York time on each session date, in UTC (20:00 or 21:00 depending on DST)."""
    local = (session_dates.tz_convert(None).normalize() + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    return local.tz_convert("UTC").as_unit("ns")


def _btc_nasdaq_corr(nasdaq: pd.Series, btc_1h: pd.DataFrame, *, window: int, min_periods: int) -> pd.Series:
    """Rolling correlation of Nasdaq session returns with BTC over the same close-to-close spans.

    The BTC price at a session's close is the newest hourly close at or before 16:00 New
    York time (hourly closes complete at open + 1h), no more than six hours stale; that is
    always before the session's availability, so the value at a session uses nothing later.
    """
    if nasdaq.empty:
        return nasdaq.astype(float)
    close_times = btc_1h.index.asi8 + HOUR.value
    targets = _us_close_utc(nasdaq.index).asi8
    pos = np.searchsorted(close_times, targets, side="right") - 1
    ok = (pos >= 0) & (targets - close_times[np.maximum(pos, 0)] <= _CLOSE_TOLERANCE.value)
    btc = pd.Series(np.where(ok, btc_1h["close"].to_numpy()[np.maximum(pos, 0)], np.nan), index=nasdaq.index)
    r_btc = safe_log(btc).diff()
    r_ndx = safe_log(nasdaq).diff()
    corr = r_ndx.rolling(window, min_periods=min_periods).corr(r_btc)
    return corr.where(corr.abs() <= 1.0 + 1e-12).clip(-1.0, 1.0)
