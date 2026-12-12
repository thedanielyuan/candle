"""Synthetic raw tables for the features tests.

:func:`make_raw_tables` emulates what ``candle.data.load_all()`` returns when the cache was
refreshed at time ``now``: every table carries its source's native stamp, holds only
completed records, keeps the documented gaps (missing exchange hours, missing index days,
per-instrument market holidays) and, like Coin Metrics, leaves the newest on-chain day
unpublished (NaN except ``PriceUSD``).  Everything is deterministic for a given seed.

:func:`hourly_table` builds a small hand-made ``btc_1h`` table for exact bar arithmetic.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from candle.core import utc_index, utc_timestamp

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)

BTC_1H_COLUMNS = (
    "open", "high", "low", "close", "volume", "quote_volume", "trades",
    "taker_buy_volume", "taker_buy_quote_volume",
)
ONCHAIN_COLUMNS = (
    "AdrActCnt", "AdrBalCnt", "BlkCnt", "CapMVRVCur", "CapMrktCurUSD", "FeeTotNtv",
    "FlowInExNtv", "FlowInExUSD", "FlowOutExNtv", "FlowOutExUSD", "HashRate", "IssTotNtv",
    "IssTotUSD", "PriceUSD", "SplyCur", "SplyExNtv", "SplyExUSD", "TxCnt", "TxTfrCnt",
    "volume_reported_spot_usd_1d",
)
MACRO_COLUMNS = ("spx", "nasdaq", "dxy", "vix", "gold", "us10y")

#: Unit groups for the scale-invariance test: which raw columns share a unit.
#: Each group can be multiplied by its own constant without changing any feature.
UNIT_GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    "usd": {
        "btc_1h": ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"),
        "btc_1d_bitstamp": ("open", "high", "low", "close"),
        "onchain": ("CapMrktCurUSD", "FlowInExUSD", "FlowOutExUSD", "IssTotUSD", "PriceUSD",
                    "SplyExUSD", "volume_reported_spot_usd_1d"),
        "stablecoins": ("total_usd",),
    },
    "btc": {
        "btc_1h": ("volume", "taker_buy_volume"),
        "btc_1d_bitstamp": ("volume",),
        "onchain": ("FeeTotNtv", "FlowInExNtv", "FlowOutExNtv", "IssTotNtv", "SplyCur", "SplyExNtv"),
    },
    "count": {
        "btc_1h": ("trades",),
        "onchain": ("AdrActCnt", "AdrBalCnt", "TxCnt", "TxTfrCnt"),
    },
    "hash": {"onchain": ("HashRate",)},
    "pageviews": {"wiki": ("views",)},
    "spx": {"macro": ("spx",)},
    "nasdaq": {"macro": ("nasdaq",)},
    "dxy": {"macro": ("dxy",)},
    "gold": {"macro": ("gold",)},
    "vix": {"macro": ("vix",)},
}


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """A stationary AR(1) path with innovation scale ``sigma``."""
    out = np.empty(n)
    if n == 0:
        return out
    out[0] = rng.normal(0.0, sigma / np.sqrt(1.0 - phi**2))
    eps = rng.normal(0.0, sigma, size=n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _daily(first: str | pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    first = utc_timestamp(first)
    if last < first:
        return utc_index([])
    return utc_index(pd.date_range(first, last, freq="D"))


def make_raw_tables(
    *,
    seed: int = 0,
    now: str = "2021-01-01 00:00",
    hourly_start: str = "2019-01-01 04:00",
    bitstamp_start: str = "2017-06-01",
    onchain_start: str = "2015-01-01",
    funding_start: str = "2019-09-10",
    dvol_start: str = "2020-03-24",
    dvol_resolution: str = "1h",
    fng_start: str = "2018-02-01",
    macro_start: str = "2018-01-01",
    stablecoins_start: str = "2017-11-01",
    wiki_start: str = "2015-07-01",
    binance_gaps: Sequence[tuple[str, str]] = (
        ("2019-05-15 03:00", "2019-05-15 08:00"),
        ("2020-02-10 21:00", "2020-02-11 02:00"),  # the midnight window loses its last hours
    ),
) -> dict[str, pd.DataFrame]:
    """All nine raw tables, as if the cache had been refreshed at ``now``.

    ``binance_gaps`` lists [start, end) ranges of hourly open times deleted from ``btc_1h``
    (exchange outages).  ``dvol_resolution`` is ``"1h"`` or ``"1D"``.
    """
    rng = np.random.default_rng(seed)
    now = utc_timestamp(now)
    raw: dict[str, pd.DataFrame] = {}

    # ---- one "true" hourly BTC/USD path, shared by Binance and Bitstamp ----------------
    t0 = utc_timestamp(bitstamp_start)
    hours = utc_index(pd.date_range(t0, now - HOUR, freq="h"))
    n = len(hours)
    hour_vol = 0.035 / np.sqrt(24.0) * np.exp(_ar1(rng, n, 0.999, 0.02))
    log_close = np.log(2_500.0) + np.cumsum(hour_vol * rng.standard_t(5, size=n) * np.sqrt(3.0 / 5.0))
    close = np.exp(log_close)
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0.0, 1e-4, size=n))
    wick = np.abs(rng.normal(0.0, 0.5, size=(2, n))) * hour_vol
    high = np.maximum(open_, close) * np.exp(wick[0])
    low = np.minimum(open_, close) * np.exp(-wick[1])
    volume = np.exp(rng.normal(np.log(1_500.0), 0.4, size=n) + 20.0 * np.abs(np.log(close / open_)))
    true_h = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=hours)

    # ---- btc_1h (Binance, USDT) ----------------------------------------------------------
    b = true_h.loc[utc_timestamp(hourly_start):].copy()
    for lo, hi in binance_gaps:
        b = b[(b.index < utc_timestamp(lo)) | (b.index >= utc_timestamp(hi))]
    share = rng.uniform(0.42, 0.58, size=len(b))
    vwap = np.sqrt(b["open"] * b["close"])
    b["quote_volume"] = b["volume"] * vwap
    b["trades"] = np.round(b["volume"] * rng.uniform(20.0, 40.0, size=len(b)))
    b["taker_buy_volume"] = b["volume"] * share
    b["taker_buy_quote_volume"] = b["quote_volume"] * share
    raw["btc_1h"] = b[list(BTC_1H_COLUMNS)].astype("float64")

    # ---- btc_1d_bitstamp (USD, ~0.4% basis to USDT) ----------------------------------------
    day_of = true_h.index.floor("D")
    g = true_h.groupby(day_of)
    bs = pd.DataFrame(
        {"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
         "close": g["close"].last(), "volume": g["volume"].sum() / 12.0}
    )
    bs = bs[bs.index + DAY <= now]
    basis = 1.004 * np.exp(rng.normal(0.0, 5e-4, size=len(bs)))
    for col in ("open", "high", "low", "close"):
        bs[col] = bs[col] * basis
    bs = bs.drop(bs.index[[40, 41, 42]])  # a Bitstamp outage of three days
    bs.index = utc_index(bs.index)
    raw["btc_1d_bitstamp"] = bs.astype("float64")

    daily_close = g["close"].last()
    daily_close.index = utc_index(daily_close.index)

    # ---- onchain (Coin Metrics) ------------------------------------------------------------
    days = _daily(onchain_start, (now - DAY).floor("D"))
    m = len(days)
    price = daily_close.reindex(days).to_numpy(dtype=float, copy=True)
    early = np.isnan(price)
    if early.any():  # before the true path: a random walk ending at its first price
        k = int(early.sum())
        back = np.cumsum(rng.normal(0.0, 0.03, size=k))[::-1]
        price[early] = daily_close.iloc[0] * np.exp(back - back[-1] - 0.03)
    trend = np.linspace(0.0, 1.0, m)
    week = 0.05 * np.sin(2 * np.pi * np.arange(m) / 7.0)
    supply = 14e6 + 4.5e6 * trend
    blk = rng.poisson(144, size=m).astype(float)
    iss = blk * np.where(days < utc_timestamp("2016-07-09"), 25.0,
                         np.where(days < utc_timestamp("2020-05-11"), 12.5, 6.25))
    sply_ex = 2.5e6 * np.exp(0.1 * trend + _ar1(rng, m, 0.99, 0.003))
    flow_in = np.exp(rng.normal(np.log(3e4), 0.3, size=m))
    flow_out = flow_in * np.exp(rng.normal(0.0, 0.05, size=m))
    oc = pd.DataFrame(index=days)
    oc["AdrActCnt"] = 6e5 * np.exp(0.5 * trend + week + _ar1(rng, m, 0.95, 0.03))
    oc["AdrBalCnt"] = 1.5e7 * np.exp(1.2 * trend + _ar1(rng, m, 0.999, 0.002))
    oc["BlkCnt"] = blk
    oc["CapMVRVCur"] = np.exp(np.log(1.6) + _ar1(rng, m, 0.995, 0.03))
    oc["CapMrktCurUSD"] = price * supply
    oc["FeeTotNtv"] = np.exp(np.log(40.0) + week + _ar1(rng, m, 0.9, 0.15))
    oc["FlowInExNtv"] = flow_in
    oc["FlowInExUSD"] = flow_in * price
    oc["FlowOutExNtv"] = flow_out
    oc["FlowOutExUSD"] = flow_out * price
    oc["HashRate"] = 1e6 * np.exp(2.0 * trend + _ar1(rng, m, 0.9, 0.04))
    oc["IssTotNtv"] = iss
    oc["IssTotUSD"] = iss * price
    oc["PriceUSD"] = price
    oc["SplyCur"] = supply
    oc["SplyExNtv"] = sply_ex
    oc["SplyExUSD"] = sply_ex * price
    oc["TxCnt"] = 2.5e5 * np.exp(0.3 * trend + week + _ar1(rng, m, 0.9, 0.05))
    oc["TxTfrCnt"] = 1.6 * oc["TxCnt"] * np.exp(rng.normal(0.0, 0.02, size=m))
    oc["volume_reported_spot_usd_1d"] = np.exp(np.log(5e9) + trend + _ar1(rng, m, 0.9, 0.2))
    oc.loc[oc.index[-1], [c for c in ONCHAIN_COLUMNS if c != "PriceUSD"]] = np.nan  # not yet published
    raw["onchain"] = oc[list(ONCHAIN_COLUMNS)].astype("float64")

    # ---- funding (8-hourly) -------------------------------------------------------------------
    f_idx = utc_index(pd.date_range(utc_timestamp(funding_start), now, freq="8h"))
    rate = 1e-4 + _ar1(rng, len(f_idx), 0.97, 4e-5)
    raw["funding"] = pd.DataFrame({"funding_rate": rate}, index=f_idx)

    # ---- dvol (hourly or daily candles, annualized percent) --------------------------------
    step = HOUR if dvol_resolution == "1h" else DAY
    d_idx = utc_index(pd.date_range(utc_timestamp(dvol_start), now - step, freq=step))
    level = np.exp(np.log(75.0) + _ar1(rng, len(d_idx), 0.999 if step == HOUR else 0.97, 0.01 if step == HOUR else 0.05))
    d_close = level
    d_open = np.r_[level[:1], level[:-1]]
    raw["dvol"] = pd.DataFrame(
        {"open": d_open, "high": np.maximum(d_open, d_close) * 1.01,
         "low": np.minimum(d_open, d_close) * 0.99, "close": d_close},
        index=d_idx,
    )

    # ---- fng (published shortly after 00:00 on its own day) -------------------------------
    fng_idx = _daily(fng_start, now.floor("D") if now - now.floor("D") >= HOUR else now.floor("D") - DAY)
    fng = np.clip(np.round(50.0 + _ar1(rng, len(fng_idx), 0.95, 6.0)), 0, 100)
    fng_frame = pd.DataFrame({"value": fng}, index=fng_idx)
    raw["fng"] = fng_frame.drop(fng_frame.index[[100, 101, 250]]).astype("float64")

    # ---- macro (business-day sessions; each instrument has its own holidays) -------------
    sess = utc_index(pd.bdate_range(utc_timestamp(macro_start).tz_localize(None),
                                    (now - pd.Timedelta(hours=21)).tz_localize(None).floor("D")))
    s = len(sess)
    macro = pd.DataFrame(index=sess)
    macro["spx"] = 2_700.0 * np.exp(np.cumsum(rng.normal(3e-4, 0.011, size=s)))
    macro["nasdaq"] = 7_000.0 * np.exp(np.cumsum(rng.normal(4e-4, 0.013, size=s)))
    macro["dxy"] = 92.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=s)))
    macro["vix"] = np.exp(np.log(17.0) + _ar1(rng, s, 0.97, 0.08))
    macro["gold"] = 1_300.0 * np.exp(np.cumsum(rng.normal(1e-4, 0.009, size=s)))
    macro["us10y"] = 2.5 + np.cumsum(rng.normal(0.0, 0.04, size=s))
    holidays = rng.choice(s, size=max(1, s // 40), replace=False)
    macro.iloc[holidays, [0, 1, 3]] = np.nan  # US equity holidays
    macro.iloc[rng.choice(s, size=max(1, s // 60), replace=False), 4] = np.nan  # gold
    raw["macro"] = macro[list(MACRO_COLUMNS)].astype("float64")

    # ---- stablecoins / wiki (daily, day complete before publication) ---------------------
    last_full_day = (now - DAY).floor("D")
    st_idx = _daily(stablecoins_start, last_full_day)
    raw["stablecoins"] = pd.DataFrame(
        {"total_usd": 1.5e9 * np.exp(np.cumsum(rng.normal(3e-3, 0.004, size=len(st_idx))))}, index=st_idx
    )
    w_idx = _daily(wiki_start, last_full_day)
    wk = 0.1 * np.sin(2 * np.pi * np.arange(len(w_idx)) / 7.0)
    raw["wiki"] = pd.DataFrame(
        {"views": np.round(np.exp(np.log(12_000.0) + wk + _ar1(rng, len(w_idx), 0.97, 0.15)))}, index=w_idx
    ).astype("float64")
    return raw


def hourly_table(start: str, closes: Sequence[float], *, drop: Sequence[int] = ()) -> pd.DataFrame:
    """A hand-made ``btc_1h`` table: hourly bars from ``start`` with the given closes.

    Each bar opens at the previous close (the first at its own close), its high/low are
    1% above/below max/min(open, close), volume is 10 BTC plus the bar's position, taker-buy
    volume is 40% of volume, trades are 100.  ``drop`` removes bars by position (outages).
    """
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    opens = np.r_[closes[0], closes[:-1]]
    volume = 10.0 + np.arange(n, dtype=float)
    frame = pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * 1.01,
            "low": np.minimum(opens, closes) * 0.99,
            "close": closes,
            "volume": volume,
            "quote_volume": volume * closes,
            "trades": np.full(n, 100.0),
            "taker_buy_volume": 0.4 * volume,
            "taker_buy_quote_volume": 0.4 * volume * closes,
        },
        index=utc_index(pd.date_range(utc_timestamp(start), periods=n, freq="h")),
    )
    keep = np.ones(n, dtype=bool)
    keep[list(drop)] = False
    return frame[keep]


def daily_table(start: str, closes: Sequence[float], *, drop: Sequence[int] = ()) -> pd.DataFrame:
    """A hand-made ``btc_1d_bitstamp`` table (bar open times at 00:00 UTC)."""
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    opens = np.r_[closes[0], closes[:-1]]
    frame = pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes) * 1.02, "low": np.minimum(opens, closes) * 0.98,
         "close": closes, "volume": np.full(n, 5.0)},
        index=utc_index(pd.date_range(utc_timestamp(start), periods=n, freq="D")),
    )
    keep = np.ones(n, dtype=bool)
    keep[list(drop)] = False
    return frame[keep]


def scale_units(raw: dict[str, pd.DataFrame], factors: dict[str, float]) -> dict[str, pd.DataFrame]:
    """A copy of ``raw`` with every column of each unit group multiplied by its factor."""
    out = {name: frame.copy() for name, frame in raw.items()}
    for group, factor in factors.items():
        for table, cols in UNIT_GROUPS[group].items():
            if table in out:
                for col in cols:
                    out[table][col] = out[table][col] * factor
    return out


def truncate_stamps(raw: dict[str, pd.DataFrame], t: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """A copy of ``raw`` with every record stamped at or after ``t`` removed."""
    t = utc_timestamp(t)
    return {name: frame.loc[frame.index < t].copy() for name, frame in raw.items()}
