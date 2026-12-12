"""The feature catalogue: every column of ``Dataset.features``, documented.

``FEATURES`` fixes the column set and order of the feature matrix.  The builders in
:mod:`.market` and :mod:`.external` compute the values; ``build_dataset`` refuses to emit a
column that is not catalogued here, and a test checks every catalogued column is produced.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from candle.core import FEATURE_PREFIXES, WELL_KNOWN_FEATURES

from .availability import SOURCES

#: Bitcoin halving dates (blocks 210,000 / 420,000 / 630,000 / 840,000), taken as 00:00 UTC.
#: The schedule is fixed by block height and was known in advance, so using the date's
#: start is not look-ahead.
HALVINGS: tuple[str, ...] = ("2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20")
#: Nominal length of a halving cycle in days (210,000 blocks at ~10 minutes, observed mean).
HALVING_CYCLE_DAYS = 1458.0

_BAR_SOURCES = ("btc_1h", "btc_1d_bitstamp")
_BAR_AVAILABILITY = (
    "bar close t: daily bars from btc_1h (knowable at open + 1h) and, before Binance history or in "
    "a midnight outage, btc_1d_bitstamp (open + 24h)"
)


@dataclass(frozen=True)
class FeatureSpec:
    """One feature column: its family, definition, raw sources and when it is knowable."""

    name: str
    family: str
    description: str
    sources: tuple[str, ...]
    availability: str

    @property
    def well_known(self) -> bool:
        return self.name in WELL_KNOWN_FEATURES


def _availability(sources: tuple[str, ...]) -> str:
    if not sources:
        return "calendar: known in advance"
    parts = []
    if any(s in _BAR_SOURCES for s in sources):
        parts.append(_BAR_AVAILABILITY)
    for s in sources:
        if s not in _BAR_SOURCES:
            parts.append(f"{s}: knowable at {SOURCES[s].knowable}")
    return "; ".join(parts)


def _spec(name: str, sources: tuple[str, ...], description: str | None = None) -> FeatureSpec:
    family = next((p for p in FEATURE_PREFIXES if name.startswith(p)), None)
    if family is None:
        raise ValueError(f"feature {name!r} has no family prefix")
    text = WELL_KNOWN_FEATURES.get(name, description)
    if text is None:
        raise ValueError(f"feature {name!r} needs a description")
    return FeatureSpec(name, family, text, sources, _availability(sources))


def _catalogue() -> list[FeatureSpec]:
    bar, binance = _BAR_SOURCES, ("btc_1h",)
    specs: list[FeatureSpec] = []
    add = specs.append

    # ---- px_: price action ------------------------------------------------------------
    for k in (1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365):
        add(_spec(f"px_ret_{k}d", bar, f"ln(close[t] / close[t-{k}])"))
    for k, base in ((7, 90), (30, 90), (90, 365), (180, 365), (365, 365)):
        add(_spec(f"px_mom_z_{k}d", bar,
                  f"px_ret_{k}d / (trailing {base}-day close-to-close daily vol * sqrt({k}))"))
    for n in (7, 20, 50, 100, 200):
        add(_spec(f"px_ma{n}_dist", bar, f"ln(close / SMA{n}(close))"))
    for n in (20, 50, 200):
        add(_spec(f"px_range_pos_{n}d", bar,
                  f"(close - min low) / (max high - min low) over the last {n} bars, in [0, 1]"))
    add(_spec("px_drawdown", bar, "ln(close / running maximum close since the first bar), <= 0"))
    add(_spec("px_rsi_14", bar, "Wilder RSI(14) of daily log returns, scaled to [0, 1]"))
    add(_spec("px_macd_hist", bar,
              "MACD histogram (EMA12 - EMA26 of close, minus its EMA9) divided by close"))
    add(_spec("px_ret_max_30d", bar, "largest daily log return of the last 30 bars"))
    add(_spec("px_ret_min_30d", bar, "smallest daily log return of the last 30 bars"))
    add(_spec("px_clv", bar, "close location in the bar's range, (2 close - high - low) / (high - low), in [-1, 1]"))

    # ---- vol_: volatility (daily log-return units) ------------------------------------
    add(_spec("vol_rv_1d", bar))
    add(_spec("vol_rv_7d", bar))
    add(_spec("vol_rv_30d", bar))
    add(_spec("vol_rv_90d", bar, "sqrt(mean variance_proxy over the last 90 bars), at least 60"))
    for n, mp in ((7, 7), (30, 30), (90, 30), (365, 120)):
        add(_spec(f"vol_cc_{n}d", bar,
                  f"standard deviation of daily log returns over the last {n} bars (at least {mp})"))
    for n in (7, 30):
        add(_spec(f"vol_gk_{n}d", bar, f"sqrt(mean Garman-Klass variance over the last {n} bars)"))
    add(_spec("vol_ewma", bar, "sqrt(EWMA of variance_proxy, lambda 0.94), RiskMetrics-style"))
    add(_spec("vol_ratio_1d_30d", bar, "ln(vol_rv_1d / vol_rv_30d); NaN on bars with imputed variance"))
    add(_spec("vol_ratio_7d_30d", bar, "ln(vol_rv_7d / vol_rv_30d)"))
    add(_spec("vol_ratio_30d_90d", bar, "ln(vol_rv_30d / vol_rv_90d)"))
    add(_spec("vol_ratio_cc_30d_365d", bar, "ln(vol_cc_30d / vol_cc_365d)"))
    for n, mp in ((30, 20), (90, 60)):
        add(_spec(f"vol_volvol_{n}d", bar,
                  f"standard deviation of ln(sqrt(variance_proxy)) over the last {n} bars with a "
                  f"measured (not imputed) variance, at least {mp}"))
    for n, mp in ((30, 30), (90, 60)):
        add(_spec(f"vol_skew_{n}d", bar, f"skewness of daily log returns over the last {n} bars (at least {mp})"))
    for n, mp in ((30, 30), (90, 60)):
        add(_spec(f"vol_kurt_{n}d", bar,
                  f"excess kurtosis of daily log returns over the last {n} bars (at least {mp})"))
    for n, mp in ((30, 30), (90, 60)):
        add(_spec(f"vol_down_share_{n}d", bar,
                  f"share of the sum of squared daily log returns from negative returns, last {n} bars"))

    # ---- vlm_: volume and liquidity -----------------------------------------------------
    venue = ("; computed separately on Binance and on Bitstamp bars so the venue switch in "
             "2017 is not a level shift")
    add(_spec("vlm_z_30d", bar, "z-score of ln(volume in BTC) against the last 30 bars (at least 20)" + venue))
    add(_spec("vlm_z_90d", bar, "z-score of ln(volume in BTC) against the last 90 bars (at least 60)" + venue))
    add(_spec("vlm_trend_7d_30d", bar, "ln(mean volume of the last 7 bars / mean of the last 30)" + venue))
    add(_spec("vlm_trend_30d_90d", bar, "ln(mean volume of the last 30 bars / mean of the last 90)" + venue))
    add(_spec("vlm_usd_z_90d", bar,
              "z-score of ln(close * volume) (dollar volume) against the last 90 bars (at least 60)" + venue))
    add(_spec("vlm_taker_share_1d", binance, "taker-buy share of Binance volume over the bar"))
    add(_spec("vlm_taker_share_7d", binance, "taker-buy share of Binance volume over the last 7 bars"))
    add(_spec("vlm_taker_z_90d", binance, "z-score of vlm_taker_share_1d against the last 90 bars (at least 60)"))
    add(_spec("vlm_trades_z_30d", binance, "z-score of ln(Binance trade count) against the last 30 bars (at least 20)"))
    add(_spec("vlm_illiq_z_365d", bar,
              "z-score of ln(7-bar mean Amihud illiquidity |return| / (close * volume)) against the "
              "last 365 bars (at least 120)" + venue))
    add(_spec("vlm_spot_z_30d", ("onchain",),
              "z-score of ln(Coin Metrics reported spot volume in USD) against its last 30 days (at least 20)"))

    # ---- cal_: calendar and halving cycle -----------------------------------------------
    add(_spec("cal_dow_sin", (), "sin(2 pi * (weekday + hour/24) / 7) of the bar close time (Monday 00:00 = 0)"))
    add(_spec("cal_dow_cos", (), "cos(2 pi * (weekday + hour/24) / 7) of the bar close time"))
    add(_spec("cal_weekend", (), "1.0 if the bar closes on a Saturday or Sunday (UTC), else 0.0"))
    add(_spec("cal_halving_days", (), f"days since the last halving ({', '.join(HALVINGS)})"))
    add(_spec("cal_halving_frac", (),
              f"cal_halving_days / {HALVING_CYCLE_DAYS:g}: fraction of the ~4-year cycle elapsed"))

    # ---- oc_: on-chain (Coin Metrics, transformed on its native daily series) -----------
    oc = ("onchain",)
    add(_spec("oc_mvrv", oc, "MVRV ratio (market value / realized value), CapMVRVCur"))
    add(_spec("oc_mvrv_z", oc))
    for key, col, label, growth in (
        ("adract", "AdrActCnt", "active addresses", (7, 30)),
        ("tx", "TxCnt", "transaction count", (7, 30)),
        ("hash", "HashRate", "hash rate", (30,)),
        ("fee", "FeeTotNtv", "total fees in BTC", (30,)),
    ):
        for k in growth:
            add(_spec(f"oc_{key}_growth_{k}d", oc,
                      f"ln(7-day mean {label} / the same mean {k} days earlier) ({col})"))
        add(_spec(f"oc_{key}_z_365d", oc,
                  f"z-score of ln(7-day mean {label}) against its last 365 days (at least 180) ({col})"))
    add(_spec("oc_hash_ribbon", oc, "ln(30-day mean hash rate / 60-day mean hash rate)"))
    for k in (1, 7, 30):
        add(_spec(f"oc_exflow_{k}d", oc,
                  f"exchange net inflow (FlowInExNtv - FlowOutExNtv) summed over {k} day(s), / SplyCur"))
    for k in (7, 30):
        add(_spec(f"oc_exshare_chg_{k}d", oc,
                  f"ln change over {k} days of the share of supply held on exchanges (SplyExNtv / SplyCur)"))
    add(_spec("oc_puell", oc, "Puell multiple: IssTotUSD / its 365-day mean (at least 300 days)"))
    add(_spec("oc_fee_share_7d", oc, "fees / (fees + issuance) in BTC over the last 7 days"))
    add(_spec("oc_adrbal_growth_30d", oc,
              "ln(7-day mean count of addresses with balance / the same mean 30 days earlier)"))

    # ---- drv_: derivatives ----------------------------------------------------------------
    fu, dv = ("funding",), ("dvol",)
    add(_spec("drv_funding", fu, "latest 8-hourly Binance BTCUSDT perpetual funding rate"))
    add(_spec("drv_funding_1d", fu, "mean funding rate over the last day of fundings (at least 2)"))
    add(_spec("drv_funding_7d", fu))
    add(_spec("drv_funding_30d", fu, "mean funding rate over the last 30 days of fundings (at least 60)"))
    add(_spec("drv_funding_z_90d", fu,
              "z-score of the latest funding rate against the last 90 days of fundings (at least 135)"))
    add(_spec("drv_dvol", dv))
    add(_spec("drv_dvol_chg_1d", dv, "ln(DVOL / DVOL one day earlier)"))
    add(_spec("drv_dvol_chg_7d", dv, "ln(DVOL / DVOL seven days earlier)"))
    add(_spec("drv_dvol_z_90d", dv, "z-score of ln(DVOL) against its last 90 days (at least half the records)"))
    add(_spec("drv_ivrv_spread", ("dvol", *bar), "drv_dvol - vol_rv_30d: implied minus realized daily vol"))
    add(_spec("drv_ivrv_ratio", ("dvol", *bar), "ln(drv_dvol / vol_rv_30d)"))

    # ---- sent_: sentiment and attention -----------------------------------------------------
    add(_spec("sent_fng", ("fng",)))
    add(_spec("sent_fng_chg_7d", ("fng",), "(Fear & Greed - its value 7 days earlier) / 100"))
    add(_spec("sent_fng_z_90d", ("fng",), "z-score of Fear & Greed against its last 90 days (at least 60)"))
    for n, mp in ((30, 20), (90, 60)):
        add(_spec(f"sent_wiki_dev_{n}d", ("wiki",),
                  f"ln(Wikipedia 'Bitcoin' pageviews / their {n}-day mean) (at least {mp} days)"))
    add(_spec("sent_wiki_chg_1d", ("wiki",), "ln(pageviews / pageviews one day earlier)"))
    add(_spec("sent_wiki_chg_7d", ("wiki",), "ln(7-day mean pageviews / the same mean 7 days earlier)"))

    # ---- mac_: macro and cross-asset (Yahoo daily closes, per-instrument sessions) ------------
    mac = ("macro",)
    for key, label in (("spx", "S&P 500"), ("ndx", "Nasdaq Composite"), ("dxy", "US dollar index"), ("gold", "gold futures")):
        for k in (1, 5, 20):
            add(_spec(f"mac_{key}_ret_{k}d", mac, f"log return of the {label} over its last {k} session(s)"))
    add(_spec("mac_vix_z_252d", mac, "z-score of ln(VIX) against its last 252 sessions (at least 126)"))
    add(_spec("mac_vix_chg_5d", mac, "ln(VIX / VIX five sessions earlier)"))
    add(_spec("mac_us10y_chg_5d", mac, "change of the 10-year Treasury yield over 5 sessions, percentage points"))
    add(_spec("mac_us10y_chg_20d", mac, "change of the 10-year Treasury yield over 20 sessions, percentage points"))
    add(_spec("mac_corr_ndx_60d", ("macro", "btc_1h"),
              "correlation of Nasdaq session log returns with BTC log returns over the same "
              "close-to-close intervals (BTC at the 16:00 New York close), last 60 sessions (at least 40)"))

    # ---- stb_: stablecoin supply -------------------------------------------------------------
    for k in (7, 30, 90):
        add(_spec(f"stb_growth_{k}d", ("stablecoins",), f"ln(total USD stablecoin supply / its value {k} days earlier)"))
    return specs


#: Every feature column, in column order.
FEATURES: dict[str, FeatureSpec] = {spec.name: spec for spec in _catalogue()}


def feature_table() -> pd.DataFrame:
    """The feature catalogue as a table (one row per feature, in column order)."""
    rows = [
        {
            "name": s.name,
            "family": s.family,
            "family_description": FEATURE_PREFIXES[s.family],
            "description": s.description,
            "sources": ", ".join(s.sources) if s.sources else "calendar",
            "availability": s.availability,
            "well_known": s.well_known,
        }
        for s in FEATURES.values()
    ]
    return pd.DataFrame(rows).set_index("name")
