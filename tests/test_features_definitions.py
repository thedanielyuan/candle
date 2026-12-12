"""Feature values equal their documented definitions (recomputed here by brute force)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.core import WELL_KNOWN_FEATURES, utc_timestamp, variance_proxy
from candle.features import FEATURES, build_dataset

from .helpers_features import make_raw_tables

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def raw():
    return make_raw_tables()


@pytest.fixture(scope="module")
def ds(raw):
    return build_dataset(raw)


def _latest(stamps: pd.DatetimeIndex, delay: pd.Timedelta, t: pd.Timestamp, cap: pd.Timedelta):
    """Position of the newest record knowable at t (stamp + delay <= t) within the cap, or None."""
    avail = stamps + delay
    pos = int(np.searchsorted(avail.asi8, t.value, side="right")) - 1
    if pos < 0 or t - avail[pos] > cap:
        return None
    return pos


def _check(got: pd.Series, expected: pd.Series, *, min_finite: int) -> None:
    pd.testing.assert_series_equal(got, expected.reindex(got.index), check_names=False, rtol=1e-10, atol=1e-13)
    assert got.notna().sum() >= min_finite


def test_bar_derived_well_known_features(ds):
    c = ds.bars["close"]
    r1 = np.log(c / c.shift(1))
    proxy = variance_proxy(ds.bars)
    cc90 = r1.rolling(90, min_periods=30).std()
    cc365 = r1.rolling(365, min_periods=120).std()
    expected = {
        "px_ret_1d": r1,
        "px_ret_7d": np.log(c / c.shift(7)),
        "px_ret_30d": np.log(c / c.shift(30)),
        "px_ret_90d": np.log(c / c.shift(90)),
        "px_mom_z_7d": np.log(c / c.shift(7)) / (cc90 * np.sqrt(7)),
        "px_mom_z_30d": np.log(c / c.shift(30)) / (cc90 * np.sqrt(30)),
        "px_mom_z_90d": np.log(c / c.shift(90)) / (cc365 * np.sqrt(90)),
        "px_ma200_dist": np.log(c / c.rolling(200, min_periods=200).mean()),
        "vol_rv_1d": np.sqrt(proxy),
        "vol_rv_7d": np.sqrt(proxy.rolling(7, min_periods=7).mean()),
        "vol_rv_30d": np.sqrt(proxy.rolling(30, min_periods=30).mean()),
    }
    for name, exp in expected.items():
        _check(ds.features[name], exp, min_finite=len(ds) - 400)


def test_drv_dvol_is_the_latest_hourly_close_as_daily_vol(ds, raw):
    dv = raw["dvol"]
    exp = []
    for t in ds.index:
        pos = _latest(dv.index, HOUR, t, 3 * DAY)
        exp.append(np.nan if pos is None else dv["close"].iloc[pos] / 100.0 / np.sqrt(365.0))
    _check(ds.features["drv_dvol"], pd.Series(exp, index=ds.index), min_finite=250)


def test_drv_dvol_from_daily_candles_waits_for_the_candle_to_close():
    raw = make_raw_tables(dvol_resolution="1D")
    ds = build_dataset(raw, anchor_hour=7)
    dv = raw["dvol"]
    exp = []
    for t in ds.index:
        pos = _latest(dv.index, DAY, t, 3 * DAY)
        exp.append(np.nan if pos is None else dv["close"].iloc[pos] / 100.0 / np.sqrt(365.0))
    _check(ds.features["drv_dvol"], pd.Series(exp, index=ds.index), min_finite=250)
    assert ds.meta["dvol_resolution"] == "1d"


@pytest.mark.parametrize("anchor", [0, 5])
def test_drv_funding_7d_is_the_mean_rate_of_the_last_7_days(raw, anchor):
    ds = build_dataset(raw, anchor_hour=anchor)
    f = raw["funding"]["funding_rate"]
    avail = f.index + pd.Timedelta(minutes=1)
    exp = []
    for t in ds.index:
        window = f[(avail <= t) & (avail > t - 7 * DAY)]
        exp.append(window.mean() if len(window) >= 14 else np.nan)
    _check(ds.features["drv_funding_7d"], pd.Series(exp, index=ds.index), min_finite=450)


def test_oc_mvrv_z_uses_the_trailing_4_year_distribution_known_at_t(ds, raw):
    m = raw["onchain"]["CapMVRVCur"].dropna()
    exp = []
    for t in ds.index:
        pos = _latest(m.index, 2 * DAY, t, 10 * DAY)
        if pos is None:
            exp.append(np.nan)
            continue
        d = m.index[pos]
        hist = m[(m.index > d - pd.Timedelta(days=1461)) & (m.index <= d)]
        exp.append((m.iloc[pos] - hist.mean()) / hist.std() if len(hist) >= 365 else np.nan)
    _check(ds.features["oc_mvrv_z"], pd.Series(exp, index=ds.index), min_finite=len(ds) - 5)


def test_sent_fng_is_the_latest_published_value_over_100(ds, raw):
    v = raw["fng"]["value"]
    exp = []
    for t in ds.index:
        pos = _latest(v.index, HOUR, t, 5 * DAY)
        exp.append(np.nan if pos is None else v.iloc[pos] / 100.0)
    got = ds.features["sent_fng"]
    _check(got, pd.Series(exp, index=ds.index), min_finite=1000)
    assert got.dropna().between(0.0, 1.0).all()


def test_every_well_known_feature_is_catalogued_with_its_documented_definition():
    for name, definition in WELL_KNOWN_FEATURES.items():
        assert FEATURES[name].description == definition
        assert FEATURES[name].well_known


def test_session_returns_skip_each_instruments_holidays(ds, raw):
    ndx = raw["macro"]["nasdaq"].dropna()
    ret5 = np.log(ndx / ndx.shift(5))
    exp = []
    for t in ds.index:
        pos = _latest(ndx.index, 22 * HOUR, t, 7 * DAY)
        exp.append(np.nan if pos is None else ret5.iloc[pos])
    _check(ds.features["mac_ndx_ret_5d"], pd.Series(exp, index=ds.index), min_finite=700)


def test_btc_nasdaq_correlation_aligns_btc_to_the_new_york_close(ds, raw):
    ndx = raw["macro"]["nasdaq"].dropna()
    hourly_close = raw["btc_1h"]["close"]
    close_at = hourly_close.copy()
    close_at.index = hourly_close.index + HOUR  # an hourly close is knowable at open + 1h
    target = pd.DatetimeIndex(
        [(pd.Timestamp(d.date()) + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
         for d in ndx.index]
    ).as_unit("ns")
    btc = close_at.reindex(target).to_numpy()  # every hour exists at a US close in this data
    sel = ~np.isnan(btc)
    pair = pd.DataFrame({"n": np.log(ndx.to_numpy()), "b": np.log(btc)}, index=ndx.index)[sel].diff()
    t = utc_timestamp("2020-09-01")
    pos = _latest(pair.index, 22 * HOUR, t, 7 * DAY)
    window = pair.iloc[pos - 59 : pos + 1]
    assert ds.features.loc[t, "mac_corr_ndx_60d"] == pytest.approx(window["n"].corr(window["b"]), rel=1e-9)


def test_on_chain_and_attention_transforms(ds, raw):
    t = utc_timestamp("2020-08-15")
    oc = raw["onchain"]
    d = t - 2 * DAY  # newest on-chain day knowable at midnight t
    flow = (oc["FlowInExNtv"] - oc["FlowOutExNtv"]).loc[d - 6 * DAY : d].sum() / oc.loc[d, "SplyCur"]
    assert ds.features.loc[t, "oc_exflow_7d"] == pytest.approx(flow, rel=1e-10)
    iss = oc["IssTotUSD"]
    assert ds.features.loc[t, "oc_puell"] == pytest.approx(iss[d] / iss.loc[d - 364 * DAY : d].mean(), rel=1e-10)
    w = raw["wiki"]["views"]
    wd = t - 2 * DAY
    assert ds.features.loc[t, "sent_wiki_dev_30d"] == pytest.approx(
        np.log(w[wd] / w.loc[wd - 29 * DAY : wd].mean()), rel=1e-10
    )
    s = raw["stablecoins"]["total_usd"]
    sd = t - DAY
    assert ds.features.loc[t, "stb_growth_30d"] == pytest.approx(np.log(s[sd] / s[sd - 30 * DAY]), rel=1e-10)


def test_calendar_features():
    raw = make_raw_tables(now="2020-06-01")
    for anchor in (0, 13):
        ds = build_dataset(raw, anchor_hour=anchor)
        f = ds.features
        t = utc_timestamp(f"2020-05-16 {anchor:02d}:00")  # a Saturday, 5 days after the 2020 halving
        phase = (5 + anchor / 24.0) / 7.0
        assert f.loc[t, "cal_dow_sin"] == pytest.approx(np.sin(2 * np.pi * phase))
        assert f.loc[t, "cal_dow_cos"] == pytest.approx(np.cos(2 * np.pi * phase))
        assert f.loc[t, "cal_weekend"] == 1.0 and f.loc[t - 2 * DAY, "cal_weekend"] == 0.0
        assert f.loc[t, "cal_halving_days"] == pytest.approx(5.0 + anchor / 24.0)
        # six days earlier the last halving was the 2016 one
        before = t - 6 * DAY
        assert f.loc[before, "cal_halving_days"] == pytest.approx((before - utc_timestamp("2016-07-09")) / DAY)
        assert f.loc[t, "cal_halving_frac"] == pytest.approx((5.0 + anchor / 24.0) / 1458.0)
