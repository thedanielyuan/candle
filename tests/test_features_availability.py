"""Availability: a raw record affects features exactly from its availability time onward."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from candle.core import utc_timestamp
from candle.features import FEATURES, available_at, build_dataset
from candle.features.external import MACRO_INPUTS

from .helpers_features import make_raw_tables

DAY = pd.Timedelta(days=1)

OPTIONAL = ("btc_1d_bitstamp", "onchain", "funding", "dvol", "fng", "macro", "stablecoins", "wiki")


@pytest.fixture(scope="module")
def raw():
    return make_raw_tables()


@pytest.fixture(scope="module")
def raw_daily_dvol():
    return make_raw_tables(dvol_resolution="1D")


def _first_change(a, b) -> pd.Timestamp | None:
    """First row where the bars or any feature differ between two datasets on the same index."""
    assert a.index.equals(b.index)
    fa = np.hstack([a.features.to_numpy(), a.bars.to_numpy()])
    fb = np.hstack([b.features.to_numpy(), b.bars.to_numpy()])
    same = np.isclose(fa, fb, rtol=1e-13, atol=0.0, equal_nan=True)
    changed = ~same.all(axis=1)
    return a.index[changed][0] if changed.any() else None


def _spiked(raw, table: str, column: str, stamp: str, factor: float):
    out = dict(raw)
    frame = raw[table].copy()
    ts = utc_timestamp(stamp)
    assert np.isfinite(frame.loc[ts, column]), f"no value to spike at {ts}"
    frame.loc[ts, column] = frame.loc[ts, column] * factor
    out[table] = frame
    return out


# (table, column, stamp, anchor, first row that may change)
SPIKES = [
    ("btc_1h", "close", "2020-06-10 13:00", 14, "2020-06-10 14:00"),  # available exactly at the bar close
    ("btc_1h", "close", "2020-06-10 13:00", 0, "2020-06-11 00:00"),
    ("btc_1d_bitstamp", "close", "2018-03-10", 0, "2018-03-11 00:00"),  # history extension
    # Binance lacks the hours before 2020-02-11 00:00: that bar's close comes from Bitstamp
    ("btc_1d_bitstamp", "close", "2020-02-10", 0, "2020-02-11 00:00"),
    ("onchain", "CapMVRVCur", "2020-06-10", 0, "2020-06-12 00:00"),
    ("onchain", "CapMVRVCur", "2020-06-10", 5, "2020-06-12 05:00"),
    ("funding", "funding_rate", "2020-06-10 08:00", 8, "2020-06-11 08:00"),  # 08:01 misses the 08:00 bar
    ("funding", "funding_rate", "2020-06-10 08:00", 0, "2020-06-11 00:00"),
    ("dvol", "close", "2020-06-10 13:00", 14, "2020-06-10 14:00"),
    ("fng", "value", "2020-06-10", 1, "2020-06-10 01:00"),
    ("fng", "value", "2020-06-10", 0, "2020-06-11 00:00"),
    ("macro", "nasdaq", "2020-06-10", 22, "2020-06-10 22:00"),
    ("macro", "nasdaq", "2020-06-10", 0, "2020-06-11 00:00"),
    ("macro", "vix", "2020-06-10", 21, "2020-06-11 21:00"),
    # futures settle after midnight UTC: gold/dxy of session D are knowable at D + 30h
    ("macro", "gold", "2020-06-10", 0, "2020-06-12 00:00"),
    ("macro", "gold", "2020-06-10", 6, "2020-06-11 06:00"),
    ("macro", "dxy", "2020-06-10", 5, "2020-06-12 05:00"),
    ("stablecoins", "total_usd", "2020-06-10", 0, "2020-06-11 00:00"),
    ("wiki", "views", "2020-06-10", 0, "2020-06-12 00:00"),
    ("wiki", "views", "2020-06-10", 23, "2020-06-12 23:00"),
]


@pytest.mark.parametrize("table,column,stamp,anchor,first", SPIKES)
def test_a_spike_first_affects_the_row_at_its_availability(raw, table, column, stamp, anchor, first):
    base = build_dataset(raw, anchor_hour=anchor)
    spiked = build_dataset(_spiked(raw, table, column, stamp, 1.7), anchor_hour=anchor)
    assert _first_change(base, spiked) == utc_timestamp(first)


@pytest.mark.parametrize("anchor,first", [(0, "2020-06-11 00:00"), (23, "2020-06-11 23:00")])
def test_a_daily_dvol_candle_is_knowable_only_once_closed(raw_daily_dvol, anchor, first):
    base = build_dataset(raw_daily_dvol, anchor_hour=anchor)
    spiked = build_dataset(_spiked(raw_daily_dvol, "dvol", "close", "2020-06-10", 1.7), anchor_hour=anchor)
    assert _first_change(base, spiked) == utc_timestamp(first)


def test_available_at_implements_the_contract_table(raw, raw_daily_dvol):
    stamp = {name: raw[name].index[:3] for name in raw}
    expected = {
        "btc_1h": pd.Timedelta(hours=1), "btc_1d_bitstamp": DAY, "onchain": 2 * DAY,
        "funding": pd.Timedelta(minutes=1), "dvol": pd.Timedelta(hours=1), "fng": pd.Timedelta(hours=1),
        "macro": pd.Timedelta(hours=22), "stablecoins": DAY, "wiki": 2 * DAY,
    }
    for name, delay in expected.items():
        assert available_at(name, stamp[name]).equals(stamp[name] + delay), name
    daily = raw_daily_dvol["dvol"].index[:3]
    assert available_at("dvol", daily).equals(daily + DAY)
    for col in ("gold", "dxy"):
        assert available_at("macro", stamp["macro"], col).equals(stamp["macro"] + pd.Timedelta(hours=30))
    assert available_at("macro", stamp["macro"], "spx").equals(stamp["macro"] + pd.Timedelta(hours=22))


@pytest.mark.parametrize("col", ["gold", "dxy"])
def test_futures_session_close_is_not_visible_at_midnight_utc_but_is_at_06h(raw, col):
    d = utc_timestamp("2020-06-10")
    feature = f"mac_{col}_ret_1d"
    series = np.log(raw["macro"][col].dropna())
    ret = series.diff()
    at_midnight = build_dataset(raw, end=d + DAY, anchor_hour=0)
    at_six = build_dataset(raw, end=d + DAY + pd.Timedelta(hours=6), anchor_hour=6)
    assert at_midnight.index[-1] == d + DAY and at_six.index[-1] == d + DAY + pd.Timedelta(hours=6)
    previous = ret.loc[: d - DAY].iloc[-1]
    assert at_midnight.features[feature].iloc[-1] == pytest.approx(previous)  # session D not yet visible
    assert at_six.features[feature].iloc[-1] == pytest.approx(ret.loc[d])  # visible from D+1 06:00
    # an equity index of the same session is already visible at midnight
    spx = np.log(raw["macro"]["spx"].dropna()).diff()
    assert at_midnight.features["mac_spx_ret_1d"].iloc[-1] == pytest.approx(spx.loc[d])


# (table, last stamp kept, last row still valid at anchor 0, first row blanked, raw columns)
STALE = [
    ("onchain", "2020-06-10", "2020-06-22", "2020-06-23", None),  # available 06-12 00:00, cap 10 days
    ("funding", "2020-06-10 16:00", "2020-06-13", "2020-06-14", None),  # available 16:01, cap 3 days
    ("dvol", "2020-06-10 13:00", "2020-06-13", "2020-06-14", None),
    ("fng", "2020-06-10", "2020-06-15", "2020-06-16", None),
    ("macro", "2020-06-10", "2020-06-17", "2020-06-18", ("spx", "nasdaq", "vix", "us10y")),
    ("macro", "2020-06-10", "2020-06-18", "2020-06-19", ("gold", "dxy")),  # available 06-11 06:00
    ("stablecoins", "2020-06-10", "2020-06-21", "2020-06-22", None),  # cap reached exactly at 06-21 00:00
    ("wiki", "2020-06-10", "2020-06-22", "2020-06-23", None),
]


def _features_of(table: str) -> list[str]:
    return [n for n, s in FEATURES.items() if table in s.sources]


@pytest.mark.parametrize("table,last_stamp,last_valid,first_blank,columns", STALE)
def test_a_dead_source_turns_into_missing_data_after_its_staleness_cap(
    raw, table, last_stamp, last_valid, first_blank, columns
):
    cut = dict(raw)
    cut[table] = raw[table].loc[: utc_timestamp(last_stamp)]
    if table == "onchain":  # the newest kept day must carry values
        assert cut[table]["CapMVRVCur"].notna().iloc[-1]
    ds = build_dataset(cut)
    names = _features_of(table)
    if columns is not None:
        names = [n for n in names if MACRO_INPUTS[n] in columns]
    f = ds.features[names]
    valid, blank = utc_timestamp(last_valid), utc_timestamp(first_blank)
    assert blank - valid == DAY
    assert f.loc[valid].notna().sum() >= max(1, len(names) // 2), "values must persist up to the cap"
    assert f.loc[blank:].isna().all().all(), "values must not be frozen beyond the cap"
    # until the cap, the value of the last record is held unchanged from the row it appears on
    # (features that also use the daily bars, like implied-minus-realized vol, keep moving)
    native = [n for n in names if "btc_1d_bitstamp" not in FEATURES[n].sources]
    appears = available_at(table, cut[table].index[-1:], None if columns is None else columns[0])[0]
    first_row = ds.index[ds.index >= appears][0]
    still = f.loc[valid, native].notna()
    pd.testing.assert_series_equal(f.loc[first_row, native][still], f.loc[valid, native][still], check_names=False)
    assert first_row < valid


@pytest.mark.parametrize("table", OPTIONAL)
def test_an_absent_optional_table_gives_nan_columns_and_changes_nothing_else(raw, table):
    full = build_dataset(raw)
    without = build_dataset({k: v for k, v in raw.items() if k != table})
    assert list(without.features.columns) == list(full.features.columns) == list(FEATURES)
    dependent = _features_of(table)
    if table == "btc_1d_bitstamp":  # the bars themselves change: no history extension
        assert without.index[0] == full.meta["first_binance_bar"]
        assert without.meta["splice_ratio"] is None
        return
    assert without.features[dependent].isna().all().all()
    others = [n for n in FEATURES if n not in dependent]
    pd.testing.assert_frame_equal(without.features[others], full.features[others])
    pd.testing.assert_frame_equal(without.bars, full.bars)


def test_only_btc_1h_is_required(raw):
    ds = build_dataset({"btc_1h": raw["btc_1h"]}, anchor_hour=9)
    assert list(ds.features.columns) == list(FEATURES)
    bar_only = [n for n, s in FEATURES.items() if set(s.sources) <= {"btc_1h", "btc_1d_bitstamp"}]
    assert ds.features[bar_only].notna().any().all()
    assert ds.features.drop(columns=bar_only).isna().all().all()
    assert ds.meta["sources"] == ["btc_1h"]


def test_end_hides_everything_not_yet_knowable(raw):
    end = utc_timestamp("2020-06-10 21:30")
    ds = build_dataset(raw, end=end, anchor_hour=21)
    assert ds.index[-1] == utc_timestamp("2020-06-10 21:00")
    for name, newest in ds.meta["freshness"].items():
        assert newest <= end, name
    # the 2020-06-10 session (knowable 22:00) is not visible at 21:30
    assert ds.meta["freshness"]["macro"] == utc_timestamp("2020-06-09 22:00")


def test_freshness_describes_what_the_last_row_can_see(raw):
    ds = build_dataset(raw)
    last = ds.index[-1]  # 2021-01-01 00:00
    assert all(v <= last for v in ds.meta["freshness"].values())
    # the newest on-chain day (2020-12-31) is only knowable on 2021-01-02
    assert ds.meta["freshness"]["onchain"] == utc_timestamp("2021-01-01 00:00")
    assert ds.meta["freshness"]["funding"] == utc_timestamp("2020-12-31 16:01")


def test_an_empty_or_unknown_table_is_treated_as_absent(raw, caplog):
    tables = dict(raw)
    tables["wiki"] = raw["wiki"].iloc[:0]
    tables["something_else"] = raw["wiki"]
    with caplog.at_level(logging.WARNING, logger="candle.features"):
        ds = build_dataset(tables)
    assert ds.features[_features_of("wiki")].isna().all().all()
    assert "wiki" not in ds.meta["sources"]
    assert not caplog.records


def test_a_column_the_source_dropped_becomes_nan_with_a_warning(raw, caplog):
    tables = dict(raw)
    tables["onchain"] = raw["onchain"].drop(columns=["HashRate"])
    with caplog.at_level(logging.WARNING, logger="candle.features"):
        ds = build_dataset(tables)
    assert any("HashRate" in r.getMessage() for r in caplog.records)
    assert ds.features[["oc_hash_growth_30d", "oc_hash_z_365d", "oc_hash_ribbon"]].isna().all().all()
    assert ds.features["oc_mvrv"].notna().any()
