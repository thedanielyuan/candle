"""Truncation invariance (no look-ahead), scale invariance (no raw levels), structure."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from candle.core import FEATURE_PREFIXES, WELL_KNOWN_FEATURES, Dataset, utc_timestamp
from candle.features import FEATURES, SOURCES, build_dataset, feature_table

from .helpers_features import make_raw_tables, scale_units, truncate_stamps

CUTS = ("2019-03-15 00:00", "2019-11-02 07:00", "2020-04-20 13:37", "2020-09-30 23:59:59", "2020-12-30 05:00")


@pytest.fixture(scope="module")
def raw():
    return make_raw_tables()


@pytest.fixture(scope="module")
def full(raw):
    return {anchor: build_dataset(raw, anchor_hour=anchor) for anchor in (0, 7, 13)}


def _rows_up_to(ds: Dataset, t: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    return ds.bars.loc[:t], ds.features.loc[:t]


@pytest.mark.parametrize("anchor", [0, 7, 13])
@pytest.mark.parametrize("cut", CUTS)
def test_rows_up_to_t_do_not_depend_on_anything_after_t(raw, full, anchor, cut):
    t = utc_timestamp(cut)
    bars, feats = _rows_up_to(full[anchor], t)
    at_end = build_dataset(raw, anchor_hour=anchor, end=t)
    assert at_end.index[-1] <= t
    # removing records stamped >= t can keep an hourly bar that opened before t and closes after
    # it, so that build may have one more row: only rows up to t are compared
    stamped = build_dataset(truncate_stamps(raw, t), anchor_hour=anchor)
    for label, ds in (("end=t", at_end), ("records stamped >= t removed", stamped)):
        got_bars, got_feats = _rows_up_to(ds, t)
        pd.testing.assert_frame_equal(got_bars, bars, check_exact=True, obj=f"bars ({label})")
        pd.testing.assert_frame_equal(got_feats, feats, check_exact=True, obj=f"features ({label})")


def test_garbage_after_t_does_not_leak_into_rows_up_to_t(raw, full):
    """Replace every record after t with wild values: rows up to t must not move."""
    t = utc_timestamp("2020-05-05 13:00")
    rng = np.random.default_rng(5)
    noisy = {}
    for name, frame in raw.items():
        frame = frame.copy()
        later = frame.index >= t
        frame.loc[later] = frame.loc[later].to_numpy() * np.exp(rng.normal(0.0, 1.0, size=(later.sum(), frame.shape[1])))
        noisy[name] = frame
    ds = build_dataset(noisy, anchor_hour=13)
    bars, feats = _rows_up_to(full[13], t)
    pd.testing.assert_frame_equal(ds.bars.loc[:t], bars, check_exact=True)
    pd.testing.assert_frame_equal(ds.features.loc[:t], feats, check_exact=True)
    assert not np.allclose(ds.bars["close"].loc[t:].iloc[1:], full[13].bars["close"].loc[t:].iloc[1:])


def test_features_do_not_change_when_units_change(raw):
    factors = {"usd": 10.0, "btc": 3.0, "count": 7.0, "hash": 1e3, "pageviews": 4.0,
               "spx": 2.0, "nasdaq": 5.0, "dxy": 0.5, "gold": 3.0, "vix": 2.0}
    scaled_raw = scale_units(raw, factors)
    for anchor in (0, 13):
        base = build_dataset(raw, anchor_hour=anchor)
        scaled = build_dataset(scaled_raw, anchor_hour=anchor)
        np.testing.assert_allclose(scaled.bars["close"], 10.0 * base.bars["close"], rtol=1e-12)
        pd.testing.assert_frame_equal(scaled.features, base.features, check_exact=False, rtol=1e-7, atol=1e-9)
        # the comparison is not vacuous: most of the matrix is populated
        assert base.features.notna().to_numpy().mean() > 0.8


@pytest.mark.parametrize("subset", ["all", "btc_1h only"])
def test_feature_matrix_structure(raw, subset, caplog):
    tables = raw if subset == "all" else {"btc_1h": raw["btc_1h"]}
    with caplog.at_level(logging.WARNING, logger="candle.features"):
        ds = build_dataset(tables, anchor_hour=0)
    assert not caplog.records, [r.getMessage() for r in caplog.records]
    f = ds.features
    assert list(f.columns) == list(FEATURES)
    assert (f.dtypes == np.float64).all()
    assert not np.isinf(f.to_numpy()).any()
    assert (ds.bars.dtypes == np.float64).all()
    for name in f.columns:
        assert any(name.startswith(p) for p in FEATURE_PREFIXES), name
    if subset == "all":
        empty = [n for n in f.columns if f[n].isna().all()]
        assert not empty, f"catalogued features never produced: {empty}"
        assert f.iloc[-1].notna().all(), "the live (last) row has every source"


def test_catalogue():
    assert 80 <= len(FEATURES) <= 130
    assert set(WELL_KNOWN_FEATURES) <= set(FEATURES)
    table = feature_table()
    assert list(table.index) == list(FEATURES)
    assert set(table.columns) >= {"family", "description", "sources", "availability", "well_known"}
    assert table["well_known"].sum() == len(WELL_KNOWN_FEATURES)
    for name, spec in FEATURES.items():
        assert name.startswith(spec.family) and spec.family in FEATURE_PREFIXES
        assert spec.description and spec.availability
        assert set(spec.sources) <= set(SOURCES), name
    # every family is represented
    assert set(table["family"]) == set(FEATURE_PREFIXES)
