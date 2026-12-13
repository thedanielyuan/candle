import numpy as np
import pandas as pd
import pytest

from candle.core import ContractError
from candle.lab.macro import features

H = pd.Timedelta(hours=1)
DAYS = pd.date_range("2024-01-04", periods=3, freq="B", tz="UTC")


def test_release_weekend_expiry_and_prefix():
    data = pd.DataFrame({"spx": [100, 110, 99], "us10y": [4, 4.1, 4]}, index=DAYS)
    release = DAYS[1] + 22 * H
    index = pd.date_range(release - H, periods=171, freq="h", name="close")
    out = features(index, {"macro": data})
    assert out.iloc[[0, -1]].isna().all().all()
    np.testing.assert_allclose(out.macro_spx_ret.iloc[1:73], np.log(1.1))
    np.testing.assert_allclose(out.macro_spx_ret.iloc[73:-1], np.log(.9))
    np.testing.assert_allclose(out.macro_us10y_bp.iloc[73:-1], -10)
    pd.testing.assert_frame_equal(out.iloc[:73], features(index[:73], {"macro": data.iloc[:2]}))


def test_vintage_and_delay():
    data = pd.DataFrame({"gold": [100, 110, 99], "dxy": [9, 10, 11]}, index=DAYS)
    idx = pd.DatetimeIndex([DAYS[1] + 29 * H, DAYS[1] + 30 * H, DAYS[2] + 30 * H])
    assert features(idx, {"macro": data}).isna().all().all()
    data["gold_seen_at"] = DAYS + pd.to_timedelta([24, 30, 31], unit="h")
    out = features(idx, {"macro_first_seen": data})
    np.testing.assert_allclose(out.macro_gold_ret, [np.nan, np.log(1.1), np.nan])
    assert out.macro_dxy_ret.isna().all()


def test_eth_requires_consecutive_completed_hours():
    index = pd.date_range(DAYS[0], periods=5, freq="h")
    eth = pd.DataFrame({"close": [1, 2, 3]}, index=index[[0, 1, 3]])
    out = features(index, {"eth_1h": eth})
    np.testing.assert_allclose(out.macro_eth_ret_1h, [np.nan, np.nan, np.log(2), np.nan, np.nan])


def test_long_gap_and_invalid_price():
    days = pd.DatetimeIndex([DAYS[0], DAYS[1], DAYS[1] + 7 * 24 * H])
    prices = pd.DataFrame({"nasdaq": [1, 2, 3], "vix": [1, np.inf, 5]}, index=days)
    out = features(days + 22 * H, {"macro": prices})
    assert out.count().sum() == 1
    assert out.macro_nasdaq_ret.iloc[1] == pytest.approx(np.log(2))
    with pytest.raises(ContractError):
        features(days, {"macro": prices.set_axis(days + H)})


def test_missing_sources():
    for index in (DAYS, DAYS[:0]):
        out = features(index, {})
        pd.testing.assert_index_equal(index, out.index)
        assert (out.dtypes == float).all() and out.isna().all().all()
