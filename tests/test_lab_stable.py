import numpy as np
import pandas as pd
import pytest

from candle.core import ContractError
from candle.lab.stable import features

DAY = pd.Timedelta(days=1)


def _archive(n=40):
    days = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC", name="time")
    return pd.DataFrame({"total_usd": np.arange(100.0, 100.0 + n), "seen_at": days + DAY}, index=days)


def test_revised_history_and_unknown_times_ineligible():
    table = _archive()
    index = table.index + 2 * DAY
    for raw in ({}, {"stablecoins": table}, {"stablecoins_first_seen": table[["total_usd"]]}):
        out = features(index, raw)
        pd.testing.assert_index_equal(out.index, index)
        assert out.shape == (len(index), 5)
        assert (out.dtypes == float).all() and out.isna().all().all()


def test_daily_release_window_and_expiry():
    table = _archive(2)
    release = table.index[-1] + 2 * DAY
    table.loc[table.index[-1], "seen_at"] = release
    index = pd.date_range(release - pd.Timedelta(hours=1), periods=26, freq="h", name="close")
    out = features(index, {"stablecoins_first_seen": table})
    pd.testing.assert_index_equal(out.index, index)
    assert out.iloc[[0, -1]].isna().all().all()
    np.testing.assert_allclose(out.stable_growth_1d.iloc[1:-1], np.log(101 / 100))
    assert out.iloc[:, 1:].isna().all().all()


def test_windows_and_future_invariance():
    table = _archive()
    table.iloc[29, 0] = 130  # flat on day 30
    index = table.index + 2 * DAY
    out = features(index, {"stablecoins_first_seen": table})
    assert out.count().tolist() == [39, 33, 10, 26, 33]
    weekly = np.log(130 / 123)
    np.testing.assert_allclose(out.iloc[30], [
        0, weekly, np.log(130 / 100), weekly - np.log(123 / 116), 6 / 7,
    ])
    prefix = features(index[:31], {"stablecoins_first_seen": table.iloc[:31]})
    pd.testing.assert_frame_equal(out.iloc[:31], prefix)


@pytest.mark.parametrize("bad", ["absent", "early", "late", "unknown", 0, -1, np.inf, np.nan])
def test_gaps_break_windows(bad):
    table = _archive()
    d = table.index[5]
    if bad == "absent":
        table = table.drop(index=d)
    elif bad == "early":
        table.loc[d, "seen_at"] = d
    elif bad == "late":
        table.loc[d, "seen_at"] = d + 2 * DAY + pd.Timedelta(seconds=1)
    elif bad == "unknown":
        table.loc[d, "seen_at"] = pd.NaT
    else:
        table.loc[d, "total_usd"] = bad
    index = pd.date_range(d + 2 * DAY, periods=32, freq="D")
    out = features(index, {"stablecoins_first_seen": table})
    for col, days in zip(out, [1, 7, 30, 14, 7], strict=True):
        assert out[col].first_valid_index() == index[days + 1]


def test_invalid_receipt_zone_or_observation_stamp_rejected():
    table = _archive()
    with pytest.raises(ContractError, match="seen_at"):
        features(table.index, {"stablecoins_first_seen": table.assign(seen_at=table.index.tz_localize(None))})
    table.index += pd.Timedelta(hours=1)
    with pytest.raises(ContractError, match="midnight"):
        features(table.index, {"stablecoins_first_seen": table})
