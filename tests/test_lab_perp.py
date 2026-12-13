import numpy as np
import pandas as pd

from candle.lab.perp import features


def _table(bps):
    stamps = pd.date_range("2023-01-01", periods=len(bps), freq="8h", tz="UTC")
    return pd.DataFrame({"funding_rate": np.array(bps) / 10_000}, index=stamps)


def test_publication_expiry_and_absent_data():
    table = _table([2, -1])
    index = table.index[0] + pd.to_timedelta([0, 1, 480, 481, 960, 961], unit="min")
    frame = features(index, {"funding": table})
    pd.testing.assert_index_equal(frame.index, index)
    assert (frame.dtypes == float).all()
    np.testing.assert_allclose(frame.perp_funding_bps, [np.nan, 2, 2, -1, -1, np.nan])
    assert frame.iloc[:, 1:].isna().all().all()
    pd.testing.assert_frame_equal(features(index, {}), frame * np.nan)


def test_funding_windows_and_future_invariance():
    table = _table([-2] * 7 + [1] * 14 + [6, 10])
    index = table.index + pd.Timedelta(hours=1)
    frame = features(index, {"funding": table})
    assert np.isnan(frame.perp_funding_dev_7d_bps.iloc[20])
    np.testing.assert_allclose(frame.iloc[21], [6, 8, 5, 6 / 21])
    prefix = features(index[:-1], {"funding": table.iloc[:-1]})
    pd.testing.assert_frame_equal(frame.iloc[:-1], prefix)


def test_missing_or_invalid_settlement_breaks_windows():
    table = _table([1] * 46)
    index = table.index + pd.Timedelta(hours=1)
    for bad in [table.drop(index=table.index[22]), table.copy()]:
        if len(bad) == len(table):
            bad.iloc[22, 0] = np.inf
        frame = features(index, {"funding": bad})
        assert frame.iloc[22].isna().all()
        assert frame.iloc[23:25].perp_funding_1d_bps.isna().all()
        assert frame.perp_funding_1d_bps.iloc[25] == 3
        assert frame.iloc[23:43].perp_funding_negative_share_7d.isna().all()
        assert frame.perp_funding_negative_share_7d.iloc[43] == 0
        assert frame.perp_funding_dev_7d_bps.iloc[44] == 0
