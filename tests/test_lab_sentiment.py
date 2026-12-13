import numpy as np
import pandas as pd
import pytest

from candle.core import ContractError
from candle.lab.sentiment import features


DAYS = pd.date_range("2024-02-01", periods=20, freq="D", tz="UTC", name="time")
HOUR = pd.Timedelta(hours=1)
DAY = 24 * HOUR


def _raw():
    return {
        "fng": pd.DataFrame({"value": np.arange(20.)}, index=DAYS),
        "wiki_first_seen": pd.DataFrame({"views": np.arange(1., 21.), "seen_at": DAYS + 2 * DAY}, index=DAYS),
    }


def test_release_and_expiry():
    raw = _raw()
    idx = pd.date_range(DAYS[0], periods=26, freq="h", name="close")
    out = features(idx, {"fng": raw["fng"].iloc[:1]})
    pd.testing.assert_index_equal(out.index, idx)
    assert (out.dtypes == float).all()
    assert out.iloc[[0, -1]].isna().all().all()
    assert out.sent_fng.iloc[1:-1].eq(0).all()
    assert out.iloc[:, 1:].isna().all().all()


def test_full_windows_future_invariance_and_exact_release():
    raw = _raw()
    idx = DAYS + HOUR
    out = features(idx, raw)
    np.testing.assert_allclose(out.iloc[9], [.09, .01, .07, np.log(8/4)])
    assert out.count().tolist() == [20, 19, 13, 11]
    before = features(idx[:10], {"fng": raw["fng"].iloc[:10], "wiki_first_seen": raw["wiki_first_seen"].iloc[:8]})
    pd.testing.assert_frame_equal(out.iloc[:10], before)
    assert features(DAYS, raw).sent_wiki_dev_7d.first_valid_index() == DAYS[9]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 101, "absent"])
def test_invalid_day_breaks_week(bad):
    raw = _raw()
    if bad == "absent":
        raw["fng"] = raw["fng"].drop(DAYS[8])
    else:
        raw["fng"].loc[DAYS[8], "value"] = bad
    out = features(DAYS + HOUR, raw)
    assert out.iloc[8, :3].isna().all()
    assert out.sent_fng_chg_7d.iloc[8:].first_valid_index() == DAYS[16] + HOUR


def test_no_revision_backfill_or_partial_traffic():
    table = _raw()["wiki_first_seen"]
    for raw in ({}, {"wiki": table}, {"wiki_first_seen": table[["views"]]}):
        assert features(DAYS, raw).isna().all().all()
    for stamp in (pd.NaT, DAYS[7] + HOUR, DAYS[9] + HOUR):
        table.loc[DAYS[7], "seen_at"] = stamp
        out = features(DAYS, {"wiki_first_seen": table})
        assert out.sent_wiki_dev_7d.first_valid_index() == DAYS[17]
    with pytest.raises(ContractError, match="UTC"):
        features(DAYS, {"wiki_first_seen": table.assign(seen_at=DAYS.tz_localize(None))})
