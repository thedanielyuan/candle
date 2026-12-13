import hashlib
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from candle.core import utc_index
from candle.lab.depth import archive_day, features

DAY = "2025-02-10"
START = pd.Timestamp(DAY, tz="UTC")
NOON = START + pd.Timedelta(hours=36)


def _fixture(*, incomplete=False):
    stamps = pd.date_range(DAY, periods=24 * 60, freq="min")
    rows = pd.DataFrame({
        "timestamp": stamps.repeat(4),
        "percentage": np.tile([-5, -1, 1, 5], len(stamps)),
        "depth": np.tile([6, 3, 1, 9], len(stamps)),
    })
    if incomplete:
        rows = rows.iloc[1:]
    buf = BytesIO()
    rows.to_csv(buf, compression="zip", index=False)
    payload = buf.getvalue()
    checksum = f"{hashlib.sha256(payload).hexdigest()}  BTCUSDT-bookDepth-{DAY}.zip\n"
    return payload, checksum


def test_depth_only_on_scheduled_day_and_no_early_access():
    table = archive_day(DAY, *_fixture(), NOON)
    index = utc_index([NOON - pd.Timedelta("1h"), NOON, NOON + pd.Timedelta("23h"),
                       NOON + pd.Timedelta("24h")])
    out = features(index, {"book_depth": table})
    pd.testing.assert_index_equal(out.index, index)
    assert (out.dtypes == float).all()
    assert out.iloc[[0, 3]].isna().all().all()
    np.testing.assert_allclose(out.iloc[1:3], [[0.5, -0.2, 4]] * 2)


def test_missing_late_or_unverified_depth_remains_missing():
    index = pd.date_range(NOON, periods=48, freq="h")
    table = archive_day(DAY, *_fixture(), NOON + pd.Timedelta("1ms"))
    empty = features(index, {})
    assert empty.shape == (48, 3) and empty.isna().all().all()
    for data in [table, table.drop(columns="available_s"), table.assign(available_s=np.nan),
                 table.assign(available_s=NOON.timestamp(), depth_total_1pct_btc=np.inf)]:
        pd.testing.assert_frame_equal(features(index, {"book_depth": data}), empty)


def test_future_days_do_not_change_earlier_values():
    table = archive_day(DAY, *_fixture(), NOON)
    index = pd.date_range(NOON, periods=24, freq="h")
    tomorrow = table.shift(1, freq="D").assign(
        available_s=NOON.timestamp() + 86400, depth_imbalance_1pct=-0.9,
    )
    pd.testing.assert_frame_equal(
        features(index, {"book_depth": table}),
        features(index, {"book_depth": pd.concat([table, tomorrow])}),
    )


def test_reject_untrusted_and_incomplete_archives():
    payload, checksum = _fixture()
    with pytest.raises(ValueError, match="SHA256"):
        archive_day(DAY, payload + b"x", checksum, NOON)
    with pytest.raises(ValueError, match="availability"):
        archive_day(DAY, payload, checksum, START)
    with pytest.raises(ValueError, match="Insufficient"):
        archive_day(DAY, *_fixture(incomplete=True), NOON)
