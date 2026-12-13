"""Calendar alignment and invariance at hourly forecast origins."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.sessions import features


def _bars(start: str, hours: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC", name="close_time")
    return pd.DataFrame({"close": np.arange(hours, dtype=float)}, index=index)


def test_clocks_keep_the_grid_and_ignore_prices_and_outages():
    bars = _bars("2025-01-03 23:00", 74)
    full = features(bars)
    assert full.index.identical(bars.index)
    assert full.shape == (74, 10)
    assert (full.dtypes == np.float64).all()
    assert np.isfinite(full.values).all()
    bars.iloc[2:60] = np.nan
    pd.testing.assert_frame_equal(features(bars.iloc[:63]), full.iloc[:63])
    assert full.sess_weekend.tolist() == [0] + [1] * 48 + [0] * 25
    monday = full.iloc[49]
    np.testing.assert_allclose(
        monday[["sess_hour_sin", "sess_hour_cos", "sess_week_sin", "sess_week_cos"]], [0, 1, 0, 1]
    )
    assert monday.sess_tokyo == 1
    assert not full.iloc[1:49][["sess_tokyo", "sess_london", "sess_new_york"]].any().any()


@pytest.mark.parametrize(
    "date,london_start,ny_start",
    [("2025-01-06", 8, 14), ("2025-03-17", 8, 13), ("2025-07-07", 7, 13), ("2025-10-27", 8, 13)],
)
def test_independent_dst_and_local_half_hours(date, london_start, ny_start):
    day = features(_bars(date, 24))
    assert day.sess_london.iloc[london_start : london_start + 9].tolist() == [1] * 8 + [0.5]
    assert day.sess_london.sum() == 8.5
    assert day.sess_new_york.iloc[ny_start : ny_start + 7].tolist() == [0.5] + [1] * 6
    assert day.sess_new_york.sum() == 6.5


def test_funding_boundaries_start_at_first_scheduled_settlement():
    clock = features(_bars("2019-09-09 23:00", 26))
    assert np.flatnonzero(clock.sess_funding_now).tolist() == [9, 17, 25]
    assert np.flatnonzero(clock.sess_funding_next).tolist() == [8, 16, 24]
