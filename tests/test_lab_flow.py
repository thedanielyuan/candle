"""Synthetic checks for completed-bar spot flow."""

import numpy as np
import pandas as pd
import pytest

from candle.lab.flow import features


def _bars():
    return pd.DataFrame(
        dict(open=10., high=12., low=8., close=11., volume=10., taker_buy_volume=8.),
        index=pd.date_range("2020-01-01", periods=80, freq="h", tz="UTC", name="close_time"),
    )


def test_weighted_imbalance_signs_and_rejection():
    bars = _bars()
    bars.loc[bars.index[5], ["volume", "taker_buy_volume"]] = [30, 3]
    x = features(bars)
    assert x.index.equals(bars.index)
    assert x.shape[1] <= 12 and x.dtypes.eq("float64").all()
    assert x.flow_imbalance_1h.iloc[5] == pytest.approx(-.8)
    assert x.flow_imbalance_4h.iloc[5] == pytest.approx((3 * 6 - 24) / 60)
    assert x.flow_absorption_1h.iloc[5] == pytest.approx(-.8 * 3 / 4)
    assert x.flow_absorption_1h.iloc[4] == pytest.approx(.6 / 4)
    assert x.flow_persistence_6h.iloc[5] == pytest.approx(4 / 6)
    assert x.flow_gross_24h.iloc[23] == pytest.approx((23 * 6 + 24) / 260)


def test_prior_day_scale_and_prefix_invariance():
    bars = _bars()
    bars.loc[bars.index[24], ["volume", "taker_buy_volume"]] = [20, 16]
    x = features(bars)
    assert x.flow_effort_1h.iloc[:24].isna().all()
    assert x.flow_effort_1h.iloc[24] == pytest.approx(2)
    assert x.flow_excess_effort_1h.iloc[24] == pytest.approx(1)
    pd.testing.assert_frame_equal(x.iloc[:40], features(bars.iloc[:40]))


@pytest.mark.parametrize("field,value", [
    ("volume", 0), ("taker_buy_volume", 11), ("taker_buy_volume", np.nan),
    ("open", np.inf), ("low", 11),
])
def test_invalid_hour_breaks_each_rolling_window(field, value):
    bars = _bars()
    bars.loc[bars.index[30], field] = value
    x = features(bars)
    assert x.iloc[30].isna().all()
    assert x.flow_imbalance_4h.iloc[30:34].isna().all()
    assert x.flow_imbalance_4h.iloc[34] == pytest.approx(.6)
    assert x.flow_effort_1h.iloc[30:55].isna().all()
    assert x.iloc[55].notna().all()


def test_gap_and_flat_bars():
    bars = _bars()
    with pytest.raises(ValueError, match="contiguous"):
        features(bars.drop(bars.index[32]))
    bars.iloc[32] = np.nan
    assert features(bars).iloc[32].isna().all()
    bars[["open", "high", "low", "close"]] = 10.
    bars["taker_buy_volume"] = 5.
    x = features(bars)
    assert not np.isinf(x.to_numpy()).any()
    assert x.flow_absorption_1h.isna().all()
    assert x.flow_effort_1h.isna().all()
    assert x.flow_imbalance_1h.iloc[-1] == 0
