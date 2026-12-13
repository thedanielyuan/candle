import numpy as np
import pandas as pd
import pytest

from candle.core import ContractError
from candle.lab.chain import features


def _archive():
    days = pd.date_range("2022-02-01", periods=18, tz="UTC", freq="D")
    return pd.DataFrame({
        "TxCnt": [10] * 7 + [20] * 11,
        "AdrActCnt": [20] * 7 + [10] * 11,
        "FeeTotNtv": 2.0,
        "FlowInExNtv": 3.0,
        "FlowOutExNtv": 1.0,
        "SplyCur": 1000.0,
        "seen_at": days + pd.Timedelta(hours=48),
    }, index=days)


def test_latest_cache_and_undated_rows_excluded():
    x = _archive()
    for raw in ({}, {"onchain": x}, {"onchain_first_seen": x.drop(columns="seen_at")}):
        result = features(x.index, raw)
        assert result.isna().all().all()
        assert result.shape == (len(x), 6)
        assert result.dtypes.eq(float).all()


def test_chain_exact_cutoff_warmup_and_expiry():
    x = _archive()
    index = pd.date_range("2022-02-15 23:00", "2022-02-21 00:00", freq="h", tz="UTC", name="close")
    result = features(index, {"onchain_first_seen": x})
    pd.testing.assert_index_equal(result.index, index)
    assert np.isnan(result.chain_tx_growth_7d.iloc[0])
    np.testing.assert_allclose(result.iloc[1], [np.log(2), -np.log(2), .1, .002, .014, .5])
    assert result.iloc[-2].notna().all()
    assert result.iloc[-1].isna().all()


@pytest.mark.parametrize("hours", [23, 49, None])
def test_unavailable_days_break_windows(hours):
    x = _archive()
    day = x.index[8]
    x.loc[day, "seen_at"] = day + pd.Timedelta(hours=hours) if hours else pd.NaT
    index = x.index + pd.Timedelta(days=2)
    result = features(index, {"onchain_first_seen": x})
    assert result.iloc[8].isna().all()
    assert result.chain_net_inflow_share_7d.iloc[8:15].isna().all()
    assert result.chain_net_inflow_share_7d.iloc[15] == pytest.approx(.014)
    missing = features(index, {"onchain_first_seen": x.drop(day)})
    pd.testing.assert_frame_equal(result, missing)


def test_chain_prefix_and_invalid_inputs():
    x = _archive()
    index = x.index + pd.Timedelta(days=2)
    baseline = features(index[:14], {"onchain_first_seen": x.iloc[:14]})
    x.loc[x.index[14:], "SplyCur"] = 0
    x.loc[x.index[14:], "FlowOutExNtv"] = -1
    result = features(index, {"onchain_first_seen": x})
    pd.testing.assert_frame_equal(result.iloc[:14], baseline)
    assert result.chain_net_inflow_share_1d.iloc[14:].isna().all()
    assert result.chain_flow_imbalance_7d.iloc[14:].isna().all()
    assert np.isfinite(result.chain_active_growth_7d.iloc[14:]).all()
    x["seen_at"] = x.seen_at.dt.tz_localize(None)
    with pytest.raises(ContractError):
        features(index, {"onchain_first_seen": x})
