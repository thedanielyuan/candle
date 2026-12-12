"""Checks on the real raw cache (``data/raw``); skipped when it has not been populated.

Marked ``slow`` so the default run stays independent of local data: ``pytest -m slow``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.config import get_settings
from candle.core import utc_timestamp, variance_proxy
from candle.features import FEATURES, build_dataset

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def raw():
    raw_dir = get_settings().raw_dir
    if not (raw_dir / "btc_1h.parquet").exists():
        pytest.skip(f"no real raw cache in {raw_dir}")
    return {p.stem: pd.read_parquet(p) for p in sorted(raw_dir.glob("*.parquet"))}


@pytest.mark.parametrize("anchor", [0, 1])
def test_real_dataset_is_valid_and_causal(raw, anchor):
    full = build_dataset(raw, anchor_hour=anchor)
    assert list(full.features.columns) == list(FEATURES)
    assert full.features.iloc[-1].notna().mean() > 0.95
    proxy = variance_proxy(full.bars)
    assert np.log(proxy).min() > np.log(proxy).median() - 8.0, "a bar carries a near-zero variance"
    # every close is the price at its label time: the hourly bar ending there exists, or
    # (anchor 0) the close is Bitstamp's, or Bitstamp has no bar for that day either
    bars = full.bars
    binance = bars["n_hours"] > 0
    closes_at = raw["btc_1h"].index + pd.Timedelta(hours=1)
    stale = binance & ~bars.index.isin(closes_at)
    bitstamp_days = raw["btc_1d_bitstamp"].index + pd.Timedelta(days=1)
    patched = binance & (bars["bitstamp"] == 1.0)
    assert (patched == (stale & bars.index.isin(bitstamp_days) & (anchor == 0))).all()
    assert (bars.loc[patched, "var_imputed"] == 1.0).all()
    if anchor == 0:
        assert not (stale & ~patched).any(), "an anchor-0 close is older than its label"
    for cut in ("2018-02-09 05:00", "2020-03-12 13:30", "2023-06-30 23:00"):
        t = utc_timestamp(cut)
        part = build_dataset(raw, anchor_hour=anchor, end=t)
        pd.testing.assert_frame_equal(part.bars, full.bars.loc[:t], check_exact=True)
        pd.testing.assert_frame_equal(part.features, full.features.loc[:t], check_exact=True)
