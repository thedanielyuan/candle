"""Smoke tests against the real public endpoints (deselected by default; run with -m network).

Each fetches a small recent window through the production fetcher and checks the schema, so
an upstream API change shows up here before it shows up as a failed update.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.core import check_time_index
from candle.data.api import utc_now
from candle.data.catalog import SOURCES
from candle.data.http import Http
from candle.data.live import latest_price
from candle.data.sources import bitstamp, deribit
from candle.data.spec import FetchRequest
from candle.data.validate import ROUTINE_DROPS, validate

pytestmark = pytest.mark.network

DAY = pd.Timedelta(days=1)

#: (table, how far back the window starts, recorded source for btc_1h)
WINDOWS = [
    ("btc_1h", pd.Timedelta(hours=6), "binance"),
    ("btc_1h", pd.Timedelta(hours=6), "bitstamp"),
    ("btc_1d_bitstamp", 5 * DAY, None),
    ("onchain", 10 * DAY, None),
    ("funding", 3 * DAY, None),
    ("dvol", pd.Timedelta(hours=6), None),
    ("fng", 5 * DAY, None),
    ("macro", 10 * DAY, None),
    ("stablecoins", 5 * DAY, None),
    ("wiki", 7 * DAY, None),
]


@pytest.fixture(scope="module")
def http():
    with Http() as client:
        yield client


@pytest.mark.parametrize(("name", "back", "source"), WINDOWS, ids=[f"{w[0]}-{w[2] or 'default'}" for w in WINDOWS])
def test_recent_window_matches_schema(http, name, back, source):
    spec = SOURCES[name]
    now = utc_now()
    fetched = spec.fetch(FetchRequest(http=http, now=now, start=now - back, source=source))
    frame, dropped = validate(fetched.frame, spec, now)
    assert not frame.empty, f"{name}: no complete records in the last {back}"
    check_time_index(frame.index, what=name)
    assert list(frame.columns) == list(spec.columns)
    assert all(dt == np.float64 for dt in frame.dtypes)
    assert not {k: v for k, v in dropped.items() if k not in ROUTINE_DROPS}, dropped
    assert now - frame.index[-1] <= spec.stale_after, f"{name}: newest record {frame.index[-1]} is stale"
    if name == "btc_1h" and source == "binance":
        assert frame[["trades", "taker_buy_volume"]].notna().all().all()
    if name == "macro":
        assert frame.notna().any().all(), "every macro symbol should have recent closes"


def test_history_starts_where_documented(http):
    daily = bitstamp.fetch_ohlc(http, DAY, bitstamp.DAILY_START, bitstamp.DAILY_START + 3 * DAY)
    assert daily.index[0] == bitstamp.DAILY_START
    dvol = deribit.fetch_dvol(
        FetchRequest(http=http, now=deribit.START + pd.Timedelta(hours=12), start=deribit.START)
    ).frame
    assert dvol.index[0] == deribit.START and len(dvol) >= 10  # hourly history reaches back to 2021-03-24


def test_latest_price_is_plausible():
    price = latest_price()
    assert 1_000 < price.price < 10_000_000
    assert abs(utc_now() - price.time) < pd.Timedelta(minutes=10)
