"""Validation, merging, gap detection and atomic storage of raw tables."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from candle.core import ContractError, check_time_index, utc_index
from candle.data.errors import DataMissing
from candle.data.spec import Fetched, Rules, SourceSpec, make_frame
from candle.data.store import TableStore
from candle.data.validate import find_gaps, merge_tables, validate

from .helpers_data import ts

HOUR = pd.Timedelta(hours=1)
OHLC = ("open", "high", "low", "close", "volume")


def ohlc_spec(**overrides) -> SourceSpec:
    base = dict(
        name="demo",
        required=False,
        description="demo bars",
        columns=OHLC,
        fetch=lambda req: Fetched(make_frame([], {}, OHLC), "demo"),
        record_span=HOUR,
        overlap=3 * HOUR,
        stale_after=3 * HOUR,
        grid=HOUR,
        rules=Rules(required=OHLC, positive=OHLC[:4], nonnegative=("volume",), ohlc=True),
    )
    base.update(overrides)
    return SourceSpec(**base)


def bars(stamps, close=100.0, **cols) -> pd.DataFrame:
    n = len(stamps)
    data = {
        "open": [close] * n,
        "high": [close * 1.01] * n,
        "low": [close * 0.99] * n,
        "close": [close] * n,
        "volume": [5.0] * n,
    }
    data.update(cols)
    return make_frame([ts(s) for s in stamps], data, OHLC)


NOW = ts("2026-12-11 01:30")


# ---- validate ----------------------------------------------------------------------------


def test_validate_returns_canonical_float_table():
    frame = bars(["2026-12-10 22:00", "2026-12-10 23:00"])
    out, dropped = validate(frame, ohlc_spec(), NOW)
    check_time_index(out.index)
    assert list(out.columns) == list(OHLC)
    assert all(dt == np.float64 for dt in out.dtypes)
    assert dropped == {}


def test_validate_drops_in_progress_records():
    frame = bars(["2026-12-11 00:00", "2026-12-11 01:00"])  # the 01:00 bar closes at 02:00
    out, dropped = validate(frame, ohlc_spec(), NOW)
    assert list(out.index) == [ts("2026-12-11 00:00")]
    assert dropped == {"in_progress": 1}


def test_validate_sorts_and_keeps_last_duplicate():
    frame = pd.concat(
        [bars(["2026-12-10 05:00"], close=1.0), bars(["2026-12-10 04:00"], close=2.0), bars(["2026-12-10 05:00"], close=3.0)]
    )
    out, dropped = validate(frame, ohlc_spec(), NOW)
    assert list(out.index) == [ts("2026-12-10 04:00"), ts("2026-12-10 05:00")]
    assert out["close"].tolist() == [2.0, 3.0]
    assert dropped == {"duplicate_stamp": 1}


def test_validate_drops_broken_rows_and_counts_them(caplog):
    stamps = [f"2026-12-10 {h:02d}:00" for h in range(6)]
    frame = bars(stamps)
    frame.loc[ts("2026-12-10 00:00"), "close"] = np.nan  # missing price
    frame.loc[ts("2026-12-10 01:00"), "low"] = -5.0  # non-positive price
    frame.loc[ts("2026-12-10 02:00"), "high"] = 50.0  # high below open/close
    frame.loc[ts("2026-12-10 03:00"), "volume"] = -1.0  # negative volume
    frame.loc[ts("2026-12-10 04:00"), "open"] = np.inf  # infinity becomes NaN -> missing
    with caplog.at_level("WARNING", logger="candle.data"):
        out, dropped = validate(frame, ohlc_spec(), NOW)
    assert list(out.index) == [ts("2026-12-10 05:00")]
    assert dropped == {
        "missing_value": 2,
        "nonpositive_value": 1,
        "inconsistent_ohlc": 1,
        "negative_value": 1,
    }
    assert "demo" in caplog.text and "dropped 5" in caplog.text


def test_validate_bounds_and_positive_cells():
    cols = ("a", "b")
    spec = ohlc_spec(
        columns=cols,
        grid=None,
        record_span=pd.Timedelta(0),
        rules=Rules(bounds={"a": (0.0, 100.0)}, positive_cells=("b",)),
    )
    frame = make_frame(
        [ts("2026-12-01"), ts("2026-12-02"), ts("2026-12-03"), ts("2026-12-04")],
        {"a": [50, 150, np.nan, np.nan], "b": [1.0, 2.0, -3.0, 0.0]},
        cols,
    )
    out, dropped = validate(frame, spec, NOW)
    # row 2 is out of bounds; rows 3-4 lose their only value and become empty
    assert list(out.index) == [ts("2026-12-01")]
    assert dropped == {"out_of_range": 1, "nonpositive_cells": 2, "empty_row": 2}


def test_validate_rejects_wrong_columns():
    frame = bars(["2026-12-10 00:00"]).rename(columns={"volume": "vol"})
    with pytest.raises(ContractError, match="volume"):
        validate(frame, ohlc_spec(), NOW)


def test_validate_handles_empty_frame():
    out, dropped = validate(make_frame([], {}, OHLC), ohlc_spec(), NOW)
    assert out.empty and list(out.columns) == list(OHLC)
    check_time_index(out.index)


# ---- merge ---------------------------------------------------------------------------------


def test_merge_new_values_win_and_nan_does_not_erase():
    old = make_frame([ts("2026-12-01"), ts("2026-12-02")], {"a": [1.0, 2.0], "b": [10.0, np.nan]}, ("a", "b"))
    new = make_frame([ts("2026-12-02"), ts("2026-12-03")], {"a": [20.0, 3.0], "b": [np.nan, 30.0]}, ("a", "b"))
    merged = merge_tables(old, new)
    check_time_index(merged.index)
    assert merged["a"].tolist() == [1.0, 20.0, 3.0]
    assert merged.loc[ts("2026-12-02"), "b"] != merged.loc[ts("2026-12-02"), "b"]  # still NaN
    assert merged["b"].tolist()[2] == 30.0
    assert list(merged.columns) == ["a", "b"]


def test_merge_with_empty_sides():
    a = make_frame([ts("2026-12-01")], {"a": [1.0]}, ("a",))
    empty = make_frame([], {}, ("a",))
    assert merge_tables(None, a).equals(a)
    assert merge_tables(a, empty).equals(a)


# ---- gaps ------------------------------------------------------------------------------------


def test_find_gaps_on_hourly_grid():
    idx = utc_index([ts("2026-12-10 00:00"), ts("2026-12-10 01:00"), ts("2026-12-10 05:00"), ts("2026-12-10 07:00")])
    gaps = find_gaps(idx, HOUR)
    assert gaps["count"] == 2 and gaps["missing"] == 4
    assert gaps["largest"][0] == {"after": "2026-12-10T01:00:00Z", "before": "2026-12-10T05:00:00Z", "missing": 3}
    assert find_gaps(idx, None) is None


# ---- store -------------------------------------------------------------------------------------


def test_store_round_trip(tmp_path):
    store = TableStore(tmp_path / "raw", "demo")
    assert not store.exists()
    with pytest.raises(DataMissing, match="demo"):
        store.read()
    assert store.read_meta() == {}
    frame = bars(["2026-12-10 00:00", "2026-12-10 01:00"])
    store.write(frame, {"rows": 2, "source": "x"})
    back = store.read()
    pd.testing.assert_frame_equal(back, frame)
    check_time_index(back.index)
    assert store.read_meta() == {"rows": 2, "source": "x"}
    assert json.loads((tmp_path / "raw" / "demo.meta.json").read_text())["source"] == "x"
    assert (store.path.stat().st_mode & 0o777) == 0o644 and (store.meta_path.stat().st_mode & 0o777) == 0o644


def test_store_write_is_atomic(tmp_path, monkeypatch):
    store = TableStore(tmp_path, "demo")
    original = bars(["2026-12-10 00:00"])
    store.write(original, {"rows": 1})

    def broken_to_parquet(self, path, *args, **kwargs):
        with open(path, "wb") as fh:
            fh.write(b"PAR1 half-written garbage")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken_to_parquet)
    with pytest.raises(OSError, match="disk full"):
        store.write(bars(["2026-12-10 00:00", "2026-12-10 01:00"]), {"rows": 2})
    monkeypatch.undo()
    pd.testing.assert_frame_equal(store.read(), original)
    assert store.read_meta() == {"rows": 1}
    leftovers = [p.name for p in tmp_path.iterdir() if p.name not in {"demo.parquet", "demo.meta.json"}]
    assert leftovers == []


def test_store_unreadable_table_raises_data_missing(tmp_path):
    store = TableStore(tmp_path, "demo")
    (tmp_path / "demo.parquet").write_bytes(b"not parquet")
    (tmp_path / "demo.meta.json").write_text("{broken json")
    with pytest.raises(DataMissing, match="unreadable"):
        store.read()
    assert store.read_meta() == {}
