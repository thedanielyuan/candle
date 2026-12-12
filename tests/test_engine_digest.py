"""Cached blocks are checked against the data they were computed on (running data digest)."""

from __future__ import annotations

import functools
import logging

import numpy as np
import pandas as pd
import pytest

from candle.backtest._engine_cache import data_digests
from candle.backtest.engine import WalkForwardConfig, walk_forward
from candle.core import Dataset

from .helpers_engine import RecordingForecaster, clear_calls, read_calls, reference_walk_forward, same

EVERY = 20


@pytest.fixture(scope="module")
def ds(synth_ds_small):
    return synth_ds_small.truncate(synth_ds_small.index[199])  # origins 100..199: five full blocks


def edited(ds: Dataset, *, bars=None, features=None, meta=None) -> Dataset:
    """A copy of ``ds`` with some parts replaced (or edited in place on the copy by a callable)."""
    b, f = ds.bars.copy(), ds.features.copy()
    if callable(bars):
        bars(b)
    if callable(features):
        features(f)
    return Dataset(b, f, dict(ds.meta) if meta is None else meta)


def set_value(frame: pd.DataFrame, row: int, col: str, value: float) -> None:
    frame.iloc[row, frame.columns.get_loc(col)] = value


# --------------------------------------------------------------------------------------
# the digest itself
# --------------------------------------------------------------------------------------


def test_snapshots_equal_the_digest_of_the_data_up_to_each_end(ds, synth_ds_small):
    ends = list(ds.index[[0, 119, 139, 199]])
    digests = data_digests(ds, ends)
    assert len(set(digests)) == 4
    for end, digest in zip(ends, digests):
        assert data_digests(ds.truncate(end), [end]) == [digest]
        assert data_digests(synth_ds_small, [end]) == [digest]  # later rows do not matter
    with pytest.raises(ValueError):
        data_digests(ds, ends[::-1])


@pytest.mark.parametrize("part", ["bars", "features"])
@pytest.mark.parametrize("row", [0, 100, 118, 119, 120, 150, 199])
def test_one_changed_value_changes_exactly_the_snapshots_at_or_after_its_row(ds, part, row):
    ends = list(ds.index[np.arange(119, 200, EVERY)])  # last origin of each block
    before = data_digests(ds, ends)
    col = "volume" if part == "bars" else "x_noise_1"
    after = data_digests(edited(ds, **{part: lambda f: set_value(f, row, col, 123.0)}), ends)
    assert [a != b for a, b in zip(after, before)] == [ds.index[row] <= end for end in ends]


def test_column_changes_change_every_snapshot_and_meta_changes_none(ds):
    ends = list(ds.index[[119, 199]])
    base = data_digests(ds, ends)

    def renamed(f):
        f.rename(columns={"x_noise_1": "x_noise_one"}, inplace=True)

    def added(f):
        f["x_new"] = 0.0

    def as_float(b):
        b["volume"] = b["volume"].astype(np.float32)

    for variant in (edited(ds, features=renamed), edited(ds, features=added), edited(ds, bars=as_float)):
        assert all(a != b for a, b in zip(data_digests(variant, ends), base))
    reordered = edited(ds, features=lambda f: f.insert(0, "x_signal", f.pop("x_signal")))
    assert all(a != b for a, b in zip(data_digests(reordered, ends), base))
    assert data_digests(edited(ds, meta={"anything": np.arange(3)}), ends) == base


def test_nan_bit_patterns_do_not_matter(ds):
    ends = [ds.index[199]]
    other_nan = np.frombuffer(np.uint64(0x7FF8_0000_0000_0001).tobytes(), dtype=np.float64)[0]
    assert np.isnan(other_nan)

    def renan(f):
        col = f["x_patchy"].to_numpy(copy=True)
        col[np.isnan(col)] = other_nan
        f["x_patchy"] = col

    assert ds.features["x_patchy"].isna().any()
    assert data_digests(edited(ds, features=renan), ends) == data_digests(ds, ends)


# --------------------------------------------------------------------------------------
# what walk_forward reuses
# --------------------------------------------------------------------------------------


def test_walk_forward_reuses_exactly_the_blocks_whose_data_is_unchanged(ds, synth_ds_small, tmp_path, caplog):
    logs = tmp_path / "calls"
    logs.mkdir()
    cfg = WalkForwardConfig(start=ds.index[100], refit_every=EVERY, n_jobs=1, cache_dir=tmp_path / "cache")
    factories = {"rec": functools.partial(RecordingForecaster, "rec", logs, "1")}

    def fits(data):
        """Run; return the result and the train_end of every block that was computed."""
        clear_calls(logs)
        caplog.clear()
        res = walk_forward(data, factories, cfg)
        return res, sorted(pd.Timestamp(c["train_end"]) for c in read_calls(logs, "fit", "rec"))

    def at(*rows):
        return [synth_ds_small.index[r] for r in rows]

    caplog.set_level(logging.INFO, logger="candle.backtest.engine")
    first, computed = fits(ds)
    assert computed == at(100, 120, 140, 160, 180)
    # unchanged data, or a changed meta, reuses everything
    assert fits(ds)[1] == []
    assert fits(edited(ds, meta={"source": "elsewhere"}))[1] == []
    # appended rows keep every full block: only the new block and the partial one are computed
    assert fits(synth_ds_small.truncate(synth_ds_small.index[229]))[1] == at(200, 220)

    # one value at the last origin of block 1 (row 139): blocks 1 to 4 are recomputed
    revised = edited(ds, bars=lambda b: set_value(b, 139, "volume", 1.0))
    assert fits(revised)[1] == at(120, 140, 160, 180)
    assert "4 cached blocks were computed on data that has changed" in caplog.text
    # one feature value in the middle of block 2 (row 150): blocks 2 to 4, and the result is
    # what an uncached run on the revised data gives
    revised = edited(revised, features=lambda f: set_value(f, 150, "x_signal", 9.0))
    res, computed = fits(revised)
    assert computed == at(140, 160, 180)
    recorder = functools.partial(RecordingForecaster, "rec")
    ref = reference_walk_forward(revised, recorder, cfg.start, ds.index[199], EVERY)
    assert same(res.forecasts["rec"], ref)

    # a new or renamed column recomputes everything
    with_column = edited(revised, features=lambda f: f.insert(len(f.columns), "x_new", 0.0))
    assert len(fits(with_column)[1]) == 5
    renamed = edited(with_column, features=lambda f: f.rename(columns={"x_new": "x_newer"}, inplace=True))
    assert len(fits(renamed)[1]) == 5

    # a cache written before digests existed (no digest in the file) is recomputed, once
    for path in (cfg.cache_dir / "rec").rglob("block_*.parquet"):
        pd.read_parquet(path).to_parquet(path, index=False)
    assert len(fits(renamed)[1]) == 5
    assert "5 cached blocks were computed on data that has changed since and are recomputed (rec: 5)" in caplog.text
    assert fits(renamed)[1] == []
