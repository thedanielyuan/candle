"""Walk-forward semantics: blocks, data visibility, determinism, isolation, fit_predict, progress."""

from __future__ import annotations

import functools
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from candle.backtest.engine import WalkForwardConfig, WalkForwardResult, fit_predict, walk_forward
from candle.core import ContractError
from candle.testing import NaiveForecaster

from .helpers_engine import (
    IsolatedRecordingForecaster,
    RecordingForecaster,
    Unpicklable,
    read_calls,
    reference_walk_forward,
    same,
    shifted_dataset,
)

START_ROW, END_ROW, EVERY = 30, 300, 25  # 271 origins: 10 full blocks of 25 and one of 21


@pytest.fixture(scope="module")
def ds(synth_ds_small):
    return synth_ds_small


@pytest.fixture
def cfg(ds):
    return WalkForwardConfig(start=ds.index[START_ROW], end=ds.index[END_ROW], refit_every=EVERY, n_jobs=2)


def test_matches_a_sequential_reference_loop_and_reports_progress(ds, cfg):
    factories = {
        "naive": NaiveForecaster,
        "wide": functools.partial(NaiveForecaster, "wide", vol_mult=1.6),
        "biased": lambda: NaiveForecaster("biased", shift=0.3, lam=0.9),  # lambdas are fine
    }
    calls = []
    res = walk_forward(ds, factories, cfg, progress=lambda done, total, model: calls.append((done, total, model)))
    assert isinstance(res, WalkForwardResult) and res.failures == []
    assert list(res.forecasts) == list(factories)
    for name, factory in factories.items():
        ref = reference_walk_forward(ds, factory, cfg.start, cfg.end, EVERY)
        got = res.forecasts[name]
        assert got.model == name
        assert same(got, ref), name
    # the first two blocks (train_end rows 30 and 55 < 60) raised InsufficientData: NaN, no failure
    q = res.forecasts["naive"].q
    assert np.isnan(q[: 2 * EVERY]).all() and np.isfinite(q[2 * EVERY :]).all()

    # progress: one call per computed block, counting up to the total
    assert [c[0] for c in calls] == list(range(1, 34))
    assert {c[1] for c in calls} == {33}
    assert sorted(c[2] for c in calls) == ["biased"] * 11 + ["naive"] * 11 + ["wide"] * 11
    t = res.timings
    assert list(t.index) == list(factories)
    assert (t["blocks"] == 11).all() and (t["computed"] == 11).all() and (t["cached"] == 0).all()
    assert (t["failed"] == 0).all() and (t["fit_seconds"] >= 0).all() and (t["predict_seconds"] > 0).all()
    assert res.wall_seconds > 0


def test_identical_results_for_any_number_of_workers(ds, cfg):
    factories = {"naive": NaiveForecaster, "narrow": functools.partial(NaiveForecaster, "narrow", vol_mult=0.6)}
    one = walk_forward(ds, factories, replace(cfg, n_jobs=1))
    four = walk_forward(ds, factories, replace(cfg, n_jobs=4))
    for name in factories:
        assert same(one.forecasts[name], four.forecasts[name])


def test_block_boundaries_train_end_and_visible_data(ds, cfg, tmp_path):
    res = walk_forward(ds, {"rec": functools.partial(RecordingForecaster, "rec", tmp_path)}, cfg)
    origins = ds.index[START_ROW : END_ROW + 1]
    blocks = [origins[k : k + EVERY] for k in range(0, len(origins), EVERY)]
    assert [len(b) for b in blocks] == [EVERY] * 10 + [21]
    fits = sorted(read_calls(tmp_path, "fit"), key=lambda c: c["train_end"])
    predicts = sorted(read_calls(tmp_path, "predict"), key=lambda c: c["first"])
    assert len(fits) == len(blocks)
    # predict is skipped for the blocks whose fit raised InsufficientData (train_end row < 60)
    assert len(predicts) == len(blocks) - 2
    for block, fit in zip(blocks, fits):
        assert pd.Timestamp(fit["train_end"]) == block[0]
        assert pd.Timestamp(fit["ds_end"]) == block[0]  # fit cannot see past train_end
    for block, pred in zip(blocks[2:], predicts):
        assert (pd.Timestamp(pred["first"]), pd.Timestamp(pred["last"]), pred["n"]) == (block[0], block[-1], len(block))
        assert pd.Timestamp(pred["ds_end"]) == block[-1]  # predict cannot see past the block
    assert res.forecasts["rec"].origins.equals(origins)


def test_default_end_is_the_last_row(ds):
    res = walk_forward(ds, {"naive": NaiveForecaster}, WalkForwardConfig(start=ds.index[-70], refit_every=30, n_jobs=1))
    fs = res.forecasts["naive"]
    assert fs.origins.equals(ds.index[-70:])
    assert np.isfinite(fs.q).all()


def test_parent_runs_no_forecaster_code_and_isolated_models_get_their_own_process(ds, cfg, tmp_path):
    factories = {
        "a": functools.partial(RecordingForecaster, "a", tmp_path),
        "iso": functools.partial(IsolatedRecordingForecaster, "iso", tmp_path),
        "b": functools.partial(RecordingForecaster, "b", tmp_path),
        "iso2": functools.partial(IsolatedRecordingForecaster, "iso2", tmp_path),
    }
    res = walk_forward(ds, factories, replace(cfg, n_jobs=3))
    assert res.failures == []
    calls = read_calls(tmp_path)
    iso_pids = {c["pid"] for c in calls if c["model"].startswith("iso")}
    other_pids = {c["pid"] for c in calls if not c["model"].startswith("iso")}
    assert len(iso_pids) == 1, "isolated forecasters must share one dedicated process"
    assert not iso_pids & other_pids, "a non-isolated forecaster ran in the isolated process"
    assert os.getpid() not in iso_pids | other_pids, "the parent process ran forecaster code"
    assert len(read_calls(tmp_path, "fit", "iso")) == 11
    assert same(res.forecasts["iso"], res.forecasts["a"].renamed("iso"))
    # one task at a time: every isolated predict directly follows the fit of the same block
    iso_calls = sorted((c for c in calls if c["model"].startswith("iso")), key=lambda c: c["t"])
    for prev, cur in zip(iso_calls, iso_calls[1:]):
        if cur["phase"] == "predict":
            assert (prev["phase"], prev["model"], prev["train_end"]) == ("fit", cur["model"], cur["first"])


def test_fit_predict_with_a_differently_anchored_prediction_dataset(ds, tmp_path):
    ds8 = shifted_dataset(ds, 8)  # bars closing at 08:00 UTC
    train_end = ds.index[-10]
    origins = ds8.index[-5:]
    factories = {"rec": functools.partial(RecordingForecaster, "rec", tmp_path), "naive": NaiveForecaster}
    res = fit_predict(ds, ds8, factories, train_end, origins, n_jobs=2)
    assert res.failures == []
    expected = NaiveForecaster().fit(ds, train_end).predict(ds8, origins)
    assert same(res.forecasts["naive"], expected.renamed("naive"))
    assert same(res.forecasts["rec"], expected.renamed("rec"))
    (fit,) = read_calls(tmp_path, "fit")
    (pred,) = read_calls(tmp_path, "predict")
    assert pd.Timestamp(fit["train_end"]) == train_end and pd.Timestamp(fit["ds_end"]) == train_end
    assert pd.Timestamp(pred["ds_end"]) == origins[-1] and pd.Timestamp(pred["ds_end"]).hour == 8
    assert fit["pid"] != os.getpid() and pred["pid"] != os.getpid()
    assert list(res.timings.index) == ["rec", "naive"] and (res.timings["blocks"] == 1).all()


def test_bad_arguments_are_rejected_before_any_work(ds, cfg):
    with pytest.raises(ValueError, match="refit_every"):
        WalkForwardConfig(start=ds.index[0], refit_every=0)
    with pytest.raises(ValueError, match="n_jobs"):
        WalkForwardConfig(start=ds.index[0], n_jobs=0)
    with pytest.raises(ValueError, match="no rows"):
        walk_forward(ds, {"naive": NaiveForecaster}, WalkForwardConfig(start=ds.index[-1] + pd.Timedelta(days=5)))
    with pytest.raises(ValueError, match="at least one"):
        walk_forward(ds, {}, cfg)
    with pytest.raises(ContractError, match="cannot be pickled"):
        walk_forward(ds, {"u": Unpicklable}, cfg)
    with pytest.raises(ZeroDivisionError):
        walk_forward(ds, {"boom": lambda: 1 / 0}, cfg)
    naive = {"naive": NaiveForecaster}
    with pytest.raises(ValueError, match="not rows"):
        fit_predict(ds, ds, naive, ds.index[-10], ds.index[-3:] + pd.Timedelta(hours=1), n_jobs=1)
    with pytest.raises(ValueError, match="train_end"):
        fit_predict(ds, ds, naive, ds.index[-1] + pd.Timedelta(hours=1), ds.index[-3:], n_jobs=1)
    with pytest.raises(ValueError, match="n_jobs"):
        fit_predict(ds, ds, naive, ds.index[-10], ds.index[-3:], n_jobs=-2)
    with pytest.raises(ValueError, match="look-ahead"):
        fit_predict(ds, ds, naive, ds.index[-2], ds.index[-3:], n_jobs=1)
