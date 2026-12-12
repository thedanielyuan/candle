"""Failure handling: exceptions, contract violations, crashed workers, runtime contamination."""

from __future__ import annotations

import functools

import numpy as np
import pytest

from candle.backtest.engine import BlockFailure, WalkForwardConfig, fit_predict, walk_forward
from candle.testing import NaiveForecaster

from .helpers_engine import (
    BadOutputForecaster,
    CrashingForecaster,
    FailingForecaster,
    FitReturnsNone,
    LightgbmTouchingIsolated,
    RecordingForecaster,
    TorchTouchingForecaster,
    read_calls,
    reference_walk_forward,
    same,
)

EVERY = 20


@pytest.fixture(scope="module")
def ds(synth_ds_small):
    return synth_ds_small


@pytest.fixture
def cfg(ds):
    # origins rows 100..199: five blocks of 20, all with enough history for NaiveForecaster
    return WalkForwardConfig(start=ds.index[100], end=ds.index[199], refit_every=EVERY, n_jobs=2)


@pytest.fixture(scope="module")
def clean(ds):
    return reference_walk_forward(ds, NaiveForecaster, ds.index[100], ds.index[199], EVERY)


def block(ds, k):
    return ds.index[100 + EVERY * k : 100 + EVERY * (k + 1)]


def test_an_exception_gives_a_nan_block_and_a_recorded_failure(ds, cfg, clean):
    factories = {
        "fails_fit": functools.partial(FailingForecaster, "fails_fit", fail_at=[block(ds, 2)[0]], phase="fit"),
        "fails_predict": functools.partial(
            FailingForecaster, "fails_predict", fail_at=[block(ds, 4)[0]], phase="predict"
        ),
        "naive": NaiveForecaster,
    }
    res = walk_forward(ds, factories, cfg)
    assert [f.model for f in res.failures] == ["fails_fit", "fails_predict"]
    for f, k, phase in zip(res.failures, (2, 4), ("fit", "predict")):
        assert isinstance(f, BlockFailure)
        start = block(ds, k)[0]
        assert (f.block_start, f.train_end, f.phase, f.exc_type) == (start, start, phase, "RuntimeError")
        assert f"planted {phase} failure" in f.message
        assert "Traceback" in f.traceback and f"in {phase}" in f.traceback
        fs = res.forecasts[f.model]
        bad = fs.origins.isin(block(ds, k))
        assert np.isnan(fs.q[bad]).all()
        np.testing.assert_array_equal(fs.q[~bad], clean.q[~bad])
        assert res.timings.loc[f.model, "failed"] == 1
    assert same(res.forecasts["naive"], clean.renamed("naive"))  # the other model is unaffected
    assert res.timings.loc["naive", "failed"] == 0
    d = res.failures[0].to_dict()
    assert d["block_start"] == block(ds, 2)[0].isoformat() and d["exc_type"] == "RuntimeError"


def test_contract_violating_output_is_a_failure(ds, cfg):
    modes = ["wrong_origins", "not_a_forecastset", "wrong_horizons", "crossing"]
    factories = {m: functools.partial(BadOutputForecaster, m, m) for m in modes}
    factories["fit_returns_none"] = functools.partial(FitReturnsNone, "fit_returns_none")
    res = walk_forward(ds, factories, cfg)
    assert len(res.failures) == 5 * len(factories)
    for f in res.failures:
        if f.model == "fit_returns_none":
            assert (f.phase, f.exc_type) == ("fit", "ContractError") and "must return" in f.message
        else:
            assert (f.phase, f.exc_type) == ("output", "ContractError"), f
    assert all(np.isnan(fs.q).all() for fs in res.forecasts.values())


def test_insufficient_data_is_not_a_failure(ds):
    cfg = WalkForwardConfig(start=ds.index[10], end=ds.index[89], refit_every=EVERY, n_jobs=1)
    res = walk_forward(ds, {"naive": NaiveForecaster}, cfg)
    assert res.failures == []
    fs = res.forecasts["naive"]
    assert np.isnan(fs.q[:60]).all() and np.isfinite(fs.q[60:]).all()  # train_end rows 10, 30, 50 < 60


def test_a_crashed_worker_costs_only_its_block(ds, cfg, clean, tmp_path):
    factories = {
        "crashing": functools.partial(CrashingForecaster, "crashing", tmp_path, crash_at=block(ds, 1)[0]),
        "naive": NaiveForecaster,
    }
    res = walk_forward(ds, factories, cfg)
    (f,) = res.failures
    assert (f.model, f.block_start, f.phase, f.exc_type) == ("crashing", block(ds, 1)[0], "crash", "WorkerCrash")
    assert "exit code 3" in f.message
    fs = res.forecasts["crashing"]
    bad = fs.origins.isin(block(ds, 1))
    assert np.isnan(fs.q[bad]).all()
    np.testing.assert_array_equal(fs.q[~bad], clean.q[~bad])
    assert same(res.forecasts["naive"], clean.renamed("naive"))


def test_a_non_isolated_forecaster_loading_torch_is_stopped(ds, cfg, clean, tmp_path):
    factories = {
        "torchy": functools.partial(TorchTouchingForecaster, "torchy", tmp_path),
        "naive": NaiveForecaster,
        "rec": functools.partial(RecordingForecaster, "rec", tmp_path),
    }
    res = walk_forward(ds, factories, cfg)
    assert len(res.failures) == 5
    assert {(f.model, f.phase, f.exc_type) for f in res.failures} == {("torchy", "isolation", "IsolationError")}
    assert "torch" in res.failures[0].message
    assert np.isnan(res.forecasts["torchy"].q).all()
    assert same(res.forecasts["naive"], clean.renamed("naive"))
    # every contaminated worker was retired: nothing ran in a process after it loaded torch
    torchy = read_calls(tmp_path, "fit", "torchy")
    assert len({c["pid"] for c in torchy}) == 5
    for call in torchy:
        later = [c for c in read_calls(tmp_path, model="rec") if c["pid"] == call["pid"] and c["t"] > call["t"]]
        assert later == []


def test_an_isolated_forecaster_loading_lightgbm_is_stopped(ds, tmp_path):
    cfg = WalkForwardConfig(start=ds.index[100], end=ds.index[139], refit_every=EVERY, n_jobs=1)
    res = walk_forward(ds, {"iso": functools.partial(LightgbmTouchingIsolated, "iso", tmp_path)}, cfg)
    assert len(res.failures) == 2 and {f.phase for f in res.failures} == {"isolation"}
    assert "lightgbm" in res.failures[0].message
    assert len({c["pid"] for c in read_calls(tmp_path, "fit")}) == 2  # a fresh process each time


def test_fit_predict_records_failures_too(ds):
    origins = ds.index[-3:]
    factories = {
        "failing": functools.partial(FailingForecaster, "failing", fail_at=[origins[0]], phase="predict"),
        "naive": NaiveForecaster,
    }
    res = fit_predict(ds, ds, factories, ds.index[-3], origins, n_jobs=1)
    (f,) = res.failures
    assert (f.model, f.phase, f.block_start, f.train_end) == ("failing", "predict", origins[0], ds.index[-3])
    assert np.isnan(res.forecasts["failing"].q).all() and np.isfinite(res.forecasts["naive"].q).all()
