"""Tests for the Chronos forecaster (``candle.models.tsfm``) with a fake pipeline.

None of these tests loads a model or imports torch: the forecaster gets a loader that
returns :class:`tests.helpers_tsfm.FakeChronosPipeline`.  Tests against the real model are
in ``test_tsfm_model.py`` (marked slow).
"""

from __future__ import annotations

import contextlib
import logging
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtri

from candle.core import (
    HORIZONS,
    QUANTILE_LEVELS,
    Dataset,
    Forecaster,
    ForecastSet,
    InsufficientData,
    level_index,
    utc_index,
)
from candle.models import tsfm
from candle.models.tsfm import MIN_HISTORY, ChronosForecaster
from candle.testing import assert_forecast_contract, assert_no_lookahead

from .helpers_tsfm import FAKE_LEVELS, RecordingLoader, fake_loader, forbidden_loader

ROOT = Path(__file__).resolve().parents[1]


def make(loader=fake_loader, **kwargs) -> ChronosForecaster:
    """A forecaster on the CPU that uses ``loader`` (the fake by default)."""
    kwargs.setdefault("device", "cpu")
    return ChronosForecaster(loader=loader, **kwargs)


def run_python(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter from the project root (so ``tests.*`` imports work)."""
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120, check=False
    )


# ---------------------------------------------------------------------------------------
# registry, protocol, settings
# ---------------------------------------------------------------------------------------


def test_registry_and_protocol():
    assert set(tsfm.FORECASTERS) == {"chronos"}
    f = tsfm.FORECASTERS["chronos"]()
    assert isinstance(f, ChronosForecaster) and isinstance(f, Forecaster)
    assert f.name == "chronos"
    assert ChronosForecaster.isolated is True and getattr(f, "isolated", False) is True
    assert f.checkpoint == tsfm.DEFAULT_CHECKPOINT
    assert f.context_length == tsfm.DEFAULT_CONTEXT_LENGTH
    assert f.representation == tsfm.DEFAULT_REPRESENTATION
    assert f.active_device is None, "nothing is loaded before predict"
    assert tsfm.FORECASTERS["chronos"]() is not f


def test_version_identifies_the_settings():
    base = make()
    assert make().version == base.version
    other_representation = next(r for r in tsfm.REPRESENTATIONS if r != base.representation)
    for change in ({"checkpoint": "amazon/chronos-2"}, {"context_length": 256}, {"representation": other_representation}):
        assert make(**change).version != base.version, change
    # the device and batch size change only the last float bits, not the forecast
    assert make(device="mps", batch_size=3).version == base.version
    # cache keys may end up in file names
    for checkpoint in (tsfm.DEFAULT_CHECKPOINT, "/Users/me/models/chronos 3:small"):
        assert re.fullmatch(r"[A-Za-z0-9._-]+", make(checkpoint=checkpoint).version)


@pytest.mark.parametrize(
    "bad",
    [
        {"representation": "sqrt"},
        {"context_length": MIN_HISTORY - 1},
        {"batch_size": 0},
        {"num_threads": 0},
        {"device": "gpu"},
    ],
)
def test_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        ChronosForecaster(loader=fake_loader, **bad)


def test_fit_is_a_history_check_only(synth_ds):
    f = make(loader=forbidden_loader)
    assert f.fit(synth_ds, synth_ds.index[MIN_HISTORY - 1]) is f
    with pytest.raises(InsufficientData):
        make(loader=forbidden_loader).fit(synth_ds, synth_ds.index[MIN_HISTORY - 2])


def test_unknown_origin_raises(synth_ds):
    with pytest.raises(KeyError):
        make().predict(synth_ds, utc_index(["2035-01-01"]))


# ---------------------------------------------------------------------------------------
# what is sent to the model
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("representation", ["log", "level"])
def test_context_is_the_last_closes_up_to_each_origin(synth_ds, representation):
    loader = RecordingLoader()
    C = 200
    positions = [MIN_HISTORY - 1, 150, C - 1, C, 1000, 1500]
    origins = synth_ds.index[positions]
    make(loader, context_length=C, representation=representation).predict(synth_ds, origins)

    (call,) = loader.calls
    close = synth_ds.close.to_numpy()
    transform = np.log if representation == "log" else np.asarray
    assert [len(x) for x in call["inputs"]] == [MIN_HISTORY, 151, C, C, C, C]
    for x, p in zip(call["inputs"], positions):
        np.testing.assert_array_equal(x, transform(close[max(0, p + 1 - C) : p + 1]))


@pytest.mark.parametrize("representation", ["log", "level"])
def test_contexts_are_independent_writable_arrays(synth_ds, representation):
    # torch.from_numpy shares memory with its input: overlapping or read-only windows of one
    # buffer would let the model's tensors alias each other and the dataset
    loader = RecordingLoader()
    make(loader, representation=representation).predict(synth_ds, synth_ds.index[1000:1010])
    raw = loader.calls[0]["raw_inputs"]
    assert all(isinstance(x, np.ndarray) and x.flags.writeable for x in raw)
    assert not any(np.shares_memory(a, b) for i, a in enumerate(raw) for b in raw[i + 1 :])


def test_asks_for_native_quantiles_of_30_steps_without_cross_learning(synth_ds):
    loader = RecordingLoader()
    make(loader, batch_size=7, num_threads=2).predict(synth_ds, synth_ds.index[1000:1030])
    (call,) = loader.calls
    assert call["prediction_length"] == max(HORIZONS) == 30
    assert call["quantile_levels"] == FAKE_LEVELS
    assert call["cross_learning"] is False, "cross-learning would let later origins inform earlier ones"
    assert call["batch_size"] == 7
    assert [entry[:3] for entry in loader.loaded] == [(tsfm.DEFAULT_CHECKPOINT, "cpu", 2)]


def test_batches_all_origins_into_one_call_and_matches_single_calls(synth_ds):
    loader = RecordingLoader()
    f = make(loader)
    origins = synth_ds.index[1000:1030]
    batched = f.predict(synth_ds, origins)
    assert len(loader.calls) == 1 and len(loader.calls[0]["inputs"]) == 30

    singles = ForecastSet.concat([make().predict(synth_ds, origins[i : i + 1]) for i in range(len(origins))])
    np.testing.assert_array_equal(batched.q, singles.q)

    f.predict(synth_ds, origins)
    assert len(loader.loaded) == 1, "the pipeline is loaded once and reused"


# ---------------------------------------------------------------------------------------
# conversion of the model's output
# ---------------------------------------------------------------------------------------


def _fake_moments(x: np.ndarray) -> tuple[float, float]:
    d = np.diff(x)
    return float(d.mean()), float(d.std())


def test_log_representation_gives_log_return_quantiles_on_the_whole_grid(synth_ds):
    # In log space the fake forecast at step h is ln P[t] + drift h + sd sqrt(h) z(level): a normal
    # distribution, which interpolation in normal-score space reproduces exactly on every grid
    # level, including the extrapolated tails (0.005 and 0.995 lie outside the fake's 0.01-0.99).
    C = 300
    origins = synth_ds.index[[500, 1200, 2100]]
    fs = make(context_length=C, representation="log").predict(synth_ds, origins)
    logc = np.log(synth_ds.close.to_numpy())
    z = ndtri(QUANTILE_LEVELS)
    for i, t in enumerate(origins):
        p = synth_ds.pos(t)
        drift, sd = _fake_moments(logc[p + 1 - C : p + 1])
        for h in HORIZONS:
            np.testing.assert_allclose(fs.hslice(h)[i], drift * h + sd * np.sqrt(h) * z, rtol=0, atol=1e-10)


def test_level_representation_gives_log_of_price_ratio_at_native_levels(synth_ds):
    C = 300
    origins = synth_ds.index[[500, 1200, 2100]]
    fs = make(context_length=C, representation="level").predict(synth_ds, origins)
    close = synth_ds.close.to_numpy()
    for i, t in enumerate(origins):
        p = synth_ds.pos(t)
        drift, sd = _fake_moments(close[p + 1 - C : p + 1])
        for h in HORIZONS:
            for level in FAKE_LEVELS:  # every native level lies on the grid
                price_q = close[p] + drift * h + sd * np.sqrt(h) * ndtri(level)
                got = fs.hslice(h)[i, level_index(level)]
                assert got == pytest.approx(np.log(price_q / close[p]), abs=1e-12), (h, level)


def test_unforecastable_series_give_nan_slices(synth_ds):
    loader = RecordingLoader(nan_contexts=[100])
    origins = synth_ds.index[[80, 99, 500]]  # contexts of 81, 100 and 100 closes
    fs = make(loader, context_length=100).predict(synth_ds, origins)
    finite = np.isfinite(fs.q).all(axis=-1)
    assert finite.tolist() == [[True] * 3, [False] * 3, [False] * 3]


def _alternating_closes(ds: Dataset, low: float, high: float) -> Dataset:
    bars = ds.bars.copy()
    bars["close"] = np.where(np.arange(len(bars)) % 2 == 0, low, high)
    return Dataset(bars, ds.features)


def test_level_tail_at_or_below_zero_price_is_extrapolated(synth_ds):
    # closes alternate 100 and 109: at h=30 the fake's 1% price quantile is below zero, its 5%
    # quantile is not, so the 1% level is dropped and the tail extrapolated from 5% upwards
    ds = _alternating_closes(synth_ds, 100.0, 109.0)
    t = ds.index[200]
    fs = make(representation="level", context_length=100).predict(ds, ds.index[[200]])
    assert np.isfinite(fs.q).all()
    x = ds.close.to_numpy()[101:201]
    drift, sd = _fake_moments(x)

    def price_q(level: float) -> float:
        return 100.0 + drift * 30 + sd * np.sqrt(30) * ndtri(level)

    assert price_q(0.01) <= 0 < price_q(0.05)
    for level in FAKE_LEVELS[1:]:
        assert fs.quantile(30, level)[t] == pytest.approx(np.log(price_q(level) / 100.0), abs=1e-12)
    assert np.isfinite(fs.quantile(30, 0.005)[t]) and fs.quantile(30, 0.005)[t] < fs.quantile(30, 0.05)[t]


def test_level_forecast_mostly_below_zero_price_is_nan_not_an_error(synth_ds):
    # closes alternate 1 and 100: from a close of 1 most price quantiles are below zero
    ds = _alternating_closes(synth_ds, 1.0, 100.0)
    fs = make(representation="level").predict(ds, ds.index[[200]])
    assert np.isnan(fs.q).all()


def test_short_history_gives_nan_without_loading_the_model(synth_ds):
    fs = make(loader=forbidden_loader).predict(synth_ds, synth_ds.index[: MIN_HISTORY - 1])
    assert np.isnan(fs.q).all()
    assert len(make(loader=forbidden_loader).predict(synth_ds, synth_ds.index[:0])) == 0

    fs = make().predict(synth_ds, synth_ds.index[MIN_HISTORY - 3 : MIN_HISTORY + 2])
    finite = np.isfinite(fs.q).all(axis=(1, 2))
    assert finite.tolist() == [False, False, True, True, True]


# ---------------------------------------------------------------------------------------
# contract checks with the fake
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("representation", ["log", "level"])
def test_no_lookahead_with_fake_pipeline(synth_ds, representation):
    assert_no_lookahead(lambda: make(representation=representation), synth_ds)


def test_forecast_contract_with_fake_pipeline(synth_ds):
    origins = synth_ds.index[1500:1560]
    fs = make().fit(synth_ds, origins[0]).predict(synth_ds, origins)
    assert_forecast_contract(fs, origins)


# ---------------------------------------------------------------------------------------
# runtime: pickling, device fallback, isolation from torch
# ---------------------------------------------------------------------------------------


def test_pickles_without_the_loaded_pipeline(synth_ds):
    f = make()
    origins = synth_ds.index[1000:1010]
    before = f.predict(synth_ds, origins)
    assert f.active_device == "cpu"

    blob = pickle.dumps(f)
    assert b"FakeChronosPipeline" not in blob, "the loaded pipeline must not be pickled"
    clone = pickle.loads(blob)
    assert (clone.checkpoint, clone.context_length, clone.version) == (f.checkpoint, f.context_length, f.version)
    np.testing.assert_array_equal(clone.predict(synth_ds, origins).q, before.q)


def test_falls_back_to_cpu_when_mps_fails(synth_ds, caplog):
    loader = RecordingLoader(fail_on_device="mps")
    f = make(loader, device="mps")
    origins = synth_ds.index[1000:1005]
    with caplog.at_level(logging.INFO, logger="candle.models.tsfm"):
        fs = f.predict(synth_ds, origins)
    assert [entry[1] for entry in loader.loaded] == ["mps", "cpu"]
    assert f.active_device == "cpu"
    assert "falling back to CPU" in caplog.text
    np.testing.assert_array_equal(fs.q, make().predict(synth_ds, origins).q)

    f.predict(synth_ds, origins)
    assert len(loader.loaded) == 2, "after a fallback the forecaster stays on the CPU"


def test_cpu_failures_propagate(synth_ds):
    with pytest.raises(TypeError):
        make(RecordingLoader(fail_on_device="cpu")).predict(synth_ds, synth_ds.index[1000:1005])


ASYNC_LOAD_SWITCH = "HF_DEACTIVATE_ASYNC_LOAD"
#: Values transformers reads as true (``transformers.utils.import_utils.is_env_variable_true``).
TRUE_VALUES = ("true", "1", "y", "yes", "on")


@pytest.mark.parametrize("raises", [False, True], ids=["body-returns", "body-raises"])
@pytest.mark.parametrize("before", [None, "0"], ids=["unset", "caller-set-0"])
def test_sequential_weight_loading_is_forced_only_inside_the_block(monkeypatch, before, raises):
    # the real model's loading is checked in test_tsfm_model.test_real_model_loads_without_starting_a_thread
    if before is None:
        monkeypatch.delenv(ASYNC_LOAD_SWITCH, raising=False)
    else:
        monkeypatch.setenv(ASYNC_LOAD_SWITCH, before)
    env = dict(os.environ)

    class Boom(Exception):
        pass

    with pytest.raises(Boom) if raises else contextlib.nullcontext():
        with tsfm._sequential_weight_loading():
            assert os.environ.get(ASYNC_LOAD_SWITCH, "").lower() in TRUE_VALUES, "a caller's setting must not win"
            if raises:
                raise Boom
    assert os.environ.get(ASYNC_LOAD_SWITCH) == before
    assert dict(os.environ) == env


def test_never_imports_torch_or_lightgbm_without_a_real_model():
    result = run_python(
        """
import sys
from candle.models import tsfm
from candle.testing import make_synthetic_dataset
from tests.helpers_tsfm import fake_loader
assert tsfm.FORECASTERS, "optional packages should be found in this environment"
tsfm.FORECASTERS["chronos"]()
ds = make_synthetic_dataset(n=300)
f = tsfm.ChronosForecaster(loader=fake_loader, device="cpu")
f.fit(ds, ds.index[100]).predict(ds, ds.index[100:130])
loaded = sorted(m for m in ("torch", "chronos", "transformers", "lightgbm") if m in sys.modules)
assert not loaded, loaded
print("ok")
"""
    )
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


@pytest.mark.parametrize("missing", ["torch", "chronos"])
def test_registry_is_empty_when_an_optional_package_is_missing(missing):
    result = run_python(
        f"""
import importlib.util
real_find_spec = importlib.util.find_spec
def find_spec(name, *args, **kwargs):
    if name.split(".")[0] == {missing!r}:
        return None
    return real_find_spec(name, *args, **kwargs)
importlib.util.find_spec = find_spec
from candle.models import tsfm
assert tsfm.FORECASTERS == {{}}, tsfm.FORECASTERS
print("ok")
"""
    )
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr
