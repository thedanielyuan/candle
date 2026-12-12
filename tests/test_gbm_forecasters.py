"""Contract tests for the gradient-boosted forecasters (candle.models.gbm).

Every forecaster must satisfy all eight rules of ``candle.core.Forecaster``: no look-ahead
in fit or predict, determinism, picklability, predicting on a different (truncated or
extended) dataset than it was fitted on, NaN instead of errors for what it cannot forecast.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from candle.core import HORIZONS, Forecaster, InsufficientData
from candle.models.gbm import FORECASTERS, GBMRidge, GBMVol
from candle.testing import assert_forecast_contract, assert_no_lookahead, make_synthetic_dataset

from .helpers_gbm import split_origins, with_extra_columns, without_columns

NAMES = ["gbm_vol", "gbm_ridge", "gbm_tilt", "gbm_q"]


@pytest.fixture(scope="module")
def ds_mid():
    """A dataset just long enough for the look-ahead harness (70% = 805 rows of training)."""
    return make_synthetic_dataset(n=1150, seed=4)


@pytest.fixture(scope="module")
def fitted_mid(ds_mid):
    """Each forecaster fitted once on ``ds_mid`` up to 70%, shared by the cheap tests below."""
    train_end, _ = split_origins(ds_mid)
    return {name: FORECASTERS[name]().fit(ds_mid, train_end) for name in NAMES}


def test_registry_returns_fresh_unfitted_instances():
    tiny = make_synthetic_dataset(n=50)
    assert sorted(FORECASTERS) == sorted(NAMES)
    for name, factory in FORECASTERS.items():
        a, b = factory(), factory()
        assert a is not b
        assert a.name == name and isinstance(a.version, str) and a.version
        assert isinstance(a, Forecaster)
        assert getattr(a, "isolated", False) is False
        with pytest.raises(RuntimeError, match="fit"):
            a.predict(tiny, tiny.index[-3:])
        with pytest.raises(RuntimeError, match="fit"):
            a.explain()


_LAZY_IMPORT_PROBE = """
import pickle, sys

def loaded(step):
    assert "lightgbm" not in sys.modules, f"lightgbm was imported by: {step}"

import candle.models._gbm_core
loaded("import candle.models._gbm_core")
import candle.models.gbm as gbm
loaded("import candle.models.gbm")
from candle.models import get_registry
registry = get_registry(include_optional=False)
loaded("get_registry()")
for name, factory in gbm.FORECASTERS.items():
    model = factory()
    loaded(f"FORECASTERS[{name!r}]()")
    clone = pickle.loads(pickle.dumps(model))
    loaded(f"pickle round trip of an unfitted {name}")
    assert registry[name]().name == name
    try:
        model.explain()
    except RuntimeError:
        pass
    loaded(f"explain() on an unfitted {name}")

from candle.testing import make_synthetic_dataset
ds = make_synthetic_dataset(n=900, seed=2)
gbm.GBMQuantile().fit(ds, ds.index[800])
assert "lightgbm" in sys.modules, "fitting should have loaded lightgbm"
print("ok")
"""


def test_lightgbm_is_imported_only_when_a_model_trains_or_predicts():
    """Rule 8: building the registry must not drag LightGBM into a process (e.g. the PyTorch worker)."""
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-c", _LAZY_IMPORT_PROBE], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]


def test_ridge_rejects_malformed_predictor_specs():
    with pytest.raises(ValueError, match="predictor"):
        GBMRidge(predictors=("px_mom_z_7d", "log(vol_rv_7d)"))


@pytest.mark.parametrize("name", NAMES)
def test_no_lookahead(name, ds_mid):
    assert_no_lookahead(FORECASTERS[name], ds_mid)


@pytest.mark.parametrize("name", NAMES)
def test_forecast_contract_and_explain(name, ds_mid, fitted_mid):
    _, origins = split_origins(ds_mid)
    model = fitted_mid[name]
    fs = model.predict(ds_mid, origins)
    assert fs.model == name
    assert_forecast_contract(fs, origins, min_finite=1.0)

    info = model.explain()
    json.dumps(info)  # plain data only
    assert info["model"] == name and info["version"] == model.version
    assert set(info["horizons"]) == set(HORIZONS)
    for h in HORIZONS:
        hinfo = info["horizons"][h]
        assert hinfo["n_train"] > 0
        importance = hinfo["quantile_importance"] if name == "gbm_q" else hinfo["scale_importance"]
        # gbm_q's long-horizon models may not split at all on 805 rows (unconditional quantiles)
        assert importance or (name == "gbm_q" and h > 1)
        assert all(0.0 < v <= 1.0 for v in importance.values())
        assert list(importance.values()) == sorted(importance.values(), reverse=True)
        if name != "gbm_q":
            assert 0.0 <= hinfo["k"] <= 1.0
        if name == "gbm_ridge":
            assert hinfo["ridge_penalty"] > 0 and set(hinfo["ridge_coef"]) <= set(GBMRidge().predictors)
        if name == "gbm_tilt":
            assert "location_importance" in hinfo


@pytest.mark.parametrize("name", NAMES)
def test_pickle_roundtrip_and_determinism(name, ds_mid, fitted_mid):
    train_end, origins = split_origins(ds_mid)
    model = fitted_mid[name]
    expected = model.predict(ds_mid, origins).q
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(clone.predict(ds_mid, origins).q, expected)
    again = FORECASTERS[name]().fit(ds_mid, train_end).predict(ds_mid, origins).q
    np.testing.assert_array_equal(again, expected)


@pytest.mark.parametrize("name", NAMES)
def test_predict_on_truncated_and_extended_datasets(name, ds_mid, fitted_mid):
    train_end, origins = split_origins(ds_mid)
    model = fitted_mid[name]
    full = model.predict(ds_mid, origins)

    cut = origins[40]
    short = ds_mid.truncate(cut)
    np.testing.assert_array_equal(model.predict(short, origins[:41]).q, full.q[:41])

    # fitted on a shorter history, then asked about origins beyond its end (rule 3)
    early = ds_mid.truncate(origins[100])
    model_early = FORECASTERS[name]().fit(early, train_end)
    on_early = model_early.predict(early, origins[:101])
    on_full = model_early.predict(ds_mid, origins)
    np.testing.assert_array_equal(on_full.q[:101], on_early.q)
    assert_forecast_contract(on_full, origins, min_finite=1.0)


@pytest.mark.parametrize("name", NAMES)
def test_copes_with_dead_and_missing_features(name, ds_mid):
    """An all-NaN column, absent well-known names, and a predict dataset with other columns."""
    n = len(ds_mid)
    ds = without_columns(ds_mid, ["px_mom_z_7d", "px_mom_z_30d", "vol_rv_7d", "drv_dvol"])
    ds = with_extra_columns(ds, {"oc_mvrv_z": np.full(n, np.nan), "x_dead": np.full(n, np.nan)})
    train_end, origins = split_origins(ds)
    model = FORECASTERS[name]().fit(ds, train_end)
    assert_forecast_contract(model.predict(ds, origins), origins, min_finite=1.0)

    # predict sees a dataset missing a fitted column and carrying an unknown one
    other = with_extra_columns(without_columns(ds, ["x_noise_1"]), {"x_new": np.ones(n)})
    assert_forecast_contract(model.predict(other, origins), origins, min_finite=1.0)
    json.dumps(model.explain())


def test_ridge_reports_which_predictors_it_could_use(ds_mid):
    ds = without_columns(ds_mid, ["px_mom_z_7d", "drv_dvol"])
    ds = with_extra_columns(ds, {"oc_mvrv_z": np.full(len(ds), np.nan)})
    train_end, _ = split_origins(ds)
    info = GBMRidge().fit(ds, train_end).explain()
    for h in HORIZONS:
        used = set(info["horizons"][h]["ridge_coef"])
        assert "px_mom_z_7d" not in used and "log(drv_dvol/vol_rv_30d)" not in used
        assert "oc_mvrv_z" not in used  # all NaN in the training window: unusable
        assert {"px_mom_z_30d", "px_ma200_dist", "log(vol_rv_7d/vol_rv_30d)"} <= used


@pytest.mark.parametrize("name", NAMES)
def test_insufficient_history_raises(name, ds_mid):
    with pytest.raises(InsufficientData):
        FORECASTERS[name]().fit(ds_mid, ds_mid.index[700])


def test_horizon_with_too_little_data_is_nan_not_an_error(ds_mid):
    train_end = ds_mid.index[780]  # 780 one-day labels, but only 751 thirty-day labels
    model = GBMVol(min_horizon_rows=760).fit(ds_mid, train_end)
    origins = ds_mid.index[800:830]
    fs = model.predict(ds_mid, origins)
    assert np.isfinite(fs.hslice(1)).all() and np.isfinite(fs.hslice(7)).all()
    assert np.isnan(fs.hslice(30)).all()
    assert model.explain()["horizons"][30] is None


def test_predict_rejects_unknown_origins(ds_mid, fitted_mid):
    other = make_synthetic_dataset(n=50, start="2030-01-01")
    with pytest.raises(KeyError):
        fitted_mid["gbm_vol"].predict(ds_mid, other.index[:3])
