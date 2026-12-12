"""Statistical behaviour of the gradient-boosted forecasters on synthetic data with known truth.

Fit on the first 70% of ``make_synthetic_dataset()`` and predict the rest.  The dataset is a
GJR-GARCH process with Student-t shocks; ``x_signal`` predicts the next bar's standardized
return with correlation about 0.1 and ``x_noise_*`` are pure noise.  A few checks use a
longer (4,000-bar) dataset, because with 1,540 training rows a correlation-0.1 signal is
only sometimes distinguishable from noise by honest cross-validation (see the report).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from candle.core import HORIZONS
from candle.models.gbm import DEFAULT_RIDGE_PREDICTORS, FORECASTERS, GBMQuantile, GBMRidge, GBMTilt, GBMVol
from candle.testing import NaiveForecaster, make_synthetic_dataset

from .helpers_gbm import (
    NOISE_PREDICTORS,
    coverage,
    hit_rate,
    mean_pinball,
    split_origins,
    with_extra_columns,
    without_columns,
)

#: x_signal plus three real-world predictors from the default list.
SIGNAL_PREDICTORS = ("x_signal", "px_mom_z_7d", "px_mom_z_30d", "px_ma200_dist")


def _fit_predict(model, ds):
    train_end, origins = split_origins(ds)
    model.fit(ds, train_end)
    return model, model.predict(ds, origins)


def _relative_difference(a, b) -> float:
    """Mean absolute quantile difference as a share of b's 0.5%-99.5% width."""
    return float(np.mean(np.abs(a.q - b.q)) / np.mean(b.q[..., -1] - b.q[..., 0]))


@pytest.fixture(scope="module")
def ds():
    return make_synthetic_dataset()


@pytest.fixture(scope="module")
def vol(ds):
    return _fit_predict(GBMVol(), ds)


@pytest.fixture(scope="module")
def ds_long():
    return make_synthetic_dataset(n=4000)


# ---------------------------------------------------------------------------------------
# gbm_vol
# ---------------------------------------------------------------------------------------


def test_vol_tracks_true_volatility_and_is_calibrated(ds, vol):
    model, fs = vol
    pos = ds.index.get_indexer(fs.origins)
    width = (fs.quantile(1, 0.9) - fs.quantile(1, 0.1)).to_numpy()  # proportional to s[t, 1]
    assert np.corrcoef(width, ds.meta["true_sigma_next"][pos])[0, 1] > 0.7

    # out-of-fold residuals give honest intervals out of sample
    assert 0.75 <= coverage(fs, ds, 1, 0.80) <= 0.85
    assert 0.92 <= coverage(fs, ds, 1, 0.95) <= 0.97
    for h in (7, 30):  # overlapping labels: a few dozen independent outcomes, wide tolerance
        assert 0.65 <= coverage(fs, ds, h, 0.80) <= 0.92
        assert 0.85 <= coverage(fs, ds, h, 0.95) <= 0.99

    naive = NaiveForecaster().fit(ds, split_origins(ds)[0]).predict(ds, fs.origins)
    assert mean_pinball(fs, ds, 1) < mean_pinball(naive, ds, 1)
    assert all(model.explain()["horizons"][h]["k"] == 0.0 for h in HORIZONS)


def test_vol_scale_learns_from_volatility_features(vol):
    model, _ = vol
    top = list(model.explain()["horizons"][1]["scale_importance"])[:3]
    assert any(name.startswith(("vol_", "drv_dvol")) for name in top), top


# ---------------------------------------------------------------------------------------
# gbm_ridge
# ---------------------------------------------------------------------------------------


def test_ridge_uses_a_real_signal(ds, vol):
    _, fs_vol = vol
    model, fs = _fit_predict(GBMRidge(predictors=SIGNAL_PREDICTORS), ds)
    info = model.explain()["horizons"][1]
    assert info["k"] > 0.0
    coef = info["ridge_coef"]
    assert coef["x_signal"] > 0 and max(coef, key=lambda name: abs(coef[name])) == "x_signal"
    assert mean_pinball(fs, ds, 1) < mean_pinball(fs_vol, ds, 1)
    assert hit_rate(fs, ds, 1) > 0.52


def test_ridge_ignores_pure_noise(ds, vol):
    _, fs_vol = vol
    model, fs = _fit_predict(GBMRidge(predictors=NOISE_PREDICTORS), ds)
    ks = [model.explain()["horizons"][h]["k"] for h in HORIZONS]
    assert ks[0] == 0.0 and max(ks) <= 0.2, ks
    np.testing.assert_array_equal(fs.hslice(1), fs_vol.hslice(1))  # k = 0 reproduces gbm_vol exactly
    assert _relative_difference(fs, fs_vol) < 0.01


# ---------------------------------------------------------------------------------------
# gbm_tilt
# ---------------------------------------------------------------------------------------


def test_tilt_ranks_the_signal_first_and_does_no_harm(ds, vol):
    _, fs_vol = vol
    model, fs = _fit_predict(GBMTilt(), ds)
    info = model.explain()["horizons"][1]
    assert next(iter(info["location_importance"])) == "x_signal"
    for h in HORIZONS:
        assert mean_pinball(fs, ds, h) <= mean_pinball(fs_vol, ds, h) * 1.002


def test_tilt_finds_the_signal_given_enough_data_and_shrinks_without_it(ds_long):
    _, fs_vol = _fit_predict(GBMVol(), ds_long)
    model, fs = _fit_predict(GBMTilt(), ds_long)
    info = model.explain()["horizons"][1]
    assert info["k"] >= 0.3
    assert next(iter(info["location_importance"])) == "x_signal"
    assert hit_rate(fs, ds_long, 1) > 0.53
    assert mean_pinball(fs, ds_long, 1) < mean_pinball(fs_vol, ds_long, 1)

    blind = without_columns(ds_long, ["x_signal"])
    _, fs_vol_blind = _fit_predict(GBMVol(), blind)
    model_blind, fs_blind = _fit_predict(GBMTilt(), blind)
    ks = [model_blind.explain()["horizons"][h]["k"] for h in HORIZONS]
    assert ks[0] < info["k"] and max(ks) <= 0.2, ks
    assert _relative_difference(fs_blind, fs_vol_blind) < 0.01


# ---------------------------------------------------------------------------------------
# gbm_q
# ---------------------------------------------------------------------------------------


def test_quantile_model_is_monotone_and_calibrated(ds, vol):
    _, fs_vol = vol
    model, fs = _fit_predict(GBMQuantile(), ds)
    assert (np.diff(fs.q, axis=-1) >= 0).all()
    assert 0.75 <= coverage(fs, ds, 1, 0.80) <= 0.85
    assert 0.92 <= coverage(fs, ds, 1, 0.95) <= 0.97
    for h in (7, 30):
        assert 0.65 <= coverage(fs, ds, h, 0.80) <= 0.92
        assert 0.85 <= coverage(fs, ds, h, 0.95) <= 0.99
    for h in HORIZONS:  # regularised enough not to fall far behind the scale model
        assert mean_pinball(fs, ds, h) < mean_pinball(fs_vol, ds, h) * 1.03
    assert model.explain()["horizons"][1]["quantile_importance"]


def test_quantile_model_has_no_forecast_inside_the_ewma_warmup(ds):
    model = GBMQuantile().fit(ds, ds.index[1500])
    fs = model.predict(ds, ds.index[[5, 29, 30, 31, 1600]])
    finite = np.isfinite(fs.q).all(axis=-1).all(axis=-1)
    assert finite.tolist() == [False, False, True, True, True]


# ---------------------------------------------------------------------------------------
# longer runs (deselected by default)
# ---------------------------------------------------------------------------------------


@pytest.mark.slow
def test_ridge_default_predictors_plus_signal_with_more_data(ds_long):
    _, fs_vol = _fit_predict(GBMVol(), ds_long)
    model, fs = _fit_predict(GBMRidge(predictors=DEFAULT_RIDGE_PREDICTORS + ("x_signal",)), ds_long)
    assert model.explain()["horizons"][1]["k"] > 0.0
    assert hit_rate(fs, ds_long, 1) > 0.53
    assert mean_pinball(fs, ds_long, 1) < mean_pinball(fs_vol, ds_long, 1)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(FORECASTERS))
def test_fit_time_at_backtest_scale(name):
    """About 5,000 rows by 120 features must fit in well under 30 seconds on one thread."""
    base = make_synthetic_dataset(n=5000, seed=11)
    rng = np.random.default_rng(0)
    extra = {f"x_extra_{i}": rng.standard_normal(len(base)) for i in range(120 - base.features.shape[1])}
    extra.update({f"x_late_{i}": np.where(np.arange(len(base)) < 3000, np.nan, rng.standard_normal(len(base))) for i in range(5)})
    ds = with_extra_columns(base, extra)
    start = time.perf_counter()
    model = FORECASTERS[name]().fit(ds, ds.index[-31])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model.predict(ds, ds.index[-200:])
    predict_seconds = time.perf_counter() - start
    print(f"{name}: fit {fit_seconds:.1f}s, predict(200 origins) {predict_seconds:.2f}s on {ds.features.shape}")
    assert fit_seconds < 30.0 and predict_seconds < 5.0
