"""Contract and behaviour tests for the statistical forecasters (candle.models.stat)."""

from __future__ import annotations

import pickle
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from candle.core import HORIZONS, QUANTILE_LEVELS, Dataset, Forecaster, InsufficientData
from candle.models import stat
from candle.models.stat import (
    FORECASTERS,
    GarchForecaster,
    HarForecaster,
    RandomWalkEWMA,
    RandomWalkHistorical,
)
from candle.testing import assert_forecast_contract, assert_no_lookahead, make_synthetic_dataset

NAMES = list(FORECASTERS)
TRAIN_POS = 1540  # 70% of the standard synthetic dataset


def _fitted(name: str, ds: Dataset, pos: int = TRAIN_POS):
    return FORECASTERS[name]().fit(ds, ds.index[pos])


def _without_dvol(ds: Dataset) -> Dataset:
    return Dataset(ds.bars, ds.features.drop(columns=["drv_dvol"]), dict(ds.meta))


def _reanchored(ds: Dataset, hours: int) -> Dataset:
    """The same bars and features, labelled as if the daily bars closed ``hours`` later."""
    index = ds.index + pd.Timedelta(hours=hours)
    return Dataset(ds.bars.set_axis(index), ds.features.set_axis(index), dict(ds.meta))


# ---------------------------------------------------------------------------------------
# registry and protocol
# ---------------------------------------------------------------------------------------


def test_registry_returns_fresh_unfitted_forecasters(synth_ds_small):
    assert list(FORECASTERS) == ["rw_hist", "rw_ewma", "garch", "har"]
    for name, factory in FORECASTERS.items():
        a, b = factory(), factory()
        assert a is not b
        assert a.name == name
        assert isinstance(a, Forecaster)
        assert isinstance(a.version, str) and a.version
        assert not getattr(a, "isolated", False)
        with pytest.raises(RuntimeError, match="fit"):
            a.predict(synth_ds_small, synth_ds_small.index[-2:])


@pytest.mark.parametrize("name", NAMES)
def test_no_lookahead(name, synth_ds):
    assert_no_lookahead(FORECASTERS[name], synth_ds)


@pytest.mark.parametrize("name", NAMES)
def test_forecast_contract(name, synth_ds):
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 120]
    fs = _fitted(name, synth_ds).predict(synth_ds, origins)
    assert fs.model == name
    assert_forecast_contract(fs, origins, min_finite=1.0)


@pytest.mark.parametrize("name", NAMES)
def test_pickle_round_trip(name, synth_ds):
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 30]
    model = _fitted(name, synth_ds)
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(clone.predict(synth_ds, origins).q, model.predict(synth_ds, origins).q)
    fresh = pickle.loads(pickle.dumps(FORECASTERS[name]()))
    np.testing.assert_array_equal(
        fresh.fit(synth_ds, origins[0]).predict(synth_ds, origins).q, model.predict(synth_ds, origins).q
    )


@pytest.mark.parametrize("name", NAMES)
def test_predict_on_truncated_and_extended_datasets(name, synth_ds):
    train_end = synth_ds.index[TRAIN_POS]
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 60]
    # fitted on exactly what was knowable at train_end, then asked about later origins
    model = FORECASTERS[name]().fit(synth_ds.truncate(train_end), train_end)
    extended = model.predict(synth_ds, origins)
    assert np.isfinite(extended.q).all()
    reference = FORECASTERS[name]().fit(synth_ds, train_end).predict(synth_ds, origins)
    np.testing.assert_allclose(extended.q, reference.q, rtol=1e-12, atol=0)
    truncated = model.predict(synth_ds.truncate(origins[-1]), origins)
    np.testing.assert_allclose(truncated.q, extended.q, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_predict_on_another_dataset(name, synth_ds):
    model = _fitted(name, synth_ds)
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 40]
    expected = model.predict(synth_ds, origins).q
    # the same bars anchored at another hour: only the labels move
    shifted = _reanchored(synth_ds, 12)
    got = model.predict(shifted, origins + pd.Timedelta(hours=12))
    np.testing.assert_allclose(got.q, expected, rtol=1e-12, atol=0)
    # an unrelated, shorter dataset: forecasts come from its own history
    other = make_synthetic_dataset(n=1000, seed=7, start="2021-06-01")
    other_origins = other.index[700:760]
    fs = model.predict(other, other_origins)
    assert_forecast_contract(fs, other_origins, min_finite=1.0)
    assert not np.allclose(fs.q[:40], expected)


@pytest.mark.parametrize("name", NAMES)
def test_predict_rejects_unknown_origins(name, synth_ds):
    model = _fitted(name, synth_ds)
    with pytest.raises(KeyError):
        model.predict(synth_ds, synth_ds.index[-3:] + pd.Timedelta(hours=1))
    empty = model.predict(synth_ds, synth_ds.index[:0])
    assert len(empty) == 0


# ---------------------------------------------------------------------------------------
# minimum history
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,too_short,enough",
    [
        ("rw_hist", 393, 394),  # 365 realized 30-day returns: rows 0..p-30
        ("rw_ewma", 453, 454),  # 365 standardized 30-day outcomes from row 60 on
        ("garch", 749, 750),  # 750 daily returns
        ("har", 557, 558),  # 500 usable 30-day regression rows from row 29 on
    ],
)
def test_insufficient_history_raises(name, too_short, enough, synth_ds):
    with pytest.raises(InsufficientData, match=name):
        FORECASTERS[name]().fit(synth_ds, synth_ds.index[too_short])
    FORECASTERS[name]().fit(synth_ds, synth_ds.index[enough])


def test_failed_refit_leaves_the_model_unusable(synth_ds):
    model = _fitted("garch", synth_ds)
    with pytest.raises(InsufficientData):
        model.fit(synth_ds, synth_ds.index[100])
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(synth_ds, synth_ds.index[-2:])


@pytest.mark.parametrize(
    "name,first_finite",
    [
        ("rw_hist", {1: 365, 7: 371, 30: 394}),
        ("rw_ewma", {1: 60, 7: 60, 30: 60}),
        ("garch", {1: 60, 7: 60, 30: 60}),
        ("har", {1: 29, 7: 29, 30: 29}),
    ],
)
def test_nan_slices_at_early_origins(name, first_finite, synth_ds):
    origins = synth_ds.index[:450]
    fs = _fitted(name, synth_ds).predict(synth_ds, origins)
    for h, first in first_finite.items():
        finite = np.isfinite(fs.hslice(h)).all(axis=1)
        assert not finite[:first].any(), f"h={h}: forecast before row {first}"
        assert finite[first:].all(), f"h={h}: missing forecast from row {first} on"


# ---------------------------------------------------------------------------------------
# exact definitions
# ---------------------------------------------------------------------------------------


def test_rw_hist_is_the_expanding_empirical_distribution(synth_ds):
    model = RandomWalkHistorical().fit(synth_ds, synth_ds.index[TRAIN_POS])
    origins = synth_ds.index[[400, 1000, 2100]]
    fs = model.predict(synth_ds, origins)
    for i, p in enumerate([400, 1000, 2100]):
        for h in HORIZONS:
            realized = synth_ds.target(h).to_numpy()[: p - h + 1]
            assert np.isfinite(realized).all()
            np.testing.assert_allclose(fs.hslice(h)[i], np.quantile(realized, QUANTILE_LEVELS), rtol=1e-12)


def test_rw_ewma_scale_follows_riskmetrics(synth_ds):
    r = synth_ds.log_returns().to_numpy()
    var = np.full(len(r), np.nan)
    var[60] = np.mean(r[1:61] ** 2)
    for t in range(61, len(r)):
        var[t] = 0.94 * var[t - 1] + 0.06 * r[t] ** 2
    model = RandomWalkEWMA().fit(synth_ds, synth_ds.index[TRAIN_POS])
    origins = synth_ds.index[60:]
    scale = model.scale(synth_ds, origins)
    assert list(scale.columns) == list(HORIZONS)
    for h in HORIZONS:
        np.testing.assert_allclose(scale[h].to_numpy(), np.sqrt(h * var[60:]), rtol=1e-10)


def test_scale_times_shape_gives_the_quantiles(synth_ds):
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 20]
    for name in ("rw_ewma", "garch", "har"):
        model = _fitted(name, synth_ds)
        fs, scale = model.predict(synth_ds, origins), model.scale(synth_ds, origins)
        for h in HORIZONS:
            # the forecast is s[t, h] times one fixed shape per horizon (and specification)
            ratio = fs.hslice(h) / scale[h].to_numpy()[:, None]
            np.testing.assert_allclose(ratio, np.broadcast_to(ratio[0], ratio.shape), rtol=1e-9)


def test_garch_multi_day_variance_sums_expected_daily_variances(synth_ds):
    model = _fitted("garch", synth_ds)
    p = model.params_
    rho = p.alpha + p.gamma / 2 + p.beta
    assert rho < 1
    long_run = p.omega / (1 - rho)
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 10]
    scale = model.scale(synth_ds, origins)
    var1 = scale[1].to_numpy() ** 2
    for h in (7, 30):
        expected = sum(long_run + rho ** (k - 1) * (var1 - long_run) for k in range(1, h + 1))
        np.testing.assert_allclose(scale[h].to_numpy() ** 2, expected, rtol=1e-10)


def test_garch_one_day_variance_follows_the_gjr_recursion(synth_ds):
    model = _fitted("garch", synth_ds)
    p = model.params_
    r = synth_ds.log_returns().to_numpy()
    var = p.omega / (1 - (p.alpha + p.gamma / 2 + p.beta))
    path = [var]
    for t in range(1, len(r)):
        var = p.omega + (p.alpha + p.gamma * (r[t] < 0)) * r[t] ** 2 + p.beta * var
        path.append(var)
    got = model.scale(synth_ds, synth_ds.index[60:])[1].to_numpy() ** 2
    np.testing.assert_allclose(got, np.asarray(path)[60:], rtol=1e-10)


def test_garch_recovers_the_synthetic_process(synth_ds):
    model = _fitted("garch", synth_ds)
    p = model.params_
    assert model.variant_ == "gjr"
    # true process: alpha 0.06, gamma 0.04, beta 0.90, t(5) shocks, daily vol 3.5%
    assert 0.02 < p.alpha < 0.10 and 0.0 < p.gamma < 0.10 and 0.85 < p.beta < 0.95
    assert 3.5 < p.nu < 9.0
    assert 0.025 < np.sqrt(p.long_run_variance) < 0.05  # daily units, not percent


def test_har_coefficients_match_an_independent_regression(synth_ds):
    model = HarForecaster().fit(synth_ds, synth_ds.index[TRAIN_POS])
    bars = synth_ds.bars.iloc[: TRAIN_POS + 1]
    v = bars["rv"].where(bars["rv"].notna(), bars["gk_var"])
    r = np.log(bars["close"] / bars["close"].shift(1))
    v30 = v.rolling(30).mean()
    frame = pd.DataFrame(
        {
            "const": 1.0,
            "lv1": np.log(v),
            "lv7": np.log(v.rolling(7).mean()),
            "lv30": np.log(v30),
            "lev": np.minimum(r, 0.0) / np.sqrt(v30),
        }
    )
    for j, h in enumerate(HORIZONS):
        label = np.log(v.rolling(h).mean().shift(-h))
        data = frame.assign(y=label).dropna()
        coef, *_ = np.linalg.lstsq(data.drop(columns="y").to_numpy(), data["y"].to_numpy(), rcond=None)
        np.testing.assert_allclose(model.coef_base_[j], coef, rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------------------
# HAR: implied-volatility specification
# ---------------------------------------------------------------------------------------


def test_har_without_dvol_column(synth_ds):
    ds = _without_dvol(synth_ds)
    model = HarForecaster().fit(ds, ds.index[TRAIN_POS])
    assert model.dvol_horizons == ()
    origins = ds.index[TRAIN_POS : TRAIN_POS + 60]
    assert_forecast_contract(model.predict(ds, origins), origins, min_finite=1.0)
    assert_no_lookahead(HarForecaster, ds)


def test_har_uses_the_right_specification_per_origin(synth_ds):
    train_end = synth_ds.index[TRAIN_POS]
    with_dvol = HarForecaster().fit(synth_ds, train_end)
    assert with_dvol.dvol_horizons == HORIZONS
    base_only = HarForecaster().fit(_without_dvol(synth_ds), train_end)

    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 60]
    gap = origins[10:25]
    features = synth_ds.features.copy()
    features.loc[gap, "drv_dvol"] = np.nan
    patchy = Dataset(synth_ds.bars, features, dict(synth_ds.meta))

    got = with_dvol.predict(patchy, origins).q
    in_gap = np.asarray(origins.isin(gap))
    # where DVOL is missing: exactly the specification without it
    np.testing.assert_allclose(got[in_gap], base_only.predict(patchy, origins).q[in_gap], rtol=1e-12)
    # elsewhere: the DVOL specification, as on the complete data, and different from the base
    np.testing.assert_allclose(got[~in_gap], with_dvol.predict(synth_ds, origins).q[~in_gap], rtol=1e-12)
    assert not np.allclose(got[~in_gap], base_only.predict(patchy, origins).q[~in_gap])


def test_har_fits_dvol_specification_only_with_enough_dvol_history(synth_ds):
    # drv_dvol starts at row 880; the DVOL regression for horizon h uses rows 880..p-h
    assert HarForecaster().fit(synth_ds, synth_ds.index[1200]).dvol_horizons == ()
    assert HarForecaster().fit(synth_ds, synth_ds.index[1250]).dvol_horizons == (1,)
    assert HarForecaster().fit(synth_ds, synth_ds.index[1274]).dvol_horizons == (1, 7, 30)


# ---------------------------------------------------------------------------------------
# GARCH: fallback chain
# ---------------------------------------------------------------------------------------

_REAL_ARCH_MODEL = stat.arch_model


def _arch_failing_for(*, asymmetric: bool, symmetric: bool):
    def fake(*args, **kwargs):
        if (kwargs.get("o", 0) > 0 and asymmetric) or (kwargs.get("o", 0) == 0 and symmetric):
            raise np.linalg.LinAlgError("simulated estimation failure")
        return _REAL_ARCH_MODEL(*args, **kwargs)

    return fake


def _arch_with_result(transform):
    """An arch_model whose fit result is replaced by ``transform(real_result)``."""

    class _Wrapped:
        def __init__(self, model):
            self._model = model

        def fit(self, **kwargs):
            return transform(self._model.fit(**kwargs))

    return lambda *args, **kwargs: _Wrapped(_REAL_ARCH_MODEL(*args, **kwargs))


def test_garch_falls_back_to_plain_garch(monkeypatch, synth_ds):
    monkeypatch.setattr(stat, "arch_model", _arch_failing_for(asymmetric=True, symmetric=False))
    model = _fitted("garch", synth_ds)
    assert model.variant_ == "garch"
    assert model.params_.gamma == 0.0 and 0.8 < model.params_.beta < 1.0
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 60]
    assert_forecast_contract(model.predict(synth_ds, origins), origins, min_finite=1.0)
    assert_no_lookahead(GarchForecaster, synth_ds)


def test_garch_falls_back_to_ewma_scale(monkeypatch, synth_ds):
    monkeypatch.setattr(stat, "arch_model", _arch_failing_for(asymmetric=True, symmetric=True))
    model = _fitted("garch", synth_ds)
    assert model.variant_ == "ewma" and model.params_ is None
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 60]
    ewma = _fitted("rw_ewma", synth_ds)
    np.testing.assert_allclose(model.predict(synth_ds, origins).q, ewma.predict(synth_ds, origins).q, rtol=1e-12)
    assert model.predict(synth_ds, origins).model == "garch"


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda res: SimpleNamespace(params=res.params, convergence_flag=9), id="not-converged"),
        pytest.param(lambda res: SimpleNamespace(params=res.params * np.nan, convergence_flag=0), id="nan-params"),
        pytest.param(
            lambda res: SimpleNamespace(params=res.params.where(res.params.index != "beta[1]", 1.2), convergence_flag=0),
            id="explosive-beta",
        ),
    ],
)
def test_garch_rejects_unusable_estimates(transform, monkeypatch, synth_ds):
    monkeypatch.setattr(stat, "arch_model", _arch_with_result(transform))
    model = _fitted("garch", synth_ds)
    assert model.variant_ == "ewma"


def test_garch_caps_persistence(monkeypatch, synth_ds):
    def integrated(res):
        params = res.params.copy()
        params["alpha[1]"], params["gamma[1]"], params["beta[1]"] = 0.08, 0.06, 0.92  # persistence 1.03
        return SimpleNamespace(params=params, convergence_flag=0)

    monkeypatch.setattr(stat, "arch_model", _arch_with_result(integrated))
    model = _fitted("garch", synth_ds)
    assert model.variant_ == "gjr"
    assert model.params_.persistence == pytest.approx(stat.MAX_PERSISTENCE)
    assert np.isfinite(model.params_.long_run_variance) and model.params_.long_run_variance > 0
    origins = synth_ds.index[TRAIN_POS : TRAIN_POS + 60]
    assert_forecast_contract(model.predict(synth_ds, origins), origins, min_finite=1.0)


# ---------------------------------------------------------------------------------------
# robustness to what real data contains
# ---------------------------------------------------------------------------------------


def _with_real_world_hazards(ds: Dataset) -> Dataset:
    """Crash and squeeze days, a flat exchange halt with degenerate ranges, an hourly-data gap."""
    bars = ds.bars.copy()
    log_close = np.log(bars["close"].to_numpy())
    for row, jump in ((700, -0.69), (701, 0.26), (1200, -0.45), (1350, 0.30)):  # -50%, +30%, ...
        log_close[row:] += jump
    log_close[900:910] = log_close[899]  # ten days without a trade
    close = np.exp(log_close)
    bars["close"] = close
    bars["open"] = np.r_[close[0], close[:-1]]
    bars["high"] = np.maximum(bars["high"].to_numpy(), np.maximum(bars["open"], close))
    bars["low"] = np.minimum(bars["low"].to_numpy(), np.minimum(bars["open"], close))
    gk = bars["gk_var"].to_numpy().copy()
    gk[900:910] = 1e-12
    gk[[700, 701, 1200, 1350]] = [0.3, 0.05, 0.15, 0.08]
    bars["gk_var"] = gk
    rv = bars["rv"].to_numpy().copy()
    rv[1000:1100] = np.nan  # hourly source outage: the proxy falls back to Garman-Klass
    rv[[1200, 1350]] = [0.2, 0.09]
    bars["rv"] = rv
    features = ds.features.copy()
    dvol = features["drv_dvol"].to_numpy().copy()
    for row in (1200, 1350):  # implied volatility jumps with the crash and decays back
        dvol[row : row + 10] *= 1.0 + 1.5 * 0.7 ** np.arange(10)
    features["drv_dvol"] = dvol
    return Dataset(bars, features, dict(ds.meta))


@pytest.mark.parametrize("name,drop_dvol", [(name, False) for name in NAMES] + [("har", True)])
def test_robust_to_crashes_halts_and_gaps(name, drop_dvol, synth_ds):
    ds = _with_real_world_hazards(synth_ds)
    if drop_dvol:
        ds = _without_dvol(ds)
    model = _fitted(name, ds)
    if name == "garch":
        assert model.variant_ == "gjr"
    origins = ds.index[TRAIN_POS : TRAIN_POS + 60]
    assert_forecast_contract(model.predict(ds, origins), origins, min_finite=1.0)
    # forecasts right after the shocks exist and are wider than before them
    around = ds.index[[1199, 1200, 1201]]
    fs = model.predict(ds, around)
    assert np.isfinite(fs.q).all()
    width = fs.hslice(1)[:, -1] - fs.hslice(1)[:, 0]
    if name != "rw_hist":
        assert width[1] > 1.5 * width[0]


# ---------------------------------------------------------------------------------------
# speed (5,000 rows: fit under ~5 s, predict of 30 origins under ~0.5 s)
# ---------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_fit_and_predict_are_fast_on_5000_rows(name):
    ds = make_synthetic_dataset(n=5000, seed=3)
    origins = ds.index[-30:]
    start = time.perf_counter()
    model = FORECASTERS[name]().fit(ds, origins[0])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    fs = model.predict(ds, origins)
    predict_seconds = time.perf_counter() - start
    assert np.isfinite(fs.q).all()
    assert fit_seconds < 5.0, f"{name} fit took {fit_seconds:.2f}s"
    assert predict_seconds < 0.5, f"{name} predict took {predict_seconds:.3f}s"
