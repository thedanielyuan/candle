"""Tests for the shared contract (candle.core) and test utilities (candle.testing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri
from scipy.stats import norm

from candle.core import (
    HORIZONS,
    N_LEVELS,
    QUANTILE_LEVELS,
    ContractError,
    Dataset,
    Forecaster,
    ForecastSet,
    InsufficientData,
    cdf_from_quantiles,
    check_time_index,
    fix_crossing,
    interp_quantiles,
    interval_levels,
    level_index,
    pinball_loss,
    standardized_quantiles,
    utc_index,
    utc_timestamp,
    variance_proxy,
)
from candle.testing import (
    NaiveForecaster,
    assert_forecast_contract,
    assert_no_lookahead,
    corrupt_after,
    make_synthetic_dataset,
)

# ---------------------------------------------------------------------------------------
# grid and time helpers
# ---------------------------------------------------------------------------------------


def test_quantile_grid():
    assert N_LEVELS == 199
    assert QUANTILE_LEVELS[0] == 0.005 and QUANTILE_LEVELS[-1] == 0.995
    assert QUANTILE_LEVELS[level_index(0.5)] == 0.5
    for cov, (lo, hi) in {0.5: (0.25, 0.75), 0.8: (0.1, 0.9), 0.9: (0.05, 0.95), 0.95: (0.025, 0.975)}.items():
        assert interval_levels(cov) == (lo, hi)
        assert QUANTILE_LEVELS[level_index(lo)] == lo and QUANTILE_LEVELS[level_index(hi)] == hi
    with pytest.raises(ContractError):
        level_index(0.123456)


@pytest.mark.parametrize(
    "values,unit",
    [([1796860800, 1796947200], "s"), ([1796860800000, 1796947200000], "ms"), (["2026-12-10", "2026-12-11"], None)],
)
def test_utc_index_is_canonical(values, unit):
    idx = utc_index(values, unit=unit)
    check_time_index(idx)
    assert idx.unit == "ns" and str(idx.tz) == "UTC" and idx.name == "time"
    assert idx[0] == pd.Timestamp("2026-12-10", tz="UTC")
    assert utc_timestamp("2026-12-10") == idx[0]


def test_check_time_index_rejects_bad_indexes():
    good = utc_index(["2026-01-01", "2026-01-02", "2026-01-03"])
    check_time_index(good, gapless_days=True)
    with pytest.raises(ContractError):
        check_time_index(pd.DatetimeIndex(["2026-01-01", "2026-01-02"]))  # naive
    with pytest.raises(ContractError):
        check_time_index(pd.to_datetime([0, 86400], unit="s", utc=True))  # not ns
    with pytest.raises(ContractError):
        check_time_index(utc_index(["2026-01-02", "2026-01-01"]))  # unsorted
    with pytest.raises(ContractError):
        check_time_index(utc_index(["2026-01-01", "2026-01-03"]), gapless_days=True)


# ---------------------------------------------------------------------------------------
# quantile helpers
# ---------------------------------------------------------------------------------------


def test_cdf_from_quantiles_matches_normal():
    q = 0.03 * ndtri(QUANTILE_LEVELS)
    ys = np.array([-0.05, -0.01, 0.0, 0.004, 0.02, 0.06])
    got = cdf_from_quantiles(np.tile(q, (len(ys), 1)), ys)
    np.testing.assert_allclose(got, norm.cdf(ys / 0.03), atol=2e-3)
    assert cdf_from_quantiles(q, 0.0) == pytest.approx(0.5, abs=1e-12)
    assert cdf_from_quantiles(q, -10.0) == pytest.approx(0.0025)
    assert cdf_from_quantiles(q, 10.0) == pytest.approx(0.9975)
    assert np.isnan(cdf_from_quantiles(q, np.nan))
    assert np.isnan(cdf_from_quantiles(np.full(N_LEVELS, np.nan), 0.0))


def test_cdf_from_quantiles_handles_flat_segments():
    q = np.zeros(N_LEVELS)
    assert cdf_from_quantiles(q, -1.0) == pytest.approx(0.0025)
    assert cdf_from_quantiles(q, 1.0) == pytest.approx(0.9975)
    assert np.isfinite(cdf_from_quantiles(q, 0.0))


def test_pit_of_correct_forecast_is_uniform():
    rng = np.random.default_rng(0)
    sig = rng.uniform(0.01, 0.06, size=20_000)
    y = sig * rng.standard_normal(20_000)
    q = sig[:, None] * ndtri(QUANTILE_LEVELS)[None, :]
    pit = cdf_from_quantiles(q, y)
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    assert np.abs(hist / len(pit) - 0.1).max() < 0.012


def test_pinball_loss_is_minimised_by_true_quantiles():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(50_000)
    true_q = ndtri(QUANTILE_LEVELS)
    loss_true = pinball_loss(np.tile(true_q, (len(y), 1)), y).mean()
    loss_wide = pinball_loss(np.tile(1.5 * true_q, (len(y), 1)), y).mean()
    loss_shift = pinball_loss(np.tile(true_q + 0.3, (len(y), 1)), y).mean()
    assert loss_true < loss_wide and loss_true < loss_shift
    # twice the mean pinball loss over the grid approximates the CRPS; for a correct N(0,1)
    # forecast of N(0,1) outcomes the expected CRPS is 1/sqrt(pi) = 0.5642
    assert 2 * loss_true == pytest.approx(1 / np.sqrt(np.pi), abs=0.006)


def test_interp_quantiles_recovers_normal_and_extrapolates():
    src = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    src_q = 0.04 * ndtri(src) + 0.01
    out = interp_quantiles(src, np.tile(src_q, (3, 2, 1)))
    assert out.shape == (3, 2, N_LEVELS)
    np.testing.assert_allclose(out[0, 0], 0.04 * ndtri(QUANTILE_LEVELS) + 0.01, atol=1e-12)
    assert (np.diff(out, axis=-1) >= 0).all()


def test_fix_crossing_and_standardized_quantiles():
    q = np.array([[0.3, 0.1, 0.2], [np.nan, np.nan, np.nan]])
    fixed = fix_crossing(q)
    np.testing.assert_array_equal(fixed[0], [0.1, 0.2, 0.3])
    assert np.isnan(fixed[1]).all()

    rng = np.random.default_rng(2)
    scale = rng.uniform(0.01, 0.05, size=5000)
    y = 0.002 + scale * rng.standard_normal(5000)
    scale[:50] = np.nan
    zq = standardized_quantiles(y, scale, loc=0.002)
    np.testing.assert_allclose(zq[level_index(0.5)], 0.0, atol=0.06)
    np.testing.assert_allclose(zq[level_index(0.975)], 1.96, atol=0.15)
    with pytest.raises(InsufficientData):
        standardized_quantiles(y[:20], scale[:20])


# ---------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------


def test_synthetic_dataset_is_valid_and_has_documented_structure(synth_ds):
    ds = synth_ds
    assert len(ds) == 2200
    assert ds.index[0] == pd.Timestamp("2019-01-01", tz="UTC")
    r = ds.log_returns()
    assert 0.02 < r.std() < 0.06
    assert ds.bars["rv"].isna().sum() == int(0.15 * 2200)
    assert ds.bars["gk_var"].notna().all() and (ds.bars["gk_var"] > 0).all()
    assert variance_proxy(ds.bars).notna().all()
    assert ds.features["drv_dvol"].isna().sum() == int(0.40 * 2200)
    # the planted signal predicts the next bar's standardized return
    z_next = (r / ds.meta["true_sigma"]).shift(-1)
    corr = np.corrcoef(ds.features["x_signal"].iloc[:-1], z_next.iloc[:-1])[0, 1]
    assert 0.05 < corr < 0.16
    assert abs(np.corrcoef(ds.features["x_noise_1"].iloc[:-1], z_next.iloc[:-1])[0, 1]) < 0.05


def test_dataset_targets_and_truncate(synth_ds):
    ds = synth_ds
    c = ds.close.to_numpy()
    y7 = ds.target(7).to_numpy()
    assert y7[10] == pytest.approx(np.log(c[17] / c[10]))
    assert np.isnan(y7[-7:]).all() and np.isfinite(y7[:-7]).all()
    t = ds.index[500]
    cut = ds.truncate(t)
    assert len(cut) == 501 and cut.index[-1] == t and ds.pos(t) == 500
    assert np.isnan(cut.target(1).iloc[-1])


def test_dataset_rejects_contract_violations(synth_ds):
    bars, feats = synth_ds.bars, synth_ds.features
    with pytest.raises(ContractError):
        Dataset(bars.drop(columns=["rv"]), feats)
    with pytest.raises(ContractError):
        Dataset(bars, feats.iloc[:-1])
    with pytest.raises(ContractError):
        Dataset(bars, feats.assign(bad=1))  # integer column
    with pytest.raises(ContractError):
        Dataset(bars, feats.assign(bad=np.inf))
    with pytest.raises(ContractError):
        Dataset(bars.drop(bars.index[5]), feats.drop(feats.index[5]))  # gap in the daily grid


# ---------------------------------------------------------------------------------------
# ForecastSet
# ---------------------------------------------------------------------------------------


def _normal_fs(origins, sigma=0.03, model="m"):
    z = ndtri(QUANTILE_LEVELS)
    q = np.stack([np.tile(sigma * np.sqrt(h) * z, (len(origins), 1)) for h in HORIZONS], axis=1)
    return ForecastSet(model, origins, q)


def test_forecastset_accessors(synth_ds):
    origins = synth_ds.index[100:110]
    fs = _normal_fs(origins)
    assert fs.hslice(7).shape == (10, N_LEVELS)
    assert fs.median(1).abs().max() < 1e-12
    iv = fs.interval(1, 0.95)
    np.testing.assert_allclose(iv["hi"], 0.03 * 1.959964, rtol=1e-5)
    np.testing.assert_allclose(fs.prob_up(30), 0.5, atol=1e-12)
    pq = fs.price_quantiles(1, synth_ds.close)
    assert pq.shape == (10, N_LEVELS)
    np.testing.assert_allclose(pq[0.5], synth_ds.close.reindex(origins))
    pit = fs.cdf(1, synth_ds.target(1))
    assert pit.between(0, 1).all()


def test_forecastset_validation(synth_ds):
    origins = synth_ds.index[:3]
    good = _normal_fs(origins).q
    with pytest.raises(ContractError):
        ForecastSet("m", origins, good[:, :2])
    crossed = good.copy()
    crossed[0, 0, 5] = 9.0
    with pytest.raises(ContractError):
        ForecastSet("m", origins, crossed)
    partial = good.copy()
    partial[1, 2, 7] = np.nan
    with pytest.raises(ContractError):
        ForecastSet("m", origins, partial)
    whole = good.copy()
    whole[1, 2, :] = np.nan
    ForecastSet("m", origins, whole)  # an all-NaN slice is allowed


def test_forecastset_select_concat_roundtrip(synth_ds, tmp_path):
    a = _normal_fs(synth_ds.index[10:20], sigma=0.02)
    b = _normal_fs(synth_ds.index[15:30], sigma=0.05)
    merged = ForecastSet.concat([a, b])
    assert len(merged) == 20 and merged.origins.is_monotonic_increasing
    # later part wins on the overlap
    np.testing.assert_allclose(merged.select(synth_ds.index[15:20]).q, b.select(synth_ds.index[15:20]).q)
    np.testing.assert_allclose(merged.select(synth_ds.index[10:15]).q, a.select(synth_ds.index[10:15]).q)

    path = tmp_path / "fs.parquet"
    merged.to_frame().to_parquet(path)
    back = ForecastSet.from_frame(pd.read_parquet(path), "m")
    assert back.origins.equals(merged.origins) and back.horizons == merged.horizons
    np.testing.assert_array_equal(back.q, merged.q)
    assert len(ForecastSet.empty("m")) == 0
    assert np.isnan(ForecastSet.nan("m", synth_ds.index[:4]).q).all()


# ---------------------------------------------------------------------------------------
# reference forecaster and the look-ahead harness
# ---------------------------------------------------------------------------------------


def test_naive_forecaster_satisfies_contract(synth_ds):
    assert isinstance(NaiveForecaster(), Forecaster)
    origins = synth_ds.index[1500:1560]
    fs = NaiveForecaster().fit(synth_ds, origins[0]).predict(synth_ds, origins)
    assert_forecast_contract(fs, origins)
    assert_no_lookahead(NaiveForecaster)
    # roughly calibrated on GARCH data: the 80% interval covers about 80% of outcomes
    all_origins = synth_ds.index[200:-1]
    full = NaiveForecaster().fit(synth_ds, all_origins[0]).predict(synth_ds, all_origins)
    y = synth_ds.target(1).reindex(all_origins)
    iv = full.interval(1, 0.8)
    assert 0.74 < ((y >= iv["lo"]) & (y <= iv["hi"])).mean() < 0.88


def test_corrupt_after_leaves_the_past_untouched(synth_ds):
    t = synth_ds.index[1000]
    bad = corrupt_after(synth_ds, t)
    pd.testing.assert_frame_equal(bad.bars.loc[:t], synth_ds.bars.loc[:t])
    pd.testing.assert_frame_equal(bad.features.loc[:t], synth_ds.features.loc[:t])
    assert not np.allclose(bad.close.iloc[1001:], synth_ds.close.iloc[1001:])
    assert not np.allclose(bad.features.iloc[1001:].fillna(0), synth_ds.features.iloc[1001:].fillna(0))


class _LeakFullSampleVol(NaiveForecaster):
    """Scales by the volatility of the whole dataset, including rows after the origin."""

    def predict(self, ds, origins):
        base = super().predict(ds, origins)
        return ForecastSet(self.name, origins, base.q * float(ds.log_returns().std()) / 0.035)


class _LeakNextReturn(NaiveForecaster):
    """Shifts each forecast by the return that is realized after the origin."""

    def predict(self, ds, origins):
        base = super().predict(ds, origins)
        nxt = ds.target(1).reindex(origins).fillna(0.0).to_numpy()
        return ForecastSet(self.name, origins, base.q + nxt[:, None, None])


class _LeakUnrealizedLabels(NaiveForecaster):
    """Fits a drift from 7-day labels that are not yet realized at train_end."""

    def fit(self, ds, train_end):
        super().fit(ds, train_end)
        self.drift_ = float(ds.target(7).loc[:train_end].mean())  # last 7 labels look past train_end
        return self

    def predict(self, ds, origins):
        base = super().predict(ds, origins)
        return ForecastSet(self.name, origins, base.q + self.drift_)


class _NonDeterministic(NaiveForecaster):
    def predict(self, ds, origins):
        base = super().predict(ds, origins)
        return ForecastSet(self.name, origins, base.q * (1 + 1e-3 * np.random.default_rng().random()))


@pytest.mark.parametrize("leaky", [_LeakFullSampleVol, _LeakNextReturn, _LeakUnrealizedLabels])
def test_lookahead_harness_catches_leaks(leaky):
    with pytest.raises(AssertionError, match="LOOK-AHEAD"):
        assert_no_lookahead(leaky)


def test_lookahead_harness_catches_nondeterminism():
    with pytest.raises(AssertionError, match="not deterministic"):
        assert_no_lookahead(_NonDeterministic)


def test_member_names_excludes_benchmarks_and_challengers():
    from candle import core
    from candle.models import member_names

    registry = {name: object for name in ("rw_hist", "rw_ewma", "garch", "har", "gbm_vol", "gbm_ridge", "gbm_tilt", "gbm_q", "chronos")}
    assert member_names(registry) == ["garch", "har", "gbm_vol", "gbm_q"]
    assert not set(core.BASELINES) & set(core.CHALLENGERS)
