"""Out-of-sample statistical checks of the statistical forecasters on synthetic GJR-GARCH data.

Each model is fitted on the first 70% of the standard synthetic dataset and predicts every
later origin.  The data has volatility clustering, so the volatility models must track the
true conditional volatility, be calibrated, and beat the know-nothing benchmark.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import t as student_t

from candle.core import HORIZONS, QUANTILE_LEVELS, Dataset, interval_levels, level_index, pinball_loss
from candle.models.stat import FORECASTERS, HarForecaster

TRAIN_POS = 1540

#: Allowed |empirical - nominal| coverage per horizon.  Outcomes overlap at 7 and 30 days, so
#: the effective sample shrinks to roughly 660 / h windows and the sampling error grows.
COVERAGE_TOLERANCE = {1: 0.05, 7: 0.08, 30: 0.15}


@pytest.fixture(scope="module")
def oos(synth_ds):
    """Fitted models, their out-of-sample forecasts, and the realized outcomes."""
    train_end = synth_ds.index[TRAIN_POS]
    origins = synth_ds.index[TRAIN_POS:]
    models = {name: factory().fit(synth_ds, train_end) for name, factory in FORECASTERS.items()}
    forecasts = {name: model.predict(synth_ds, origins) for name, model in models.items()}
    outcomes = {h: synth_ds.target(h).reindex(origins).to_numpy() for h in HORIZONS}
    return models, forecasts, outcomes, origins


@pytest.mark.parametrize("name", list(FORECASTERS))
@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("coverage", [0.5, 0.8, 0.95])
def test_interval_coverage_is_close_to_nominal(name, h, coverage, oos):
    _, forecasts, outcomes, _ = oos
    q, y = forecasts[name].hslice(h), outcomes[h]
    ok = np.isfinite(y)
    lo, hi = (level_index(level) for level in interval_levels(coverage))
    hit = (y[ok] >= q[ok, lo]) & (y[ok] <= q[ok, hi])
    assert abs(hit.mean() - coverage) < COVERAGE_TOLERANCE[h], (
        f"{name} h={h}: {coverage:.0%} interval covered {hit.mean():.1%} of {ok.sum()} outcomes"
    )


@pytest.mark.parametrize("name,min_corr", [("garch", 0.95), ("har", 0.9), ("rw_ewma", 0.9)])
def test_one_day_scale_tracks_true_volatility(name, min_corr, oos, synth_ds):
    models, _, _, origins = oos
    scale = models[name].scale(synth_ds, origins)[1].to_numpy()
    truth = synth_ds.meta["true_sigma_next"][TRAIN_POS:]
    corr = np.corrcoef(scale, truth)[0, 1]
    assert corr > min_corr, f"{name}: correlation with true next-day volatility {corr:.3f}"


def test_har_tracks_true_volatility_without_dvol(synth_ds):
    # synthetic DVOL is nearly the true volatility, so check the base specification alone
    ds = Dataset(synth_ds.bars, synth_ds.features.drop(columns=["drv_dvol"]), dict(synth_ds.meta))
    origins = ds.index[TRAIN_POS:]
    scale = HarForecaster().fit(ds, ds.index[TRAIN_POS]).scale(ds, origins)[1].to_numpy()
    corr = np.corrcoef(scale, synth_ds.meta["true_sigma_next"][TRAIN_POS:])[0, 1]
    assert corr > 0.85, f"har without DVOL: correlation with true next-day volatility {corr:.3f}"


def _mean_pinball(q: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y)
    return float(pinball_loss(q[ok], y[ok]).mean())


@pytest.mark.parametrize("name", ["garch", "har"])
def test_volatility_models_beat_the_benchmarks_at_one_day(name, oos, synth_ds):
    _, forecasts, outcomes, _ = oos
    y = outcomes[1]
    loss = _mean_pinball(forecasts[name].hslice(1), y)
    hist = _mean_pinball(forecasts["rw_hist"].hslice(1), y)
    ewma = _mean_pinball(forecasts["rw_ewma"].hslice(1), y)
    # Even the true volatility with the true t(5) shape gains only ~2% over rw_hist here, so
    # judge the gain as a share of what that oracle achieves.
    sigma = synth_ds.meta["true_sigma_next"][TRAIN_POS:]
    oracle = _mean_pinball(sigma[:, None] * (student_t.ppf(QUANTILE_LEVELS, 5) * np.sqrt(3 / 5)), y)
    assert oracle < loss < hist
    share = (hist - loss) / (hist - oracle)
    assert share > 0.8, f"{name} captures only {share:.0%} of the oracle's gain over rw_hist"
    assert loss < 1.005 * ewma, f"{name} pinball {loss:.6f} vs rw_ewma {ewma:.6f}"
