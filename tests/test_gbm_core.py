"""Tests for the building blocks of the gradient-boosted models (candle.models._gbm_core)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.models._gbm_core import (
    PredictorStandardizer,
    available_predictors,
    ewma_vol,
    predictor_matrix,
    purged_kfold,
    realized_vol_label,
    ridge_coefficients,
    select_shrinkage,
)

# ---------------------------------------------------------------------------------------
# purged K-fold
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 7, 30])
@pytest.mark.parametrize("gappy", [False, True])
def test_purged_kfold_validates_every_row_once_without_label_overlap(horizon, gappy):
    rows = np.arange(40, 1240)
    if gappy:  # eligible rows need not be contiguous (e.g. a label that could not be computed)
        rows = rows[np.random.default_rng(horizon).random(len(rows)) > 0.1]
    folds = purged_kfold(rows, horizon, n_folds=5)
    assert len(folds) == 5

    validated = np.concatenate([va for _, va in folds])
    np.testing.assert_array_equal(np.sort(validated), np.arange(len(rows)))  # each row exactly once

    previous_end = -1
    for tr, va in folds:
        assert len(tr) > 0 and len(va) > 0
        assert np.intersect1d(tr, va).size == 0
        val_rows, train_rows = rows[va], rows[tr]
        # validation blocks are contiguous runs of eligible rows, in time order
        np.testing.assert_array_equal(va, np.arange(va[0], va[-1] + 1))
        assert val_rows[0] > previous_end
        previous_end = val_rows[-1]
        a, b = val_rows[0], val_rows[-1]
        # the validation block spans rows a..b and its labels reach b + horizon; no training
        # row may have a feature row or label window [r, r + horizon] that touches that span
        for r in train_rows:
            assert r + horizon < a or r > b + horizon, (r, a, b)
        # and the purge removes nothing more than that
        expected = rows[(rows < a - horizon) | (rows > b + horizon)]
        np.testing.assert_array_equal(train_rows, expected)


def test_purged_kfold_rejects_too_few_rows():
    with pytest.raises(ValueError, match="at least"):
        purged_kfold(np.arange(3), 1, n_folds=5)


# ---------------------------------------------------------------------------------------
# targets and filters
# ---------------------------------------------------------------------------------------


def test_realized_vol_label_is_log_vol_of_the_next_h_bars():
    var = np.array([1.0, 4.0, 9.0, 16.0, 25.0, 36.0]) * 1e-4
    label = realized_vol_label(var, 2)
    np.testing.assert_allclose(label[0], 0.5 * np.log((4.0 + 9.0) / 2 * 1e-4))
    np.testing.assert_allclose(label[3], 0.5 * np.log((25.0 + 36.0) / 2 * 1e-4))
    assert np.isnan(label[-2:]).all()
    # a dead market (zero variance) is floored rather than producing -inf
    flat = realized_vol_label(np.zeros(5), 1)
    assert np.isfinite(flat[:-1]).all()


def test_ewma_vol_is_causal_and_follows_riskmetrics():
    rng = np.random.default_rng(3)
    r = np.r_[np.nan, rng.normal(0.0, 0.03, size=399)]
    vol = ewma_vol(r, lam=0.94, warmup=30)
    assert np.isnan(vol[:30]).all() and np.isfinite(vol[30:]).all()
    var = np.mean(r[1:31] ** 2)
    np.testing.assert_allclose(vol[30], np.sqrt(var))
    for i in range(31, 400):
        var = 0.94 * var + 0.06 * r[i] ** 2
    np.testing.assert_allclose(vol[-1], np.sqrt(var))
    # changing later returns leaves earlier values untouched
    r2 = r.copy()
    r2[200:] *= 10.0
    np.testing.assert_array_equal(ewma_vol(r2)[:200], vol[:200])
    assert np.isnan(ewma_vol(r[:20])).all()


# ---------------------------------------------------------------------------------------
# ridge predictors
# ---------------------------------------------------------------------------------------


def _frame(**cols):
    index = pd.date_range("2020-01-01", periods=len(next(iter(cols.values()))), freq="D", tz="UTC")
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=index)


def test_predictor_specs_resolve_plain_and_log_ratio_names():
    feats = _frame(a=[1.0, 2.0, 3.0], b=[2.0, 2.0, -1.0], c=[np.nan, 1.0, 1.0])
    specs = ("a", "log(a/b)", "log(c/zzz)", "missing", "log(b/a)")
    assert available_predictors(specs, feats.columns) == ("a", "log(a/b)", "log(b/a)")
    m = predictor_matrix(feats, ("a", "log(a/b)", "missing"))
    np.testing.assert_allclose(m[:, 0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(m[:2, 1], [np.log(0.5), 0.0])
    assert np.isnan(m[2, 1])  # non-positive denominator gives NaN, not an error
    assert np.isnan(m[:, 2]).all()  # a column absent from this frame is all NaN
    with pytest.raises(ValueError, match="predictor"):
        available_predictors(("log(a)",), feats.columns)


def test_standardizer_clips_imputes_and_neutralises_dead_columns():
    rng = np.random.default_rng(0)
    train = np.column_stack([rng.normal(5.0, 2.0, 1000), np.full(1000, np.nan), np.full(1000, 3.0)])
    std = PredictorStandardizer.fit(train)
    out = std.transform(np.array([[5.0, 1.0, 3.0], [1e6, np.nan, 9.0], [np.nan, 2.0, 1.0]]))
    assert abs(out[0, 0]) < 0.1
    assert out[1, 0] == 4.0  # clipped
    assert out[2, 0] == 0.0  # missing -> no tilt
    np.testing.assert_array_equal(out[:, 1:], 0.0)  # all-NaN and constant training columns contribute nothing
    assert std.usable.tolist() == [True, False, False]


def test_ridge_recovers_coefficients_and_shrinks_with_the_penalty():
    rng = np.random.default_rng(1)
    p = rng.standard_normal((4000, 3))
    z = 0.3 * p[:, 0] - 0.2 * p[:, 2] + 0.7 + rng.standard_normal(4000)
    beta = ridge_coefficients(p, z, alpha=1.0)
    np.testing.assert_allclose(beta, [0.3, 0.0, -0.2], atol=0.05)
    assert np.abs(ridge_coefficients(p, z, alpha=1e7)).max() < 1e-3


# ---------------------------------------------------------------------------------------
# shrinkage selection
# ---------------------------------------------------------------------------------------


def _shrinkage_problem(signal_strength: float, n: int = 3000, seed: int = 0):
    rng = np.random.default_rng(seed)
    scale = np.exp(rng.normal(np.log(0.03), 0.3, n))
    m = rng.standard_normal(n)
    z = signal_strength * m + rng.standard_t(5, n) * np.sqrt(3 / 5)
    folds = purged_kfold(np.arange(n), 1)
    return scale * z, scale, m, folds


def test_select_shrinkage_keeps_a_real_signal():
    y, scale, m, folds = _shrinkage_problem(0.2)
    # candidate 1 is the true tilt; candidate 0 says nothing
    choice = select_shrinkage(y, scale, [0.0 * m, 0.2 * m], folds)
    assert choice.candidate == 1 and choice.k >= 0.7
    assert choice.loss < choice.loss_k0
    assert choice.losses.shape == (2, len(choice.k_grid))


def test_select_shrinkage_rejects_noise_and_prefers_zero_on_ties():
    y, scale, m, folds = _shrinkage_problem(0.0)
    flat = select_shrinkage(y, scale, [np.zeros(len(y))], folds)
    assert flat.k == 0.0 and flat.loss == flat.loss_k0
    # pure-noise tilts: across many draws the one-standard-error rule keeps k at zero
    ks = []
    for seed in range(20):
        noise = 0.1 * np.random.default_rng(seed).standard_normal(len(y))
        ks.append(select_shrinkage(y, scale, [noise], folds).k)
    assert np.mean(np.array(ks) == 0.0) >= 0.9, ks


def test_select_shrinkage_one_standard_error_rule():
    y, scale, m, folds = _shrinkage_problem(0.03, seed=5)
    choice = select_shrinkage(y, scale, [m], folds, n_se=0.0)  # plain argmin
    strict = select_shrinkage(y, scale, [m], folds, n_se=1.0)
    assert strict.k <= choice.k == choice.k_argmin
    assert strict.k_argmin == choice.k_argmin
    # the chosen k is within n_se standard errors of the best; anything smaller is not
    assert strict.loss >= choice.loss


def test_select_shrinkage_validates_inputs():
    y, scale, m, folds = _shrinkage_problem(0.0, n=200)
    with pytest.raises(ValueError, match="k_grid"):
        select_shrinkage(y, scale, [m], folds, k_grid=(0.5, 0.0))
    with pytest.raises(ValueError, match="candidate"):
        select_shrinkage(y, scale, [], folds)
