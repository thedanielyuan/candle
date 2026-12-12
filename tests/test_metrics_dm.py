"""The Diebold-Mariano test (candle.backtest.metrics.diebold_mariano and its use in evaluate)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtri

from candle.backtest.metrics import diebold_mariano, evaluate
from candle.core import QUANTILE_LEVELS, pinball_loss
from candle.testing import make_synthetic_dataset

from .helpers_metrics import dataset_from_returns, normal_forecasts


def _cosine(n: int, j: int) -> np.ndarray:
    t = np.arange(n)
    return np.cos(np.pi * j * (t + 0.5) / n)


def test_dm_matches_a_hand_computed_example():
    # d = c + a * cos(pi * j * (t + 1/2) / n) with j <= B: the j-th cosine transform is
    # a * sqrt(n / 2) and the others are zero, so the variance of the mean is
    # (a^2 n / 2) / B / n and the statistic is c * sqrt(2 B) / a, referred to t with B df.
    n, h = 400, 1  # B = 400 // 200 = 2
    d = 0.1 + 0.2 * _cosine(n, 1) + 0.3 * _cosine(n, 5)  # frequency 5 > B is ignored
    stat, p = diebold_mariano(d, h)
    assert stat == pytest.approx(0.1 * np.sqrt(4) / 0.2, rel=1e-9)  # 1.0
    assert p == pytest.approx(1 - 1 / np.sqrt(3), rel=1e-9)  # 2 * P(t_2 > 1)

    n, h = 1000, 7  # B = 1000 // max(200, 35) = 5
    d = -0.05 + 0.4 * _cosine(n, 3)
    stat, p = diebold_mariano(d, h)
    assert stat == pytest.approx(-0.05 * np.sqrt(10) / 0.4, rel=1e-9)
    assert p == pytest.approx(2 * stats.t.sf(abs(stat), df=5), rel=1e-9)


def test_dm_matches_explicit_cosine_sums():
    rng = np.random.default_rng(5)
    n, h = 1234, 30  # B = 1234 // 200 = 6
    d = rng.standard_normal(n) + 0.05
    e = d - d.mean()
    lam = np.array([np.sqrt(2 / n) * (_cosine(n, j) @ e) for j in range(1, 7)])
    expected = d.mean() / np.sqrt(np.mean(lam**2) / n)
    stat, p = diebold_mariano(d, h)
    assert stat == pytest.approx(expected, rel=1e-9)
    assert p == pytest.approx(2 * stats.t.sf(abs(expected), df=6), rel=1e-9)


def test_dm_for_identical_forecasts_and_degenerate_input():
    assert diebold_mariano(np.zeros(50), 7) == (0.0, 1.0)  # identical losses: p = 1 at any length
    stat, p = diebold_mariano(np.full(400, 0.01), 1)  # a constant non-zero loss difference
    assert stat == np.inf and p == 0.0
    noise = np.random.default_rng(0).standard_normal(500)
    assert all(np.isnan(diebold_mariano(noise[:399], 1)))  # fewer than two cosine terms
    assert all(np.isfinite(diebold_mariano(noise[:400], 1)))
    assert all(np.isnan(diebold_mariano(noise[:499], 50)))  # 250 origins per term when 5h > 200
    assert all(np.isfinite(diebold_mariano(noise[:500], 50)))
    assert all(np.isnan(diebold_mariano(np.r_[noise, np.nan], 1)))
    with pytest.raises(ValueError):
        diebold_mariano(np.zeros(10), 0)


def _rejection_rate(make, h: int, n: int, reps: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([diebold_mariano(make(rng, n, h), h)[1] < 0.05 for _ in range(reps)]))


def _ma(rng, n, h):
    """Mean-zero MA(h-1): what overlapping h-step outcomes alone produce."""
    return np.convolve(rng.standard_normal(n + h - 1), np.ones(h) / np.sqrt(h), mode="valid")


def _ar1(rng, n, h, rho=0.9):
    """Mean-zero AR(1): correlation that outlasts any h - 1 lags."""
    shocks = np.sqrt(1 - rho**2) * rng.standard_normal(n)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for t in range(1, n):
        x[t] = rho * x[t - 1] + shocks[t]
    return x


@pytest.mark.parametrize("h", [1, 7, 30])
def test_dm_size_under_overlap(h):
    assert 0.02 <= _rejection_rate(_ma, h, n=600, reps=400) <= 0.08


def test_dm_size_under_persistent_differentials():
    # A Bartlett kernel with h - 1 lags rejects about 65% of the time here.
    assert 0.02 <= _rejection_rate(_ar1, 1, n=600, reps=400) <= 0.09


def _exchangeable_crps_diffs(seed: int, n: int) -> dict[int, np.ndarray]:
    """CRPS differences of two equally good forecasters on synthetic data (the null is true).

    Each forecaster's scale is the true one times ``exp(u)``, ``u`` an AR(1) with rho 0.97 and
    sd 0.2, independent between the two: persistent miscalibration, as real models have.
    """
    ds = make_synthetic_dataset(n=n + 31, seed=seed)
    rng = np.random.default_rng(10_000 + seed)
    rho, sd = 0.97, 0.2
    u = np.empty((2, n))
    u[:, 0] = sd * rng.standard_normal(2)
    shocks = sd * np.sqrt(1 - rho**2) * rng.standard_normal((2, n))
    for t in range(1, n):
        u[:, t] = rho * u[:, t - 1] + shocks[:, t]
    sigma = ds.meta["true_sigma_next"][:n]
    z = ndtri(QUANTILE_LEVELS)
    out = {}
    for h in (1, 7, 30):
        y = ds.target(h).to_numpy()[:n]
        crps = [2 * pinball_loss((sigma * np.sqrt(h) * np.exp(u[i]))[:, None] * z, y).mean(axis=1) for i in (0, 1)]
        out[h] = crps[0] - crps[1]
    return out


@pytest.mark.slow
def test_dm_size_regression():
    """Size at nominal 5% stays in [2.5%, 7.5%] in every cell of the selection study."""
    reps = 1000
    rates = {}
    for n in (600, 4000):
        for h in (1, 7, 30):
            rates["ma", n, h] = _rejection_rate(_ma, h, n=n, reps=reps, seed=1)
    rejections = {(n, h): 0 for n in (600, 4000) for h in (1, 7, 30)}
    for seed in range(reps):
        diffs = _exchangeable_crps_diffs(seed, 4000)
        for n, h in rejections:
            rejections[n, h] += diebold_mariano(diffs[h][:n], h)[1] < 0.05
    rates |= {("synthetic", n, h): r / reps for (n, h), r in rejections.items()}
    bad = {cell: rate for cell, rate in rates.items() if not 0.025 <= rate <= 0.075}
    assert not bad, f"rejection rates outside [2.5%, 7.5%]: {bad}"


def test_dm_rejects_a_clearly_worse_model_and_not_an_equal_one():
    rng = np.random.default_rng(3)
    y = 0.02 * rng.standard_normal(1000)
    ds = dataset_from_returns(y)
    origins = ds.index
    forecasts = {
        "base": normal_forecasts(origins, 0.02, mu=0.002, model="base"),
        "mirror": normal_forecasts(origins, 0.02, mu=-0.002, model="mirror"),  # same expected CRPS
        "wide": normal_forecasts(origins, 0.05, model="wide"),
    }
    sc = evaluate(forecasts, ds, baseline="base").scores.set_index("model")
    assert sc.loc["wide", "dm_stat"] > 0 and sc.loc["wide", "dm_pvalue"] < 1e-4
    assert sc.loc["wide", "crps_skill"] < 0
    assert sc.loc["mirror", "dm_pvalue"] > 0.05
    assert sc.loc["base", "dm_stat"] == 0.0 and sc.loc["base", "dm_pvalue"] == 1.0
