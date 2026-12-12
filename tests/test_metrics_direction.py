"""Directional accuracy and its inference (hit_* and always_up_hit_rate columns of evaluate)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from candle.backtest.metrics import evaluate
from candle.testing import make_synthetic_dataset

from .helpers_metrics import dataset_from_returns, normal_forecasts, uniform_forecasts

INFERENCE = ["hit_rate_se", "hit_ci_low", "hit_ci_high", "hit_pvalue", "hit_vs_up_pvalue"]


def row(frame: pd.DataFrame, model: str, h: int = 1) -> pd.Series:
    sel = frame[(frame["model"] == model) & (frame["horizon"] == h)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_direction_by_hand_on_a_small_example():
    # outcomes: up, down, up, zero (not a direction: left out), down, up
    ds = dataset_from_returns([0.02, -0.01, 0.03, 0.0, -0.02, 0.01, 0.01])
    origins = ds.index[:6]
    forecasts = {
        # prob_up = 0.5 + center: up, up, down, (up), no view, down
        "m": uniform_forecasts(origins, [0.1, 0.1, -0.1, 0.2, 0.0, -0.3], model="m"),
        "up": uniform_forecasts(origins, [0.2] * 6, model="up"),
    }
    sc = evaluate(forecasts, ds, baseline=None).scores
    m, up = row(sc, "m"), row(sc, "up")
    assert m["hit_rate"] == pytest.approx(1.5 / 5)  # hit, miss, miss, half, miss
    assert m["always_up_hit_rate"] == pytest.approx(3 / 5) == up["always_up_hit_rate"]
    assert up["hit_rate"] == pytest.approx(3 / 5)
    assert up["hit_vs_up_pvalue"] == 1.0  # identical to always-up at every origin
    assert m["up_rate"] == pytest.approx(3 / 6)  # over all origins, the zero outcome included
    assert np.isnan(m[INFERENCE].astype(float)).all()  # five origins: too few for inference
    assert np.isnan(up[INFERENCE[:-1]].astype(float)).all()


def _expected(credit: np.ndarray, up: np.ndarray, b: int) -> dict[str, float]:
    """The inference written out with explicit cosine sums (B = b terms)."""
    n = len(credit)
    t = np.arange(n)

    def se(x):
        e = x - x.mean()
        lam = [np.sqrt(2 / n) * np.cos(np.pi * j * (t + 0.5) / n) @ e for j in range(1, b + 1)]
        return np.sqrt(np.mean(np.square(lam)) / n)

    hit = credit.mean()
    s = se(credit)
    d = credit - up
    return {
        "hit_rate": hit,
        "hit_rate_se": s,
        "hit_ci_low": hit - stats.t.ppf(0.975, b) * s,
        "hit_ci_high": hit + stats.t.ppf(0.975, b) * s,
        "hit_pvalue": 2 * stats.t.sf(abs(hit - 0.5) / s, b),
        "always_up_hit_rate": up.mean(),
        "hit_vs_up_pvalue": 2 * stats.t.sf(abs(d.mean()) / se(d), b) if d.any() else 1.0,
    }


def test_direction_inference_matches_explicit_formulas():
    rng = np.random.default_rng(11)
    n = 650
    y = rng.choice([-0.01, 0.0, 0.01], size=n, p=[0.45, 0.08, 0.47])
    # calls agree with the outcome 60% of the time; one in ten origins has no view
    agree = rng.random(n) < 0.6
    center = np.where(agree, 0.1 * np.sign(y), -0.1 * np.sign(y))
    center = np.where(y == 0, 0.1, center)
    center[rng.random(n) < 0.1] = 0.0
    ds = dataset_from_returns(list(y) + [0.0])
    origins = ds.index[:n]
    forecasts = {
        "m": uniform_forecasts(origins, center, model="m"),
        "up": uniform_forecasts(origins, [0.1] * n, model="up"),
    }
    ev = evaluate(forecasts, ds, baseline=None)

    nonzero = y != 0
    up = (y[nonzero] > 0).astype(float)
    call = center[nonzero]
    credit = np.where(call == 0, 0.5, ((call > 0) == (up > 0)).astype(float))
    b = int(nonzero.sum()) // 200
    assert b == 3  # 601 origins with a non-zero outcome
    expected = _expected(credit, up, b)
    for frame in (ev.scores, ev.common_scores):
        got = row(frame, "m")
        for col, value in expected.items():
            assert got[col] == pytest.approx(value, rel=1e-9), col

    always = row(ev.scores, "up")
    assert always["hit_rate"] == pytest.approx(up.mean())
    assert always["hit_vs_up_pvalue"] == 1.0
    assert always["hit_pvalue"] == pytest.approx(_expected(up, up, b)["hit_pvalue"], rel=1e-9)


@pytest.fixture(scope="module")
def signal_ds():
    return make_synthetic_dataset(n=4000, seed=7)


def test_a_model_with_real_directional_skill(signal_ds):
    # x_signal correlates about 0.1 with the next standardized return: P(right) ~ 0.53 at h=1
    ds = signal_ds
    origins = ds.index[100:]
    horizons = (1, 7, 30)
    calls = {"skilled": "x_signal", "noise": "x_noise_1", "persistent": "px_mom_z_30d"}
    mu = {name: 0.01 * ds.features[col][origins].to_numpy() for name, col in calls.items()}
    forecasts = {name: normal_forecasts(origins, 0.035, mu=mu[name], model=name, horizons=horizons) for name in calls}
    sc = evaluate(forecasts, ds, baseline=None).scores
    skilled, noise = row(sc, "skilled"), row(sc, "noise")
    assert skilled["hit_rate"] > 0.52
    assert skilled["hit_ci_low"] > 0.5 and skilled["hit_pvalue"] < 0.01
    assert skilled["hit_vs_up_pvalue"] < 0.05
    assert noise["hit_ci_low"] < 0.5 < noise["hit_ci_high"] and noise["hit_pvalue"] > 0.05
    for h in horizons:  # the interval is a symmetric t interval around the hit rate
        r = row(sc, "skilled", h)
        assert r["hit_ci_low"] < r["hit_rate"] < r["hit_ci_high"]
        assert r["hit_rate"] - r["hit_ci_low"] == pytest.approx(r["hit_ci_high"] - r["hit_rate"])
    # Calls that persist from day to day on overlapping 30-day outcomes make the hits move
    # together: far less information than 3900 independent calls.  Independent daily calls
    # (x_noise_1) do not, however much the outcomes overlap.
    assert row(sc, "persistent", 30)["hit_rate_se"] > 2.5 * row(sc, "persistent", 1)["hit_rate_se"]
    assert row(sc, "noise", 30)["hit_rate_se"] < 1.3 * row(sc, "noise", 1)["hit_rate_se"]
