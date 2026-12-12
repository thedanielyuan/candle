"""Metrics on tiny hand-computed cases (candle.backtest.metrics)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from candle.backtest.metrics import Evaluation, evaluate
from candle.core import ForecastSet

from .helpers_metrics import dataset_from_returns, uniform_forecasts

# Six scored origins.  The forecast at origin i is uniform on [m_i - 0.5, m_i + 0.5]; the
# realized one-bar return is y_i.  Row 6 has an outcome but no usable forecast (NaN slice), and
# row 7 (the last row) has a forecast but no realized outcome.
M = [0.10, -0.20, 0.00, 0.30, -0.10, 0.05]
Y = [0.20, 0.27, -0.28, 0.45, -0.42, -0.05]  # no outcome sits on an interval bound


@pytest.fixture(scope="module")
def tiny():
    ds = dataset_from_returns(Y + [0.01])  # 8 rows; target(1) is realized on rows 0..6
    origins = ds.index  # 8 origins
    centers = M + [0.0, 0.0]
    model = uniform_forecasts(origins, centers, model="m")
    q = model.q.copy()
    q[6] = np.nan  # no forecast at row 6
    model = ForecastSet("m", origins, q, model.horizons)
    base = uniform_forecasts(origins, [0.0] * 8, model="zero")
    return ds, {"m": model, "zero": base}


def row(frame: pd.DataFrame, model: str, h: int = 1) -> pd.Series:
    sel = frame[(frame["model"] == model) & (frame["horizon"] == h)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_counts_exclude_unrealized_outcomes_and_missing_forecasts(tiny):
    ds, fc = tiny
    ev = evaluate(fc, ds, baseline="zero")
    assert isinstance(ev, Evaluation)
    r = row(ev.scores, "m")
    assert r["n"] == 6 and r["n_eff"] == pytest.approx(6.0)
    assert row(ev.scores, "zero")["n"] == 7  # rows 0..6; row 7 is unrealized


def test_coverage_and_width_by_hand(tiny):
    ds, fc = tiny
    r = row(evaluate(fc, ds, baseline="zero").scores, "m")
    # 80% interval [m-0.4, m+0.4]: only origin 1 (y=0.27 > 0.2) falls outside
    assert r["coverage_80"] == pytest.approx(5 / 6)
    # 50% interval [m-0.25, m+0.25]: origins 1, 2 and 4 fall outside
    assert r["coverage_50"] == pytest.approx(3 / 6)
    # 90% [m-0.45, m+0.45]: origin 1 (0.27 > 0.25) outside; 95% [m-0.475, m+0.475]: all inside
    assert r["coverage_90"] == pytest.approx(5 / 6)
    assert r["coverage_95"] == pytest.approx(1.0)
    for cov, width in ((50, 0.5), (80, 0.8), (90, 0.9), (95, 0.95)):
        assert r[f"width_{cov}"] == pytest.approx(width, abs=1e-12)


def test_hit_rate_brier_and_up_rate_by_hand(tiny):
    ds, fc = tiny
    r = row(evaluate(fc, ds, baseline="zero").scores, "m")
    # prob_up = 0.5 + m = [0.6, 0.3, 0.5, 0.8, 0.4, 0.55]; realized up = [1, 1, 0, 1, 0, 0]
    # calls: hit, miss, tie (half credit), hit, hit, miss
    assert r["hit_rate"] == pytest.approx(3.5 / 6)
    assert r["always_up_hit_rate"] == pytest.approx(0.5)
    # six origins are far too few for overlap-robust inference (it needs 400)
    inference = ["hit_rate_se", "hit_ci_low", "hit_ci_high", "hit_pvalue", "hit_vs_up_pvalue"]
    assert np.isnan(r[inference].astype(float)).all()
    assert r["up_rate"] == pytest.approx(0.5)
    brier = np.mean((np.array([0.6, 0.3, 0.5, 0.8, 0.4, 0.55]) - np.array([1, 1, 0, 1, 0, 0])) ** 2)
    assert brier == pytest.approx(0.23375)
    assert r["brier"] == pytest.approx(brier, abs=1e-9)
    assert r["brier_ref"] == pytest.approx(0.25)


def test_mae_skill_by_hand(tiny):
    ds, fc = tiny
    r = row(evaluate(fc, ds, baseline="zero").scores, "m")
    assert r["mae_median"] == pytest.approx(1.42 / 6)
    assert r["mae_zero"] == pytest.approx(1.67 / 6)
    assert r["mae_skill"] == pytest.approx(1 - 1.42 / 1.67)


def test_pit_ks_and_calibration_by_hand(tiny):
    ds, fc = tiny
    ev = evaluate(fc, ds, baseline="zero")
    # PIT = y - m + 0.5 = [0.6, 0.97, 0.22, 0.65, 0.18, 0.4]; the KS distance is 5/6 - 0.65
    assert row(ev.scores, "m")["pit_ks"] == pytest.approx(5 / 6 - 0.65, abs=1e-9)
    cal = ev.calibration[(ev.calibration["model"] == "m") & (ev.calibration["horizon"] == 1)]
    assert len(cal) == 19
    observed = cal.set_index("level")["observed"]
    assert observed[0.1] == pytest.approx(0.0)
    assert observed[0.5] == pytest.approx(3 / 6)
    assert observed[0.9] == pytest.approx(5 / 6)
    hist = ev.pit_hist[(ev.pit_hist["model"] == "m") & (ev.pit_hist["horizon"] == 1)]
    assert len(hist) == 20 and hist["share"].sum() == pytest.approx(1.0)
    # PIT 0.18 and 0.22 land in bins [0.15, 0.2) and [0.2, 0.25); nothing lands below 0.15
    shares = hist.set_index("bin")["share"]
    assert shares[3] == pytest.approx(1 / 6) and shares[4] == pytest.approx(1 / 6)
    assert shares[:3].sum() == 0.0


def test_crps_matches_closed_form_for_uniform_forecasts(tiny):
    ds, fc = tiny
    r = row(evaluate(fc, ds, baseline="zero").scores, "m")

    def crps_uniform(m, y):  # CRPS of U(m-0.5, m+0.5); every y here lies inside the support
        a, b = m - 0.5, m + 0.5
        return ((y - a) ** 2 + (b - y) ** 2) / 2.0 - 1.0 / 6.0

    exact = np.mean([crps_uniform(m, y) for m, y in zip(M, Y)])
    assert r["crps"] == pytest.approx(exact, abs=2e-3)  # the 199-level grid approximates the integral
    assert r["pinball"] == pytest.approx(r["crps"] / 2)


def test_crps_skill_uses_origins_shared_with_the_baseline(tiny):
    ds, fc = tiny
    ev = evaluate(fc, ds, baseline="zero")
    r, b = row(ev.scores, "m"), row(ev.scores, "zero")
    assert r["n_skill"] == 6 and b["n_skill"] == 7
    # baseline CRPS on the six origins the model also covers
    from candle.core import pinball_loss

    zero_q = fc["zero"].hslice(1)[:6]
    base = 2 * pinball_loss(zero_q, np.array(Y)).mean()
    assert r["crps_skill"] == pytest.approx(1 - r["crps"] / base)
    # the baseline against itself
    assert b["crps_skill"] == 0.0 and b["dm_stat"] == 0.0 and b["dm_pvalue"] == 1.0


def test_start_and_end_restrict_the_scored_origins(tiny):
    ds, fc = tiny
    ev = evaluate(fc, ds, baseline="zero", start=ds.index[1], end=ds.index[3])
    r = row(ev.scores, "m")
    assert r["n"] == 3
    assert r["coverage_80"] == pytest.approx(2 / 3)  # origins 1 (out), 2, 3


def test_baseline_must_exist_unless_disabled(tiny):
    ds, fc = tiny
    with pytest.raises(KeyError, match="rw_ewma"):
        evaluate(fc, ds)
    ev = evaluate(fc, ds, baseline=None)
    assert ev.scores["crps_skill"].isna().all() and ev.scores["dm_stat"].isna().all()


def test_origins_outside_the_dataset_are_rejected(tiny):
    ds, fc = tiny
    shifted = ForecastSet("m", ds.index + pd.Timedelta(hours=8), fc["m"].q, fc["m"].horizons)
    with pytest.raises(ValueError, match="not rows of the dataset"):
        evaluate({"m": shifted}, ds, baseline=None)


def test_to_dict_is_json_serialisable(tiny):
    ds, fc = tiny
    ev = evaluate(fc, ds, baseline="zero")
    d = ev.to_dict()
    text = json.dumps(d, allow_nan=False)
    back = json.loads(text)
    assert set(back) >= {"baseline", "scores", "common_scores", "by_year", "calibration", "pit_hist", "rolling"}
    assert back["baseline"] == "zero"
    assert {r["model"] for r in back["scores"]} == {"m", "zero"}
    assert back["scores"][0]["n"] == 6 and isinstance(back["scores"][0]["crps"], float)
    assert "rolling" not in ev.to_dict(rolling=False)


def test_to_dict_handles_nan_and_timestamps(synth_ds):
    from candle.testing import NaiveForecaster

    origins = synth_ds.index[300:600]
    fs = NaiveForecaster().fit(synth_ds, origins[0]).predict(synth_ds, origins)
    dead = ForecastSet.nan("dead", origins)  # a model with no forecasts: NaN scores
    d = evaluate({"rw_ewma": fs, "dead": dead}, synth_ds).to_dict()
    text = json.dumps(d, allow_nan=False)  # NaN would raise here
    assert json.loads(text)["rolling"][0]["date"].startswith(str(origins[179].date()))
    assert d["scores"][0]["hit_rate"] == 0.5  # a zero-median forecast has no directional view
    assert d["scores"][1]["model"] == "dead" and d["scores"][1]["n"] == 0 and d["scores"][1]["crps"] is None
