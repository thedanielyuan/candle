"""Metrics on the synthetic dataset with NaiveForecaster variants of known quality."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.backtest.metrics import CORE_COLUMNS, SCORE_COLUMNS, evaluate
from candle.core import HORIZONS, ForecastSet
from candle.testing import NaiveForecaster


@pytest.fixture(scope="module")
def naive_forecasts(synth_ds):
    origins = synth_ds.index[200:]
    out = {}
    for name, mult in (("rw_ewma", 1.0), ("narrow", 0.6), ("wide", 1.6)):
        out[name] = NaiveForecaster(name, vol_mult=mult).fit(synth_ds, origins[0]).predict(synth_ds, origins)
    return out


@pytest.fixture(scope="module")
def naive_eval(synth_ds, naive_forecasts):
    return evaluate(naive_forecasts, synth_ds)


def _scores(ev, h):
    return ev.scores[ev.scores["horizon"] == h].set_index("model")


def test_score_table_layout(naive_eval):
    sc = naive_eval.scores
    assert list(sc.columns) == ["model", "horizon", *SCORE_COLUMNS]
    assert len(sc) == 3 * len(HORIZONS)
    assert sc["n"].dtype == np.int64 and sc["horizon"].dtype == np.int64


@pytest.mark.parametrize("h", HORIZONS)
def test_correct_scale_beats_mis_scaled_forecasts(naive_eval, synth_ds, h):
    sc = _scores(naive_eval, h)
    assert sc.loc["rw_ewma", "crps"] < sc.loc["narrow", "crps"]
    assert sc.loc["rw_ewma", "crps"] < sc.loc["wide", "crps"]
    assert sc.loc["narrow", "crps_skill"] < 0 and sc.loc["wide", "crps_skill"] < 0
    # only realized outcomes are scored: the last h origins have no outcome yet
    assert sc.loc["rw_ewma", "n"] == len(synth_ds) - 200 - h
    assert sc.loc["rw_ewma", "n_eff"] == pytest.approx(sc.loc["rw_ewma", "n"] / h)


@pytest.mark.parametrize("h", HORIZONS)
def test_narrow_under_covers_and_wide_over_covers(naive_eval, h):
    sc = _scores(naive_eval, h)
    for cov in (50, 80, 90, 95):
        col = f"coverage_{cov}"
        assert sc.loc["narrow", col] < sc.loc["rw_ewma", col] < sc.loc["wide", col]
        assert sc.loc["narrow", f"width_{cov}"] == pytest.approx(0.6 / 1.6 * sc.loc["wide", f"width_{cov}"])
    assert sc.loc["narrow", "coverage_80"] < 0.70 and sc.loc["wide", "coverage_80"] > 0.90
    assert 0.70 < sc.loc["rw_ewma", "coverage_80"] < 0.90
    assert sc.loc["rw_ewma", "pit_ks"] < sc.loc["narrow", "pit_ks"]


def test_pit_histograms_are_u_shaped_and_hump_shaped(naive_eval):
    ph = naive_eval.pit_hist[naive_eval.pit_hist["horizon"] == 1]
    share = {m: g.set_index("bin")["share"] for m, g in ph.groupby("model")}
    outer = lambda s: s[[0, 1, 18, 19]].sum()  # noqa: E731
    middle = lambda s: s[[8, 9, 10, 11]].sum()  # noqa: E731
    assert outer(share["narrow"]) > 0.30 and middle(share["narrow"]) < 0.17  # uniform: 0.2 each
    assert outer(share["wide"]) < 0.08 and middle(share["wide"]) > 0.26
    assert 0.14 < outer(share["rw_ewma"]) < 0.26 and 0.14 < middle(share["rw_ewma"]) < 0.26


def test_calibration_curve(naive_eval):
    cal = naive_eval.calibration
    assert len(cal) == 3 * len(HORIZONS) * 19
    narrow = cal[(cal["model"] == "narrow") & (cal["horizon"] == 1)].set_index("level")["observed"]
    wide = cal[(cal["model"] == "wide") & (cal["horizon"] == 1)].set_index("level")["observed"]
    # too-narrow forecasts: too many outcomes below low quantiles, too few below high ones
    assert narrow[0.05] > 0.1 and narrow[0.95] < 0.9
    assert wide[0.05] < 0.03 and wide[0.95] > 0.97
    assert (np.diff(narrow.to_numpy()) >= 0).all()


def test_common_scores_compare_like_with_like(synth_ds, naive_forecasts):
    fc = dict(naive_forecasts)
    narrow = fc["narrow"]
    q = narrow.q.copy()
    q[300:400] = np.nan  # a model that failed on a few blocks
    fc["narrow"] = ForecastSet("narrow", narrow.origins, q, narrow.horizons)
    fc["dead"] = ForecastSet.nan("dead", narrow.origins)  # a model with no forecasts at all
    ev = evaluate(fc, synth_ds)
    for h in HORIZONS:
        full = _scores(ev, h)
        common = ev.common_scores[ev.common_scores["horizon"] == h].set_index("model")
        expected = full.loc["rw_ewma", "n"] - 100
        assert full.loc["narrow", "n"] == expected and full.loc["wide", "n"] == expected + 100
        assert (common.loc[["rw_ewma", "narrow", "wide"], "n"] == expected).all()
        assert common.loc["dead", "n"] == 0 and np.isnan(common.loc["dead", "crps"])
        assert full.loc["dead", "n"] == 0
    # the common scores of a model equal its own scores on the common origins only
    kept = narrow.origins.delete(np.arange(300, 400))
    alone = evaluate({"rw_ewma": fc["rw_ewma"].select(kept)}, synth_ds).scores.set_index(["model", "horizon"])
    common = ev.common_scores.set_index(["model", "horizon"])
    for col in ("n", "crps", "coverage_80", "pit_ks", "brier"):
        np.testing.assert_allclose(common.loc["rw_ewma", col], alone.loc["rw_ewma", col], rtol=1e-12)


def test_by_year_partitions_the_scored_origins(naive_eval):
    by = naive_eval.by_year
    assert list(by.columns) == ["model", "horizon", "year", *CORE_COLUMNS]
    totals = by.groupby(["model", "horizon"])["n"].sum()
    sc = naive_eval.scores.set_index(["model", "horizon"])["n"]
    pd.testing.assert_series_equal(totals.sort_index(), sc.sort_index(), check_names=False)
    assert set(by["year"]) == {2019, 2020, 2021, 2022, 2023, 2024, 2025}


def test_rolling_coverage_and_skill(naive_eval):
    roll = naive_eval.rolling
    assert list(roll.columns) == ["model", "horizon", "date", "coverage_80", "crps_skill"]
    base = roll[(roll["model"] == "rw_ewma") & (roll["horizon"] == 1)]
    assert (base["crps_skill"] == 0.0).all()
    assert base["coverage_80"].between(0, 1).all()
    first = base["date"].iloc[0]
    scored_first = pd.Timestamp("2019-01-01", tz="UTC") + pd.Timedelta(days=200)
    assert first == scored_first + pd.Timedelta(days=179)  # first full 180-origin window
    wide = roll[(roll["model"] == "wide") & (roll["horizon"] == 1)]
    assert (wide["crps_skill"].dropna() < 0.05).mean() > 0.95
