"""Audit regression tests that need no local data (default suite).

They pin down the properties the independent audit established on synthetic inputs:

* the leak detectors work: a forecaster that peeks one bar ahead fails the look-ahead harness,
  and a feature built from the next bar is flagged by a time machine over the raw tables, which
  is also what clean features pass;
* the scores the tool reports agree with a short independent re-implementation (CRPS, coverage,
  skill, the EWC Diebold-Mariano p-value);
* the ledger keeps one record per origin and scores a horizon only once the hourly bar that closes
  at its target time exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.backtest.metrics import diebold_mariano, evaluate
from candle.core import QUANTILE_LEVELS
from candle.features import build_dataset
from candle.ledger import Ledger, make_record, score
from candle.models.stat import RandomWalkEWMA, RandomWalkHistorical
from candle.testing import assert_no_lookahead
from tests.helpers_audit import (
    LeakyEWMA,
    add_leaky_feature,
    coverage,
    crps,
    ewc_pvalue,
    frame_mismatch,
    knowable_raw,
)
from tests.helpers_features import make_raw_tables

H = pd.Timedelta(hours=1)


# --------------------------------------------------------------------------------------
# leak detectors (positive controls)
# --------------------------------------------------------------------------------------


def test_planted_model_leak_fails_the_lookahead_harness(synth_ds_small):
    with pytest.raises(AssertionError, match="LOOK-AHEAD"):
        assert_no_lookahead(LeakyEWMA, synth_ds_small)


def test_the_same_model_without_the_leak_passes(synth_ds_small):
    assert_no_lookahead(RandomWalkEWMA, synth_ds_small)


@pytest.fixture(scope="module")
def synth_raw():
    return make_raw_tables()


@pytest.mark.parametrize("cut", ["2019-06-01", "2020-02-12", "2020-08-17", "2020-12-31"])
def test_time_machine_clears_real_features_and_flags_a_planted_one(synth_raw, cut):
    t = pd.Timestamp(cut, tz="UTC")
    full = build_dataset(synth_raw, anchor_hour=0)
    then = build_dataset(knowable_raw(synth_raw, t), anchor_hour=0)
    assert then.index[-1] == t
    assert frame_mismatch(then.bars, full.bars.loc[:t]) == {}
    assert frame_mismatch(then.features, full.features.loc[:t]) == {}
    leaky = frame_mismatch(add_leaky_feature(then).features, add_leaky_feature(full).features.loc[:t])
    assert set(leaky) == {"vol_leak_next"}


# --------------------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------------------


def test_reported_scores_match_an_independent_recomputation(synth_ds):
    te = synth_ds.index[900]
    origins = synth_ds.index[901:]
    fs = {
        f.name: f.fit(synth_ds, te).predict(synth_ds, origins)
        for f in (RandomWalkEWMA(), RandomWalkHistorical())
    }
    ev = evaluate(fs, synth_ds, baseline="rw_ewma").scores.set_index(["model", "horizon"])
    lc = np.log(synth_ds.close)
    for j, h in enumerate((1, 7, 30)):
        y = (lc.shift(-h) - lc).reindex(origins).to_numpy()
        ok = np.isfinite(y)
        c = {m: crps(f.q[ok, j], y[ok]) for m, f in fs.items()}
        row = ev.loc[("rw_hist", h)]
        assert row["n"] == ok.sum()
        assert row["crps"] == pytest.approx(c["rw_hist"].mean(), rel=1e-12)
        assert row["coverage_80"] == pytest.approx(coverage(fs["rw_hist"].q[ok, j], y[ok], 0.8).mean(), abs=1e-15)
        assert row["crps_skill"] == pytest.approx(1 - c["rw_hist"].mean() / c["rw_ewma"].mean(), rel=1e-10)
        d = c["rw_hist"] - c["rw_ewma"]
        assert row["dm_pvalue"] == pytest.approx(ewc_pvalue(d, h)[0], rel=1e-8, abs=1e-14)
        assert diebold_mariano(d, h)[1] == pytest.approx(ewc_pvalue(d, h)[0], rel=1e-8, abs=1e-14)


# --------------------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------------------


def _record(origin: pd.Timestamp, price: float = 50_000.0) -> dict:
    q = np.interp(QUANTILE_LEVELS, [0.0, 0.5, 1.0], [-0.2, 0.0, 0.2])
    return make_record(
        issued_at=origin + pd.Timedelta(minutes=20),
        origin=origin,
        origin_price=price,
        anchor_hour=origin.hour,
        quantiles={1: q, 7: 2 * q, 30: 4 * q},
        prob_up={1: 0.5, 7: 0.5, 30: 0.5},
        tool_version="audit",
        model_versions={"final": "1"},
        ensemble_as_of=origin.floor("D"),
        weights={1: {"a": 1.0}, 7: {"a": 1.0}, 30: {"a": 1.0}},
    )


def test_ledger_keeps_one_record_per_origin(tmp_path):
    origin = pd.Timestamp("2026-12-11 03:00", tz="UTC")
    ledger = Ledger(tmp_path / "ledger.jsonl")
    assert ledger.append(_record(origin)) is True
    assert ledger.append(_record(origin)) is False
    assert ledger.append(_record(origin, price=1.0)) is False
    assert ledger.append(_record(origin + H)) is True
    assert len(ledger.read()) == 2


def test_ledger_scores_a_horizon_only_once_its_target_bar_has_closed():
    origin = pd.Timestamp("2026-12-11 03:00", tz="UTC")
    rec = _record(origin)
    target = origin + pd.Timedelta(days=1)
    opens = pd.date_range(origin - 48 * H, target + 3 * H, freq="h")
    hourly = pd.DataFrame({"close": np.linspace(50_000, 51_000, len(opens))}, index=opens)

    def status(last_open):
        out = score([rec], hourly.loc[:last_open])
        return out[out["days"] == 1].iloc[0]

    assert status(target - 2 * H)["status"] == "pending"  # the bar closing at the target is not in yet
    row = status(target - H)  # the bar opened at target - 1h closes at the target
    assert row["status"] == "matured"
    assert row["realized"] == hourly.loc[target - H, "close"]
    gap = hourly.drop(index=[target - H])
    assert score([rec], gap).query("days == 1").iloc[0]["status"] == "missing"
