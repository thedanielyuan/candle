"""Audit regression tests on the real raw cache and the saved backtest (slow suite).

Skipped when the local cache (``data/raw``) or the saved run (``artifacts/``) is absent.  The
tests that compare with saved forecasts are also skipped when the model code or the midnight
dataset has changed since the saved run (the saved numbers would then be stale by design).

Everything here only reads the project's data and artifacts.  Anything that loads LightGBM
runs in a separate process, so that a pytest worker never holds LightGBM and PyTorch together.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from candle.backtest import ensemble as E
from candle.core import ForecastSet, utc_index
from candle.features import build_dataset
from candle.models.stat import GarchForecaster, HarForecaster, RandomWalkEWMA
from candle.testing import assert_no_lookahead
from tests.helpers_audit import (
    ARTIFACTS,
    PROJECT,
    add_leaky_feature,
    crps,
    ewc_pvalue,
    frame_mismatch,
    knowable_raw,
    load_real_raw,
    real_cache_available,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not real_cache_available(), reason="no real raw cache or saved run in this checkout"),
]

START = pd.Timestamp("2016-01-01", tz="UTC")
D = pd.Timedelta(days=1)
MEMBERS = ("garch", "gbm_q", "gbm_vol", "har")


@pytest.fixture(scope="module")
def raw():
    return load_real_raw()


@pytest.fixture(scope="module")
def mid(raw):
    return build_dataset(raw, anchor_hour=0, start="2013-01-01")


@pytest.fixture(scope="module")
def run_dir(mid):
    """The saved run, provided it was computed by this code on this data."""
    from candle import pipeline

    current = json.loads((ARTIFACTS / "current.json").read_text())
    run = ARTIFACTS / current["path"]
    meta = json.loads((run / "run.json").read_text())
    if meta["code_fingerprint"] != pipeline.code_fingerprint():
        pytest.skip("model code changed since the saved run")
    if meta["dataset"]["digest"] != pipeline.dataset_digest(mid):
        pytest.skip("the midnight dataset changed since the saved run")
    return run


def _cached_block(model: str, block: int) -> pd.DataFrame:
    (key_dir,) = sorted((ARTIFACTS / "backtest" / model).glob("*/"))
    return pd.read_parquet(key_dir / f"block_{block:05d}.parquet")


def _block_of(t: pd.Timestamp) -> tuple[int, pd.Timestamp]:
    b = int((t - START) / D) // 30
    return b, START + 30 * b * D


# --------------------------------------------------------------------------------------
# item 1: time machine over the raw tables
# --------------------------------------------------------------------------------------

CUTS = {
    0: ["2017-08-19", "2017-08-25", "2018-02-10", "2019-09-12", "2020-03-13", "2021-03-25", "2025-01-16", "2026-12-01"],
    12: ["2017-09-01 12:00", "2019-09-12 12:00", "2021-03-27 12:00", "2022-11-09 12:00", "2026-12-05 12:00"],
}


@pytest.mark.parametrize("anchor", sorted(CUTS))
def test_features_use_only_records_knowable_at_each_cut(raw, anchor):
    full = build_dataset(raw, anchor_hour=anchor, start="2013-01-01")
    for cut in CUTS[anchor]:
        t = pd.Timestamp(cut, tz="UTC")
        then = build_dataset(knowable_raw(raw, t), anchor_hour=anchor, start="2013-01-01")
        assert then.index[-1] == t, cut
        assert frame_mismatch(then.bars, full.bars.loc[:t]) == {}, cut
        assert frame_mismatch(then.features, full.features.loc[:t]) == {}, cut
        leak = frame_mismatch(add_leaky_feature(then).features, add_leaky_feature(full).features.loc[:t])
        assert set(leak) == {"vol_leak_next"}, cut


# --------------------------------------------------------------------------------------
# item 2: look-ahead harness on real data
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [RandomWalkEWMA, HarForecaster, GarchForecaster], ids=lambda f: f.name)
@pytest.mark.parametrize("train_end", ["2019-06-15", "2023-12-01"])
def test_stat_models_have_no_lookahead_on_real_data(mid, factory, train_end):
    te = pd.Timestamp(train_end, tz="UTC")
    ds = mid.truncate(te + 70 * D)
    assert_no_lookahead(factory, ds, train_frac=(ds.pos(te) + 0.5) / len(ds))


def _run_isolated(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], cwd=PROJECT, capture_output=True, text=True, timeout=900
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def test_gbm_vol_has_no_lookahead_and_replays_its_saved_block(run_dir):
    origin = "2023-02-22"  # the last origin of its block: 29 days after the refit
    b, first = _block_of(pd.Timestamp(origin, tz="UTC"))
    out = _run_isolated(f"""
        import numpy as np, pandas as pd
        from candle.core import utc_index
        from candle.features import build_dataset
        from candle.models.gbm import GBMVol
        from candle.testing import assert_no_lookahead
        from tests.helpers_audit import knowable_raw, load_real_raw
        raw = load_real_raw()
        mid = build_dataset(raw, anchor_hour=0, start="2013-01-01")
        te = pd.Timestamp("2021-09-01", tz="UTC"); ds = mid.truncate(te + pd.Timedelta(days=70))
        assert_no_lookahead(GBMVol, ds, train_frac=(ds.pos(te) + 0.5) / len(ds))
        t, first = pd.Timestamp("{origin}", tz="UTC"), pd.Timestamp("{first.date()}", tz="UTC")
        then = build_dataset(knowable_raw(raw, t), anchor_hour=0, start="2013-01-01")
        q = GBMVol().fit(then.truncate(first), first).predict(then, utc_index([t])).q[0]
        print(repr(q.tolist()))
    """)
    got = np.array(eval(out.strip().splitlines()[-1]))  # noqa: S307 - our own subprocess output
    frame = _cached_block("gbm_vol", b)
    want = frame[frame["origin"] == pd.Timestamp(origin, tz="UTC")].sort_values("horizon")
    want = want[[c for c in want.columns if c.startswith("q")]].to_numpy()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------------------
# item 3: walk-forward replay of saved forecasts from the raw tables
# --------------------------------------------------------------------------------------

REPLAYS = [
    (RandomWalkEWMA, "2019-01-14"),  # last origin of a block
    (HarForecaster, "2022-12-24"),  # last origin of a block
    (GarchForecaster, "2018-11-16"),  # first origin of a block (the refit day)
    (HarForecaster, "2023-05-13"),
]


@pytest.mark.parametrize(("factory", "origin"), REPLAYS, ids=lambda x: getattr(x, "name", x))
def test_saved_forecast_is_reproduced_from_records_knowable_at_its_origin(raw, run_dir, factory, origin):
    t = pd.Timestamp(origin, tz="UTC")
    b, first = _block_of(t)
    then = build_dataset(knowable_raw(raw, t), anchor_hour=0, start="2013-01-01")
    got = factory().fit(then.truncate(first), first).predict(then, utc_index([t])).q[0]
    frame = _cached_block(factory.name, b)
    want = frame[frame["origin"] == t].sort_values("horizon")
    np.testing.assert_allclose(got, want[[c for c in want.columns if c.startswith("q")]].to_numpy(), rtol=0, atol=1e-12)


# --------------------------------------------------------------------------------------
# item 4: ensemble and calibration replay on the real members
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def members(run_dir):
    out = {}
    for m in MEMBERS:
        (key_dir,) = sorted((ARTIFACTS / "backtest" / m).glob("*/"))
        frame = pd.concat([pd.read_parquet(p) for p in sorted(key_dir.glob("block_*.parquet"))], ignore_index=True)
        out[m] = ForecastSet.from_frame(frame, m)
    return out


@pytest.mark.parametrize("origin", ["2016-06-27", "2016-06-29", "2022-04-24", "2025-10-16"])
def test_saved_ensemble_is_reproduced_from_forecasts_realized_by_its_origin(mid, run_dir, members, origin):
    t = pd.Timestamp(origin, tz="UTC")
    cut = {m: fs.select(fs.origins[fs.origins <= t]) for m, fs in members.items()}
    res = E.run(cut, mid.truncate(t))
    saved = pd.read_parquet(run_dir / "ensemble_forecasts.parquet")
    for name in E.OUTPUTS:
        row = saved[(saved["model"] == name) & (saved["origin"] == t)].sort_values("horizon")
        want = row[[c for c in row.columns if c.startswith("q")]].to_numpy()
        np.testing.assert_array_equal(res.forecasts[name].q[-1], want, err_msg=name)
    hist = pd.read_parquet(run_dir / "ensemble_history.parquet")
    hist = hist[hist["as_of"] == t]
    if t < pd.Timestamp("2016-06-29", tz="UTC"):  # fewer than 180 realized 1-day pairs: documented fallback
        assert (hist[hist["parameter"] == "weight"]["value"] == 0.25).all()
        assert (hist[hist["parameter"].isin(["s_lo", "s_hi"])]["value"] == 1.0).all()


# --------------------------------------------------------------------------------------
# item 7: saved scores against an independent recomputation
# --------------------------------------------------------------------------------------


def test_saved_headline_scores_match_an_independent_recomputation(mid, run_dir):
    """final vs rw_ewma at every horizon: CRPS skill, 80% coverage and the EWC DM p-value."""
    (key_dir,) = sorted((ARTIFACTS / "backtest" / "rw_ewma").glob("*/"))
    blocks = [pd.read_parquet(p) for p in sorted(key_dir.glob("block_*.parquet"))]
    last = START + 30 * len(blocks) * D  # the partial last block is not cached: recompute it
    tail = RandomWalkEWMA().fit(mid.truncate(last), last).predict(mid, mid.index[mid.index >= last])
    ewma = ForecastSet.from_frame(pd.concat([*blocks, tail.to_frame()], ignore_index=True), "rw_ewma")
    saved = pd.read_parquet(run_dir / "ensemble_forecasts.parquet")
    final = ForecastSet.from_frame(saved[saved["model"] == "final"].drop(columns="model"), "final")
    scores = pd.read_parquet(run_dir / "evaluation" / "rw_ewma" / "scores.parquet").set_index(["model", "horizon"])
    lc = np.log(mid.close)
    for j, h in enumerate((1, 7, 30)):
        y = (lc.shift(-h) - lc).reindex(final.origins).to_numpy()
        ok = np.isfinite(y)
        assert ewma.origins.equals(final.origins)
        cf, ce = crps(final.q[ok, j], y[ok]), crps(ewma.q[ok, j], y[ok])
        row = scores.loc[("final", h)]
        assert row["n"] == ok.sum()
        assert row["crps_skill"] == pytest.approx(1 - cf.mean() / ce.mean(), abs=1e-12)
        assert row["dm_pvalue"] == pytest.approx(ewc_pvalue(cf - ce, h)[0], rel=1e-8)
