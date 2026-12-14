"""Historical pipeline reproduction on a synthetic cache, from training to each report.

Runs the real engine (worker processes), ensemble, metrics, ledger and report on a reduced
forecaster set and a short history.  Marked slow: it starts worker pools several times.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from candle import pipeline
from candle.config import Settings
from candle.backtest.ensemble import EnsembleConfig
from candle.core import HORIZONS, ForecastSet, level_index
from candle.ledger import Ledger
from candle.report import fmt, validate_report_data

from .helpers_pipeline import FAST_MODELS, SYNTH_NOW, write_raw_cache

pytestmark = pytest.mark.slow

NOW = pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(minutes=10)


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    home = tmp_path_factory.mktemp("candle_home")
    write_raw_cache(home)
    return home


@pytest.fixture(scope="module")
def settings(home):
    return Settings(home=home, backtest_start="2019-09-01")


@pytest.fixture(scope="module")
def first_backtest(settings):
    opts = pipeline.BacktestOptions(models=FAST_MODELS, n_jobs=2, tsfm=False)
    return pipeline.archived_backtest(settings, opts, now=NOW)


def test_backtest_writes_a_complete_published_run(settings, first_backtest):
    bt = first_backtest
    run_dir = settings.artifacts_dir / "runs" / bt.run_id
    for name in ("run.json", "failures.json", "closes.parquet", "ensemble_forecasts.parquet",
                 "ensemble_history.parquet", "ensemble_state.json"):
        assert (run_dir / name).is_file(), name
    # the synthetic history ends in 2021, before Chronos' training cutoff: no post-cutoff evaluations
    assert sorted(p.name for p in (run_dir / "evaluation").iterdir()) == ["rw_ewma", "rw_hist"]
    for ev in ("rw_ewma", "rw_hist"):
        for table in ("scores", "common_scores", "by_year", "calibration", "pit_hist", "rolling"):
            assert (run_dir / "evaluation" / ev / f"{table}.parquet").is_file(), (ev, table)
    pointer = json.loads((settings.artifacts_dir / "current.json").read_text())
    assert pointer["run_id"] == bt.run_id
    assert not list((settings.artifacts_dir / "runs").glob(".*partial*"))

    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["config"]["models"] == list(FAST_MODELS)
    assert meta["config"]["members"] == ["garch", "har"]
    assert meta["code_fingerprint"] == pipeline.code_fingerprint()
    assert set(meta["timings"]) >= {"load_data", "dataset", "walk_forward", "ensemble", "evaluate", "save"}
    assert meta["versions"]["candle"] and meta["versions"]["python"]
    assert meta["forecaster_versions"] == {m: "1" for m in FAST_MODELS}
    assert meta["failures"]["count"] == 0
    assert meta["ensemble_config"] == json.loads(json.dumps(EnsembleConfig().to_dict()))
    assert meta["cache_pruned"] == {"folders": 0, "bytes": 0}  # a first run has nothing stale

    # the median against no change, on every origin final is scored on
    test = meta["median_vs_no_change"]
    final_scores = bt.saved.evaluations["rw_ewma"]["scores"].set_index(["model", "horizon"])
    for h in HORIZONS:
        row = final_scores.loc[("final", h)]
        assert test[str(h)]["n"] == row["n"]
        assert test[str(h)]["median_mae"] == pytest.approx(row["mae_median"], rel=1e-12)
        assert test[str(h)]["no_change_mae"] == pytest.approx(row["mae_zero"], rel=1e-12)
        assert test[str(h)]["p_value"] is None or 0.0 <= test[str(h)]["p_value"] <= 1.0

    scores = bt.saved.evaluations["rw_ewma"]["scores"]
    assert set(scores["model"]) == {*FAST_MODELS, "ens_equal", "ens_weighted", "final"}
    final = bt.saved.ensemble_forecast("final")
    assert isinstance(final, ForecastSet) and final.origins[0] == pd.Timestamp("2019-09-01", tz="UTC")
    assert bt.saved.state.as_of == bt.ds.index[-1]


def test_the_saved_state_is_the_ensemble_walk_state_at_the_last_origin(first_backtest):
    bt = first_backtest
    hist = bt.saved.history()
    last = hist[hist["as_of"] == hist["as_of"].max()]
    for h in HORIZONS:
        w = last[(last["horizon"] == h) & (last["parameter"] == "weight")].set_index("member")["value"]
        for m, weight in bt.saved.state.by_horizon[h].weights.items():
            assert weight == pytest.approx(w[m], abs=1e-12)


class Collect(pipeline.Reporter):
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


def _plant_stale_cache(settings):
    """A key folder of an older fingerprint next to each model's current one, plus one without a manifest."""
    cache = settings.artifacts_dir / "backtest"
    stale = []
    key = pipeline.code_fingerprint()
    for model in ("garch", "rw_hist"):
        (current,) = [d for d in (cache / model).iterdir()
                      if (d / "manifest.json").is_file() and json.loads((d / "manifest.json").read_text())["data_key"] == key]
        old = cache / model / "0123456789abcdef"
        old.mkdir(exist_ok=True)
        manifest = {**json.loads((current / "manifest.json").read_text()), "data_key": "0" * 64}
        (old / "manifest.json").write_text(json.dumps(manifest))
        (old / "block_00000.parquet").write_bytes(b"x" * 2_000_000)
        stale.append(old)
    orphan = cache / "garch" / "fedcba9876543210"
    orphan.mkdir(exist_ok=True)
    (orphan / "block_00000.parquet").write_bytes(b"x")
    return stale, orphan


def test_stale_cache_is_kept_when_the_new_run_is_not_published(settings, first_backtest, monkeypatch):
    stale, orphan = _plant_stale_cache(settings)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "_save_run", fail)
    with pytest.raises(OSError, match="disk full"):
        pipeline.archived_backtest(settings, pipeline.BacktestOptions(models=FAST_MODELS, n_jobs=2, tsfm=False), now=NOW)
    assert all((d / "manifest.json").is_file() for d in stale) and orphan.is_dir()


def test_a_second_backtest_recomputes_no_completed_block(settings, first_backtest):
    cache = settings.artifacts_dir / "backtest"
    stale = [d for m in ("garch", "rw_hist") for d in (cache / m).iterdir() if d.name == "0123456789abcdef"]
    if not stale:  # this test also runs on its own
        stale, _ = _plant_stale_cache(settings)
    opts = pipeline.BacktestOptions(models=FAST_MODELS, n_jobs=2, tsfm=False)
    reporter = Collect()
    again = pipeline.archived_backtest(settings, opts, now=NOW, reporter=reporter)
    # once published, the stale folders are gone, and only they: the current ones and the
    # folder without a manifest stay
    assert not any(d.exists() for d in stale)
    assert (cache / "garch" / "fedcba9876543210").is_dir()
    assert all(len([d for d in (cache / m).iterdir() if (d / "manifest.json").is_file()]) == 1 for m in FAST_MODELS)
    pruned = json.loads((again.saved.path / "run.json").read_text())["cache_pruned"]
    assert pruned["folders"] == 2 and pruned["bytes"] > 4_000_000
    assert [m for m in reporter.messages if m.startswith("Removed 2 stale block-cache folders (4.0 MB)")]
    n_origins = int((first_backtest.ds.index >= pd.Timestamp("2019-09-01", tz="UTC")).sum())
    partial = 1 if n_origins % settings.refit_every else 0
    timings = again.walk.timings
    assert (timings["computed"] == partial).all(), timings
    assert (timings["cached"] == timings["blocks"] - partial).all()
    np.testing.assert_array_equal(
        again.saved.ensemble_forecast("final").q, first_backtest.saved.ensemble_forecast("final").q
    )


@pytest.fixture(scope="module")
def first_forecast(settings, first_backtest):
    return pipeline.archived_forecast(settings, pipeline.ForecastOptions(update=False, n_jobs=2, tsfm=False), now=NOW)


def test_forecast_reuses_an_up_to_date_backtest_and_issues_a_live_forecast(settings, first_forecast):
    fc = first_forecast
    assert fc.backtest_reused and fc.walk is None  # nothing recomputed
    live = json.loads((settings.artifacts_dir / "live" / "forecast.json").read_text())
    assert live["origin"] == "2021-01-01T03:00:00Z" and live["anchor_hour"] == 3
    assert live["midnight_origin"] == "2021-01-01T00:00:00Z"
    assert set(live["models"]) == {*FAST_MODELS, "ens_equal", "ens_weighted", "final"}
    final = live["models"]["final"]["horizons"]
    for h in HORIZONS:
        q = np.array(final[str(h)]["quantiles"])
        assert q.shape == (199,) and (np.diff(q) >= 0).all()
    assert set(live["weights"]["1"]) == {"garch", "har"}
    assert sum(live["weights"]["1"].values()) == pytest.approx(1.0)


def test_forecast_prices_are_the_live_close_times_exp_quantiles(settings, first_forecast):
    s = first_forecast.summary
    live = json.loads((settings.artifacts_dir / "live" / "forecast.json").read_text())
    q = np.array(live["models"]["final"]["horizons"]["7"]["quantiles"])
    row = next(r for r in s["horizons"] if r["days"] == 7)
    for key, level in (("median", 0.5), ("lo_80", 0.1), ("hi_80", 0.9), ("lo_95", 0.025), ("hi_95", 0.975)):
        assert row[key] == pytest.approx(live["origin_price"] * np.exp(q[level_index(level)]))
    assert row["target_time"] == "2021-01-08T03:00:00Z"


def test_the_json_summary_has_the_documented_shape(first_forecast):
    s = json.loads(json.dumps(first_forecast.summary))
    assert set(s) == {"issued_at", "origin", "origin_price", "spot", "model", "horizons", "track_record",
                      "backtest", "failures", "report", "site", "ledger"}
    assert [r["days"] for r in s["horizons"]] == list(HORIZONS)
    for r in s["horizons"]:
        assert set(r) == {"days", "target_time", "median", "lo_80", "hi_80", "lo_95", "hi_95", "prob_up",
                          "always_up_rate"}
        assert r["lo_95"] <= r["lo_80"] <= r["median"] <= r["hi_80"] <= r["hi_95"]
        assert 0.0 <= r["prob_up"] <= 1.0
    assert set(s["spot"]) == {"price", "time", "source"}
    assert [r["days"] for r in s["track_record"]] == list(HORIZONS)
    assert [r["days"] for r in s["backtest"]["horizons"]] == list(HORIZONS)
    assert s["ledger"] == {"appended": True, "records": 1}


def test_the_report_validates_renders_and_has_a_stamped_copy(settings, first_forecast):
    latest = settings.reports_dir / "latest.html"
    stamped = settings.reports_dir / "forecast-20210101T031000Z.html"
    assert latest.is_file() and stamped.is_file()
    assert latest.read_text() == stamped.read_text()
    data = pipeline.build_report_data(settings, now=NOW)
    validate_report_data(data)
    assert data["forecast"]["origin"] == "2021-01-01T03:00:00Z"
    roles = {row["model"]: row["role"] for row in data["backtest"]["horizons"][0]["leaderboard"]}
    assert roles["final"] == "final" and roles["garch"] == "member" and roles["rw_ewma"] == "benchmark"
    assert all(d["always_up_hit_rate"] is not None for d in (h["direction"] for h in data["backtest"]["horizons"]))
    # skill against both benchmarks on the shared origins, and the median test of the run
    run = pipeline.load_run(settings)
    assert data["backtest"]["benchmark"] == "rw_ewma" and data["backtest"]["second_benchmark"] == "rw_hist"
    hist = run.evaluations["rw_hist"]["common_scores"].set_index(["model", "horizon"])
    scores = run.evaluations["rw_ewma"]["scores"].set_index(["model", "horizon"])
    for h in data["backtest"]["horizons"]:
        a, d = h["accuracy"], h["days"]
        assert a["second_benchmark_crps"] == pytest.approx(hist.loc[("rw_hist", d), "crps"])
        assert a["second_crps_skill"] == pytest.approx(hist.loc[("final", d), "crps_skill"])
        assert a["second_crps_skill_p_value"] == pytest.approx(hist.loc[("final", d), "dm_pvalue"], nan_ok=True)
        assert a["median_mae"] == pytest.approx(scores.loc[("final", d), "mae_median"])
        assert a["median_mae_p_value"] == run.meta["median_vs_no_change"][str(d)]["p_value"]
        rows = {r["model"]: r for r in h["leaderboard"]}
        assert rows["final"]["second_crps_skill"] == pytest.approx(a["second_crps_skill"])
        assert rows["rw_hist"]["second_crps_skill"] == 0.0  # the page shows "the reference" there
    assert len(data["live"]) == 3 and all(r["realized"] is None for r in data["live"])
    html = latest.read_text()
    assert "<html" in html and "Sample data" not in html


def test_the_public_page_is_written_with_the_forecast(settings, first_forecast):
    page = pipeline.site_path(settings)
    assert page == settings.reports_dir / "site" / "index.html" and page.is_file()
    html = page.read_text(encoding="utf-8")
    assert "Not financial advice" in html and fmt.usd(first_forecast.live["origin_price"]) in html
    assert first_forecast.summary["site"] == str(page)
    intraday = first_forecast.live["intraday"]
    assert intraday["origin"] == first_forecast.live["origin"] == first_forecast.live["market"]["as_of"]
    assert 'id="price-series"' in html and "Sharp move risk" in html
    assert "No recent Bitcoin headlines" in html  # offline run with no news cache
    assert (settings.reports_dir / "bitcoin-prices.csv").is_file()
    record = Ledger(settings.artifacts_dir / "ledger.jsonl").read()[0]
    assert record["intraday"][0]["prob_dump"] == intraday["horizons"][0]["prob_dump"]
    assert "backtest" not in record["intraday"][0]


def test_a_rerun_in_the_same_hour_does_not_duplicate_the_ledger_entry(settings, first_forecast, monkeypatch):
    from candle import intelligence

    # A post-close observation can be displayed. It cannot be moved back into
    # that close, change its predictions or cause an offline refresh to log it again.
    observation = {
        "status": "ok", "as_of": NOW.isoformat(), "display": "Bid depth sample",
        "source": "Coinbase", "values": {"imbalance": 0.5},
    }
    monkeypatch.setattr(intelligence, "_fetch", lambda *args: {"order_book": observation})
    intelligence.get_intelligence(settings, refresh=True, now=NOW.to_pydatetime())
    monkeypatch.setattr(intelligence, "_fetch", lambda *args: pytest.fail("offline fetch"))
    research_log = settings.artifacts_dir / "intelligence.jsonl"
    original = research_log.read_bytes()
    again = pipeline.archived_forecast(
        settings, pipeline.ForecastOptions(update=False, n_jobs=2, tsfm=False), now=NOW + pd.Timedelta(minutes=20)
    )
    assert again.summary["ledger"] == {"appended": False, "records": 1}
    assert research_log.read_bytes() == original
    assert again.live["intelligence"]["signals"]["order_book"]["status"] == "stale"
    assert again.live["intelligence_evaluation"]["observations"] == 0
    assert again.live["models"] == first_forecast.live["models"]
    assert 'id="signal-scores"' in pipeline.site_path(settings).read_text()
    records = Ledger(settings.artifacts_dir / "ledger.jsonl").read()
    assert len(records) == 1 and records[0]["issued_at"] == "2021-01-01T03:10:00Z"


class _Recorder(pipeline.Reporter):
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


def test_a_first_forecast_runs_the_whole_backtest_and_says_so(tmp_path):
    write_raw_cache(tmp_path)
    settings = Settings(home=tmp_path, backtest_start="2020-06-01")
    reporter = _Recorder()
    options = pipeline.ForecastOptions(update=False, models=("garch",), n_jobs=2, tsfm=False)
    fc = pipeline.archived_forecast(settings, options, now=NOW, reporter=reporter)
    assert fc.first_run and not fc.backtest_reused
    assert any("No backtest yet" in m and "full walk-forward backtest" in m for m in reporter.messages)
    assert (fc.walk.timings["cached"] == 0).all() and (fc.walk.timings["computed"] > 0).all()
    run = pipeline.load_run(settings)
    assert run.meta["config"]["models"] == ["rw_hist", "rw_ewma", "garch"]
    assert fc.summary["ledger"] == {"appended": True, "records": 1}


def test_report_re_renders_from_saved_artifacts_without_recomputing(settings, first_forecast, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("report must not run any model")

    monkeypatch.setattr(pipeline, "walk_forward", forbidden)
    monkeypatch.setattr(pipeline, "fit_predict", forbidden)
    pipeline.site_path(settings).unlink()
    path = pipeline.render_latest_report(settings, now=NOW + pd.Timedelta(hours=1))
    assert path == settings.reports_dir / "latest.html" and path.is_file()
    assert pipeline.site_path(settings).is_file()  # the public page is rewritten too
