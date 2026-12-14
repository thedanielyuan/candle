"""The hourly challenger, daily pipeline and CLI share one price clock and separate histories."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, pipeline
from candle.config import Settings
from candle.data.store import TableStore
from candle.intraday import forecast_intraday

from .helpers_features import hourly_table


@pytest.fixture(scope="module")
def history():
    rng = np.random.default_rng(442)
    prices = 40_000 * np.exp(np.cumsum(rng.normal(0, .006, 24 * 180 + 24)))
    return hourly_table("2025-01-01", prices)


@pytest.fixture
def experiment(tmp_path, history, monkeypatch):
    settings = Settings(home=tmp_path)
    origin = history.index[-24]
    issued = origin + pd.Timedelta(seconds=40)
    monkeypatch.setattr(pipeline, "utc_now", lambda: issued)
    monkeypatch.setattr(cli, "_settings", lambda: settings)
    live = {
        "format": pipeline.LIVE_FORMAT,
        "origin": origin.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origin_price": float(history.close.iloc[-25]),
        "intraday": forecast_intraday(history, as_of=origin),
        "market": {}, "models": {"final": {"version": "untouched"}},
        "news": {"items": [], "fetched_at": None, "stale": True},
    }
    return settings, live, issued


def test_archived_hourly_pipeline_and_cli_share_results_but_never_backfill(experiment, history, monkeypatch):
    monkeypatch.setattr(pipeline, "hourly_review", pipeline.archived_hourly_review)
    settings, live, issue = experiment
    path = settings.artifacts_dir / "shadow.jsonl"
    TableStore(settings.raw_dir, "btc_1h").write(history, {})
    # Later rows are deliberately present. Neither the model nor scoring may see them.
    pipeline._add_hourly_experiment(settings, live, history, pipeline.Reporter())
    assert live["direction"]["origin"] == live["origin"]
    assert live["direction"]["origin_price"] == live["origin_price"]
    assert live["models"] == {"final": {"version": "untouched"}}
    assert live["shadow"]["appended"] and live["shadow"]["records"] == 1
    assert [h["pending"] for h in live["shadow"]["horizons"]] == [1, 1, 1]
    initial = path.read_bytes()
    pipeline._add_hourly_experiment(settings, live, history, pipeline.Reporter())
    assert not live["shadow"]["appended"] and initial == path.read_bytes()
    pipeline._add_hourly_experiment(settings, live, history, pipeline.Reporter(), now=issue + pd.Timedelta(minutes=10))
    assert live["shadow"]["skipped_reason"]
    pipeline._write_json(pipeline._live_path(settings), live)

    monkeypatch.setattr(pipeline, "utc_now", lambda: issue + pd.Timedelta(hours=4))
    runner = CliRunner()
    response = runner.invoke(cli.app, ["hourly", "--diagnostics", "--json"])
    assert response.exit_code == 0, response.output
    body = json.loads(response.stdout)
    assert [r["n"] for r in body["shadow"]["horizons"]] == [1, 1, 0]
    assert len(body["diagnostics"]["horizons"]) == 3
    for r, h in zip(body["diagnostics"]["horizons"], body["direction"]["horizons"], strict=True):
        assert r["brier"] == pytest.approx(h["backtest"]["brier"])
    plain = runner.invoke(cli.app, ["hourly", "--diagnostics"])
    assert plain.exit_code == 0, plain.output
    assert "Live hourly track record" in plain.stdout and "buyer share" in plain.stdout

    def forbidden(*args, **kwargs):
        raise AssertionError("report must not run the challenger or record forecasts")

    monkeypatch.setattr(pipeline, "forecast_direction", forbidden)
    monkeypatch.setattr(pipeline, "record_and_score", forbidden)
    refreshed = pipeline._live_for_site(settings, issue + pd.Timedelta(hours=24))
    assert [r["n"] for r in refreshed["shadow"]["horizons"]] == [1, 1, 1]
    assert refreshed["direction"] == live["direction"]
    assert refreshed["shadow"]["skipped_reason"] == live["shadow"]["skipped_reason"]
    assert pipeline.load_live(settings) == live
    assert path.read_bytes() == initial
    assert not (settings.artifacts_dir / "ledger.jsonl").exists()


def test_dashboard_exposes_experiment_without_leaking_private_fields(experiment, history, monkeypatch):
    settings, live, _ = experiment
    pipeline._add_hourly_experiment(settings, live, history, pipeline.Reporter())
    summary = {"spot": {"price": live["origin_price"], "source": "test", "time": live["origin"]},
               "site": "index.html", "origin": live["origin"]}
    fake = SimpleNamespace(live=live, summary=summary)
    monkeypatch.setattr(pipeline, "run_forecast", lambda *a, **kw: fake)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["dashboard", "--no-update", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["direction"] == live["direction"] and data["shadow"] == live["shadow"]
    assert "models" not in data
    text = runner.invoke(cli.app, ["dashboard", "--no-update"])
    assert text.exit_code == 0, text.output
    assert "Experimental hourly direction" in text.stdout and "Live hourly track record" in text.stdout
    assert json.loads(runner.invoke(cli.app, ["forecast", "--no-update", "--json"]).stdout) == summary


def test_late_forecast_is_a_snapshot_only(experiment, history):
    settings, live, issue = experiment
    pipeline._add_hourly_experiment(settings, live, history, pipeline.Reporter(), now=issue + pd.Timedelta(minutes=8))
    assert live["direction"] and not live["shadow"]["appended"]
    assert live["shadow"]["skipped_reason"]
    assert not (settings.artifacts_dir / "shadow.jsonl").exists()


def test_challenger_errors_do_not_change_daily_output(experiment, history, monkeypatch):
    settings, live, _ = experiment
    warnings = []
    reporter = SimpleNamespace(warning=warnings.append)
    monkeypatch.setattr(pipeline, "forecast_direction", lambda *a, **kw: {"origin": "2000-01-01T00:00:00Z"})

    def broken_disk(*args):
        raise OSError("test write failure")

    monkeypatch.setattr(pipeline, "record_and_score", broken_disk)
    pipeline._add_hourly_experiment(settings, live, history, reporter)
    assert live["direction"] is live["shadow"] is None
    assert len(warnings) == 2
    assert live["models"] == {"final": {"version": "untouched"}}
