"""Dashboard CLI wiring and scheduling, with a fake clock and no workers or network."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, pipeline
from candle.config import Settings

runner = CliRunner()


@pytest.fixture
def run(tmp_path, monkeypatch):
    now = pd.Timestamp("2026-12-11T12:37:29Z")
    settings = Settings(home=tmp_path / "a project")
    summary = {
        "origin": "2026-12-11T12:00:00Z",
        "spot": {"price": 50_123.0, "time": now.isoformat(), "source": "Coinbase"},
        "site": str(pipeline.site_path(settings)),
        "horizons": [],
    }
    window = {
        "hours": 1, "target_time": "2026-12-11T13:00:00Z", "threshold": 0.01,
        "pump_price": 50_500, "dump_price": 49_500, "prob_pump": 0.111, "prob_dump": 0.222,
        "median": 50_010, "lo_80": 49_200, "hi_80": 50_800,
    }
    live = {
        "intraday": {"origin": summary["origin"], "origin_price": 50_000, "horizons": [window]},
        "market": {"price": 50_000},
        "news": {
            "stale": False, "fetched_at": now.isoformat(), "failed_sources": [],
            "items": [
                {"title": f"BTC [bold] story {i}", "source": "CoinDesk", "published_at": now.isoformat()}
                for i in range(4)
            ],
        },
        "internal": "not part of the public output",
    }
    state = SimpleNamespace(now=now, forecasts=[], news=[], launches=[], summary=summary, live=live)

    def forecast(home, options, *, reporter):
        assert home == settings
        state.forecasts.append((state.now, options))
        reporter.info("updating")
        return state

    def headlines(home):
        assert home == settings
        state.news.append(state.now)
        return state.live["news"]

    monkeypatch.setattr(cli, "_settings", lambda: settings)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: state.launches.append(url) or True)
    monkeypatch.setattr(pipeline, "run_forecast", forecast)
    monkeypatch.setattr(pipeline, "refresh_headlines", headlines)
    monkeypatch.setattr(pipeline, "utc_now", lambda: state.now)
    return state


def test_dashboard_prints_utc_levels_and_three_plain_headlines(run):
    result = runner.invoke(cli.app, ["dashboard", "--open"])
    assert result.exit_code == 0, result.output
    for token in ("$50,123", "Coinbase", "13:00 UTC", "±1%", "$50,500", "11.1%", "$49,500", "22.2%",
                  "80% closing range", "$49,200", "$50,800", "Both levels", "BTC [bold] story 2", "Not financial advice"):
        assert token in result.stdout
    assert "story 3" not in result.stdout and "expired" not in result.stdout
    assert len(run.launches) == 1 and run.launches[0].startswith("file:///")
    assert run.launches[0].endswith("/a%20project/reports/site/index.html")
    assert run.forecasts == [(run.now, pipeline.ForecastOptions())]


def test_dashboard_json_keeps_forecast_contract_and_separates_progress(run):
    result = runner.invoke(cli.app, ["dashboard", "--no-update", "--no-tsfm", "-j", "2", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data == {**run.summary, **{key: run.live[key] for key in ("intraday", "market", "news")}}
    assert "updating" in result.stderr and "news" not in run.summary
    assert run.forecasts == [(run.now, pipeline.ForecastOptions(update=False, n_jobs=2, tsfm=False))]
    assert not run.launches
    forecast = runner.invoke(cli.app, ["forecast", "--json"])
    assert json.loads(forecast.stdout) == run.summary


def test_dashboard_flags_elapsed_windows_stale_and_missing_data(run):
    run.now = pd.Timestamp("2026-12-11T13:00:00Z")
    run.live["news"]["stale"] = True
    result = runner.invoke(cli.app, ["dashboard", "--no-update"])
    assert result.exit_code == 0 and "1h expired" in result.stdout and "stale" in result.stdout
    run.live["intraday"] = None
    run.live["news"]["items"] = []
    result = runner.invoke(cli.app, ["dashboard", "--no-update"])
    assert result.exit_code == 0 and "Insufficient" in result.stdout and "No recent Bitcoin" in result.stdout


@pytest.mark.parametrize("flag", ["--json", "--no-update"])
def test_watch_requires_online_interactive_output(run, flag):
    result = runner.invoke(cli.app, ["dashboard", "--watch", flag])
    assert result.exit_code == 2 and flag in result.output
    assert not run.forecasts


def test_watch_schedules_from_the_close_and_launches_only_once(run, monkeypatch):
    def advance(seconds):
        if len(run.forecasts) == 2:
            raise KeyboardInterrupt
        run.now += pd.Timedelta(seconds=seconds)
        if run.now.hour == 13:
            run.summary["origin"] = "2026-12-11T13:00:00Z"

    monkeypatch.setattr(cli, "sleep", advance)
    result = runner.invoke(cli.app, ["dashboard", "--watch", "--open"])
    assert result.exit_code == 0, result.output
    assert [t.strftime("%H:%M:%S") for t in run.news] == ["12:47:29", "12:57:29"]
    assert [t.strftime("%H:%M:%S") for t, _ in run.forecasts] == ["12:37:29", "13:00:30"]
    assert len(run.launches) == 1 and run.launches[0].endswith("/index.html?watch=1")


def test_watch_recovers_from_initial_outage_and_delayed_hourly_bar(run, monkeypatch):
    real = pipeline.run_forecast
    run.now = pd.Timestamp("2026-12-11T13:00:30Z")

    def delayed(*args, **kwargs):
        outcome = real(*args, **kwargs)
        if len(run.forecasts) == 1:
            raise pipeline.PipelineError("exchange down")
        if len(run.forecasts) == 3:
            run.summary["origin"] = "2026-12-11T13:00:00Z"
        return outcome

    def advance(seconds):
        if len(run.forecasts) == 3:
            raise KeyboardInterrupt
        run.now += pd.Timedelta(seconds=seconds)

    monkeypatch.setattr(pipeline, "run_forecast", delayed)
    monkeypatch.setattr(cli, "sleep", advance)
    result = runner.invoke(cli.app, ["dashboard", "--watch", "--open"])
    assert result.exit_code == 0, result.output
    assert "exchange down" in result.output and "newer candle" in result.output
    assert [t.minute for t, _ in run.forecasts] == [0, 2, 4]
    assert len(run.launches) == 1
