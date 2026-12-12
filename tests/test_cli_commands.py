"""CLI commands through Typer's CliRunner: happy paths that need no model run, and the error paths.

No network: ``data.update`` is replaced by a fake that writes the synthetic raw cache.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, data, pipeline
from candle.config import get_settings
from candle.data import UpdateResult

from .helpers_pipeline import SYNTH_NOW, write_raw_cache

runner = CliRunner()
NOW = pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(minutes=10)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CANDLE_HOME", str(tmp_path))
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline, "utc_now", lambda: NOW)
    yield tmp_path
    get_settings.cache_clear()


def _result(name, ok=True, error=None, rows_added=10):
    t = pd.Timestamp("2021-01-01 02:00", tz="UTC")
    return UpdateResult(name, ok, rows_added if ok else 0, 1000, t, t, 0.1, error)


def _fake_update(home, results):
    calls = []

    def update(names=None, *, full=False, settings=None):
        calls.append({"names": names, "full": full})
        write_raw_cache(home)
        return {r.name: r for r in results}

    return update, calls


def test_no_arguments_shows_help():
    out = runner.invoke(cli.app, [])
    assert "update" in out.output and "forecast" in out.output and "backtest" in out.output


def test_update_prints_results_warnings_and_the_status_table(home, monkeypatch):
    fake, calls = _fake_update(home, [_result("btc_1h"), _result("dvol", error="deribit: 3 days missing (kept)")])
    monkeypatch.setattr(data, "update", fake)
    out = runner.invoke(cli.app, ["update", "--source", "btc_1h", "--source", "dvol"])
    assert out.exit_code == 0, out.output
    assert calls == [{"names": ["btc_1h", "dvol"], "full": False}]
    assert "deribit: 3 days missing (kept)" in out.output  # an ok=True warning is shown
    assert "btc_1h" in out.output and "fng" in out.output  # the status table lists every source


def test_update_rejects_an_unknown_source_before_fetching(home, monkeypatch):
    fake, calls = _fake_update(home, [])
    monkeypatch.setattr(data, "update", fake)
    out = runner.invoke(cli.app, ["update", "--source", "nope"])
    assert out.exit_code == 2 and "unknown source" in out.output and "btc_1h" in out.output
    assert calls == []


def test_a_failed_incremental_hourly_update_advises_a_full_rebuild(home, monkeypatch):
    error = "binance: unreachable [GET https://data-api.binance.vision/api/v3/klines] (ConnectError)"
    fake, _ = _fake_update(home, [_result("btc_1h", ok=False, error=error), _result("fng")])
    monkeypatch.setattr(data, "update", fake)
    out = runner.invoke(cli.app, ["update"])
    assert out.exit_code == 1
    assert error in out.output
    assert "candle update --full --source btc_1h" in out.output
    assert "Traceback" not in out.output


def test_status_on_an_empty_home_says_what_to_run(home):
    out = runner.invoke(cli.app, ["status"])
    assert out.exit_code == 0, out.output
    assert "missing" in out.output
    assert "candle update" in out.output and "candle backtest" in out.output


def test_status_with_data_shows_freshness(home):
    write_raw_cache(home)
    out = runner.invoke(cli.app, ["status"])
    assert out.exit_code == 0, out.output
    assert "btc_1h" in out.output and "ok" in out.output


@pytest.mark.parametrize("command", [["backtest"], ["forecast", "--no-update"], ["forecast", "--no-update", "--json"]])
def test_commands_without_data_say_run_update(home, command):
    out = runner.invoke(cli.app, command)
    assert out.exit_code == 1
    assert "no data yet: run `candle update`" in out.output
    assert "Traceback" not in out.output
    if "--json" in command:
        assert out.stdout == ""  # errors go to stderr; stdout stays clean JSON-or-nothing


def test_forecast_refuses_stale_hourly_data_without_update(home, monkeypatch):
    write_raw_cache(home)
    monkeypatch.setattr(pipeline, "utc_now", lambda: NOW + pd.Timedelta(hours=8))
    out = runner.invoke(cli.app, ["forecast", "--no-update"])
    assert out.exit_code == 1
    assert "hours old" in out.output and "candle update" in out.output


def test_forecast_with_update_advises_full_when_the_exchange_is_unreachable(home, monkeypatch):
    write_raw_cache(home)
    monkeypatch.setattr(pipeline, "utc_now", lambda: NOW + pd.Timedelta(hours=8))
    fake, _ = _fake_update(home, [_result("btc_1h", ok=False, error="binance: unreachable (ConnectError)")])
    monkeypatch.setattr(data, "update", fake)
    out = runner.invoke(cli.app, ["forecast"])
    assert out.exit_code == 1
    assert "candle update --full" in out.output


def test_report_without_artifacts_says_what_to_run(home):
    write_raw_cache(home)
    out = runner.invoke(cli.app, ["report"])
    assert out.exit_code == 1
    assert "no backtest yet: run `candle backtest`" in out.output


def test_report_names_the_public_page(home, monkeypatch):
    monkeypatch.setattr(pipeline, "render_latest_report", lambda settings: settings.reports_dir / "latest.html")
    out = runner.invoke(cli.app, ["report"])
    assert out.exit_code == 0, out.output
    assert f"Public page written: {home / 'reports' / 'site' / 'index.html'}" in out.output


def test_backtest_rejects_unknown_models_and_bad_dates(home):
    write_raw_cache(home)
    out = runner.invoke(cli.app, ["backtest", "--models", "garch,nope", "--no-tsfm"])
    assert out.exit_code == 1 and "unknown model(s) nope" in out.output
    out = runner.invoke(cli.app, ["backtest", "--start", "yesterday-ish"])
    assert out.exit_code == 1 and "--start" in out.output
    out = runner.invoke(cli.app, ["backtest", "--models", "gbm_ridge", "--no-tsfm"])
    assert out.exit_code == 1 and "ensemble member" in out.output


def test_forecast_json_prints_only_the_summary(home, monkeypatch):
    summary = {"issued_at": "2021-01-01T03:10:00Z", "horizons": []}

    class Outcome:
        pass

    outcome = Outcome()
    outcome.summary = summary

    def fake_run_forecast(settings, options, *, reporter=None, **kwargs):
        assert options.update is False and options.tsfm is True
        reporter.info("this goes to stderr")
        return outcome

    monkeypatch.setattr(pipeline, "run_forecast", fake_run_forecast)
    out = runner.invoke(cli.app, ["forecast", "--no-update", "--json"])
    assert out.exit_code == 0, out.output
    assert json.loads(out.stdout) == summary
    assert "this goes to stderr" in out.stderr


def _forecast_summary(backtest_rows):
    horizon = {"days": 1, "target_time": "2021-01-02T03:00:00Z", "median": 50_000.0, "lo_80": 48_000.0,
               "hi_80": 52_000.0, "lo_95": 47_000.0, "hi_95": 53_000.0, "prob_up": 0.52, "always_up_rate": 0.53}
    return {
        "issued_at": "2021-01-01T03:10:00Z", "origin": "2021-01-01T03:00:00Z", "origin_price": 50_000.0,
        "spot": {"price": 50_100.0, "time": "2021-01-01T03:09:00Z", "source": "Binance"}, "model": "final",
        "horizons": [horizon],
        "track_record": [{"days": 1, "matured": 0, "next_due": "2021-01-02T03:00:00Z"}],
        "backtest": {"start": "2016-01-01T00:00:00Z", "end": "2026-12-10T00:00:00Z", "horizons": backtest_rows},
        "failures": [], "report": "/tmp/latest.html", "site": "/tmp/site/index.html", "ledger": {"appended": True, "records": 1},
    }


def _row(days, s1, p1, s2, p2, cov80):
    return {"days": days, "n": 3990, "crps_skill_vs_rw_ewma": s1, "p_value_vs_rw_ewma": p1,
            "crps_skill_vs_rw_hist": s2, "p_value_vs_rw_hist": p2, "coverage_80": cov80}


def test_the_forecast_backtest_line_gives_both_skills_and_the_verdict(home, monkeypatch):
    rows = [_row(1, 0.0100, 2e-6, 0.0341, 1e-9, 0.792), _row(7, 0.0131, 0.0026, 0.0228, 0.0020, 0.790),
            _row(30, 0.0228, 0.0129, 0.0121, 0.3330, 0.778)]

    class Outcome:
        summary = _forecast_summary(rows)

    monkeypatch.setattr(pipeline, "run_forecast", lambda settings, options, **kw: Outcome())
    out = runner.invoke(cli.app, ["forecast", "--no-update"])
    assert out.exit_code == 0, out.output
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("Backtest "))
    assert line == (
        "Backtest 2016-01-01 to 2026-12-10, CRPS skill vs rw_ewma and rw_hist: "
        "1 day +1.0% (p<0.001) and +3.4% (p<0.001), a small but clear edge; "
        "7 days +1.3% (p=0.003) and +2.3% (p=0.002), a small edge, on modest evidence; "
        "30 days +2.3% (p=0.01) and +1.2% (p=0.33), no demonstrable edge (it cannot be told apart from rw_hist). "
        "80% ranges held 79.2%, 79.0% and 77.8%."
    )
