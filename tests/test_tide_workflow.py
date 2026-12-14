"""Offline end-to-end exercises. No model or data files outside the synthetic home."""
from __future__ import annotations

from functools import partial
import json
import os
import subprocess
import sys

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, data, pipeline
from candle.config import Settings
from candle.data.store import TableStore
from candle.report import render
from candle.tide import live, replay, service
from candle.tide.feeds import SYMBOLS, _digest
from candle.tide.frame import BARRIERS, HOUR
from candle.tide.law import MODEL

from .test_tide_law import END, SPLIT, laws, raw

runner = CliRunner()


def _forbid(*args, **kwargs):
    pytest.fail("A default Tide command attempted network access or invoked the archived models")


def _run(*args):
    result = runner.invoke(cli.app, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output[:900]
    return json.loads(result.stdout) if "--json" in args else result.stdout


@pytest.fixture()
def home(raw, tmp_path, monkeypatch):
    btc, basket = raw
    settings = Settings(home=tmp_path)
    bars = btc.iloc[:-1].copy()
    bars["taker_buy_quote_volume"] = bars.quote_volume * bars.taker_buy_volume / bars.volume
    TableStore(settings.raw_dir, "btc_1h").write(bars[list(data.SOURCES["btc_1h"].columns)], {"source": "binance"})
    panel = pd.concat({s: f.iloc[:-1] for s, f in basket.items()}, names=["symbol", "time"])
    panel["taker_buy_quote_volume"] = panel.quote_volume * panel.taker_buy_volume / panel.volume
    panel = panel[list(data.SOURCES["btc_1h"].columns)]
    panel.index = panel.index.set_levels(panel.index.levels[1].as_unit("ns"), level="time")
    panel.attrs["sha256"] = {s: _digest(panel.xs(s)) for s in SYMBOLS}
    path = settings.raw_dir / "tide" / "binance-spot-1h.parquet"
    path.parent.mkdir()
    panel.to_parquet(path)
    settings.artifacts_dir.mkdir()
    for name in ("ledger.jsonl", "shadow.jsonl", "current.json"):
        (settings.artifacts_dir / name).write_text("archived data must stay untouched")
    for module in (service, live):
        monkeypatch.setattr(module, "CUTOFF", SPLIT)
        monkeypatch.setattr(module, "END", END)
    monkeypatch.setattr(live, "learn", partial(replay.learn, cutoff=SPLIT))
    monkeypatch.setattr(live, "verify", partial(replay.verify, start=SPLIT, end=END, resamples=100))
    monkeypatch.setattr(pipeline, "utc_now", lambda: END + pd.Timedelta(seconds=31))
    monkeypatch.setattr(cli, "_settings", lambda: settings)
    monkeypatch.setattr(httpx.Client, "send", _forbid)
    for name in ("archived_backtest", "fit_predict", "local_outlook", "archived_hourly_review", "forecast_direction",
                 "select_factories", "archived_forecast", "record_and_score", "load_run", "ensure_backtest"):
        monkeypatch.setattr(pipeline, name, _forbid)
    monkeypatch.setattr(render, "record", _forbid)
    return settings


def test_default_model_cache_and_both_reports(home, monkeypatch):
    report = _run("backtest", "--fresh", "--json")
    root = home.artifacts_dir / "tide"
    log = home.artifacts_dir / "tide.jsonl"
    assert report == replay.saved_report(root)
    assert (root / "fit.npz").stat().st_size > 0
    assert report["model"] == MODEL and not log.exists()
    assert not (home.artifacts_dir / "backtest").exists()
    monkeypatch.setattr(live, "verify", _forbid)
    assert "Ex-BTC basket" in _run("backtest")
    snapshot = _run("forecast", "--no-update", "--json")
    assert snapshot["model"] == MODEL
    assert snapshot["release"]["matches"] is False
    assert "train_sha256" in snapshot["release"]["different"]
    assert snapshot["forward"]["appended"] and snapshot["forward"]["records"] == 1
    assert [x["hours"] for x in snapshot["market_outlook"]["horizons"]] == list(BARRIERS)
    assert [x["hours"] for x in snapshot["outlook"]["horizons"]] == [1, 4, 24]
    assert [x["days"] for x in snapshot["horizons"]] == [1, 7, 30]
    assert snapshot["backtest"]["predictions_sha256"] == report["predictions_sha256"]
    before = log.read_bytes()
    assert json.loads(before)["fit_sha256"] == snapshot["fit_sha256"]
    assert len(snapshot["fit_sha256"]) == 64
    page = _run("dashboard", "--no-update", "--json")
    assert page["outlook"] == snapshot["outlook"] and page["market_outlook"] == snapshot["market_outlook"]
    assert page["forward"]["skipped_reason"] == "duplicate"
    assert log.read_bytes() == before
    saved = pipeline.load_live(home)
    assert saved["forecast"]["model"] == MODEL and "shadow" not in saved and "models" not in saved
    assert "differs from the original Tide v1" in _run("status")
    review = _run("hourly", "--diagnostics", "--json")
    assert review["evaluation"] == report
    assert review["fit_sha256"] == snapshot["fit_sha256"]
    assert review["outlook"] == snapshot["outlook"]
    assert "Tide" in _run("hourly", "--diagnostics")
    monkeypatch.setattr(live, "learn", _forbid)
    monkeypatch.setattr(service, "issue", _forbid)
    _run("report")
    for html in (pipeline.site_path(home), home.reports_dir / "latest.html"):
        text = html.read_text()
        assert "differs from the original Tide v1" in text
        for label in ("Tide v1", "Crypto basket", "Bitcoin", "When could it reach", "80% range"):
            assert label in text
        for old in ("frozen blend", "calibrated ensemble", "Previous model", "Direction v2"):
            assert old.lower() not in text.lower()
    assert log.read_bytes() == before
    for name in ("ledger.jsonl", "shadow.jsonl", "current.json"):
        assert (home.artifacts_dir / name).read_text() == "archived data must stay untouched"


def test_damaged_cache_and_late_issues(home, monkeypatch):
    root = home.artifacts_dir / "tide"
    original = _run("backtest", "--json")
    (root / "predictions.parquet").write_bytes(b"truncated")
    assert _run("backtest", "--json") == original
    assert len(pd.read_parquet(root / "predictions.parquet")) > 0
    (root / "evaluation.json").write_text(json.dumps({**original, "assets": {}}))
    assert _run("backtest", "--json") == original
    monkeypatch.setattr(pipeline, "utc_now", lambda: END + pd.Timedelta(minutes=6))
    assert _run("forecast", "--no-update", "--json")["forward"]["skipped_reason"] == "late"
    assert not (home.artifacts_dir / "tide.jsonl").exists()


def test_missing_basket_or_wrong_exchange_fails_closed(home):
    directory = home.raw_dir / "tide"
    directory.rename(home.raw_dir / "absent")
    result = runner.invoke(cli.app, ["forecast", "--no-update", "--json"])
    assert result.exit_code == 1 and result.stdout == "" and "market cache" in result.stderr
    TableStore(home.raw_dir, "btc_1h").write_meta({"source": "bitstamp"})
    result = runner.invoke(cli.app, ["dashboard", "--no-update", "--json"])
    assert result.exit_code == 1 and result.stdout == "" and "Binance" in result.stderr
    assert not (home.artifacts_dir / "tide.jsonl").exists()
    assert not pipeline._live_path(home).exists()


def test_legacy_options_cannot_change_the_live_model(home):
    for names in (("final",), ("garch",), ("frozen",), ("local_ensemble",), ("tide_v1", "garch")):
        with pytest.raises(pipeline.PipelineError, match="Only tide_v1"):
            pipeline.run_forecast(home, pipeline.ForecastOptions(update=False, models=names))
        with pytest.raises(pipeline.PipelineError, match="Only tide_v1"):
            pipeline.run_backtest(home, pipeline.BacktestOptions(models=names))
    assert not pipeline._live_path(home).exists()


@pytest.mark.slow
def test_complete_tide_cli_without_any_previous_model_module(home):
    """Fail on any attempt to import a legacy forecaster, even if it is caught."""
    code = """
import json, sys
from functools import partial

blocked = ('candle.backtest', 'candle.models', 'candle.lab', 'candle.intraday',
           'candle.direction', 'candle.shadow', 'candle.ledger', 'candle.move_watch',
           'candle.mirror', 'torch', 'chronos', 'lightgbm')
attempts = []
class NoArchivedModels:
    def find_spec(self, fullname, *args):
        if any(fullname == key or fullname.startswith(key + '.') for key in blocked):
            attempts.append(fullname)
            raise ImportError(fullname)
sys.meta_path.insert(0, NoArchivedModels())
from typer.testing import CliRunner
from candle import cli, pipeline
from candle.tide import live, replay, service
import pandas as pd

split, end = (pd.Timestamp(arg) for arg in sys.argv[1:])
for module in (live, service):
    module.CUTOFF, module.END = split, end
live.verify = partial(replay.verify, start=split, end=end, resamples=0)
pipeline.utc_now = lambda: end + pd.Timedelta(seconds=30)
runner = CliRunner()
for command in ('backtest --fresh --json', 'forecast --no-update --json', 'dashboard --no-update --json',
                'hourly --diagnostics --json', 'report', 'status', 'intelligence --evaluate --json'):
    r = runner.invoke(cli.app, command.split(), catch_exceptions=False)
    assert r.exit_code == 0, (command, r.output[:700])
    if '--json' in command:
        item = json.loads(r.stdout)
        assert (item['evaluation'] if command.startswith('intelligence') else item)['model'] == 'tide_v1'
    assert not attempts, (command, attempts)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, SPLIT.isoformat(), END.isoformat()],
        env={**os.environ, "CANDLE_HOME": str(home.home)}, text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-1700:]
    assert len((home.artifacts_dir / "tide.jsonl").read_text().splitlines()) == 1


def test_live_forecasts_match_independently_sliced_replay(raw, laws, monkeypatch):
    monkeypatch.setattr(live, "CUTOFF", SPLIT)
    panels = live.panels(*raw, through=END)
    batches = {key: replay._window(law, panels[key[0]], SPLIT, END)[0] for key, law in laws.items()}
    # A partially formed bar and all future test candles are present in the input.
    prediction = live.issue(*raw, as_of=SPLIT + pd.Timedelta(minutes=59), laws=laws)
    for asset, snap in prediction.snapshots.items():
        for row in snap["horizons"]:
            past = batches[asset, row["hours"]].loc[SPLIT]
            for key in ("median", "lo_80", "hi_80", "lo_95", "hi_95", "prob_up", "prob_pump", "prob_dump", "prob_either"):
                np.testing.assert_allclose(row[key], past[key], rtol=1e-10)
            for prefix in row["checkpoints"]:
                for side in ("pump", "dump", "either"):
                    field = "prob_" + side
                    assert prefix[field] == pytest.approx(past[field + f"_by_{prefix['hours']}h"])
