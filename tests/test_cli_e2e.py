"""Reproduce the archived CLI on synthetic data with LightGBM and Chronos models.

A subprocess drives ``backtest``, ``forecast --json``, ``forecast``, ``report`` and ``status``
through the real Typer app (models run in the engine's worker processes), then reports which of
torch / lightgbm its own process imported: the CLI process must have imported neither.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from candle.models import tsfm

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]

DRIVER = """
import json, sys
import pandas as pd
from typer.testing import CliRunner
from candle import cli, pipeline
from tests.helpers_pipeline import SYNTH_NOW, write_raw_cache

home, models, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
write_raw_cache(home)
# Explicitly select the archived functions in this isolated historical experiment.
pipeline.run_backtest = pipeline.archived_backtest
pipeline.run_forecast = pipeline.archived_forecast
pipeline.artifact_status = pipeline.archived_artifact_status
pipeline.utc_now = lambda: pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(minutes=10)
runner = CliRunner()
tsfm_flag = [] if "chronos" in models else ["--no-tsfm"]
runs = {}
for name, args in [
    ("backtest", ["backtest", "--start", "2020-09-01", "--models", models, "--jobs", "2", *tsfm_flag]),
    ("forecast_json", ["forecast", "--no-update", "--json", "--jobs", "2", *tsfm_flag]),
    ("forecast_text", ["forecast", "--no-update", "--jobs", "2", *tsfm_flag]),
    ("report", ["report"]),
    ("status", ["status"]),
]:
    r = runner.invoke(cli.app, args)
    runs[name] = {"exit_code": r.exit_code, "stdout": r.stdout, "stderr": r.stderr,
                  "exception": None if r.exception is None or isinstance(r.exception, SystemExit) else repr(r.exception)}
heavy = sorted({m.split(".")[0] for m in sys.modules} & {"torch", "lightgbm", "transformers", "chronos"})
json.dump({"runs": runs, "heavy": heavy}, open(out_path, "w"))
"""


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    home = tmp_path_factory.mktemp("cli_home")
    out = home / "session.json"
    # This run must stay offline. Installing the optional library by itself
    # does not install the checkpoint. The core CLI run always executes.
    models = "garch,har,gbm_vol"
    if tsfm.FORECASTERS:
        from huggingface_hub import try_to_load_from_cache
        if all(isinstance(try_to_load_from_cache(tsfm.DEFAULT_CHECKPOINT, file), str)
               for file in ("config.json", "model.safetensors")):
            models += ",chronos"
    env = {**os.environ, "CANDLE_HOME": str(home), "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", DRIVER, str(home), models, str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-4000:]
    result = json.loads(out.read_text())
    result["home"] = home
    result["models"] = models.split(",")
    return result


def test_every_command_succeeds(session):
    for name, run in session["runs"].items():
        assert run["exit_code"] == 0 and run["exception"] is None, (name, run["stdout"][-2000:], run["stderr"][-2000:])


def test_the_cli_process_never_imports_torch_or_lightgbm(session):
    assert session["heavy"] == []


def test_backtest_prints_a_leaderboard_with_roles_and_a_conclusion(session):
    out = session["runs"]["backtest"]["stdout"]
    for model in ("final", "ens_weighted", "garch", "gbm_vol", "rw_ewma", "rw_hist"):
        assert model in out
    for role in ("final", "ensemble", "member", "benchmark"):
        assert role in out
    if "chronos" in session["models"]:
        assert "challenger" in out
    assert "always" in out.lower()  # direction is judged against always-up
    assert "0 failed" in out or "no block failed" in out.lower()


def test_first_forecast_json_is_pure_json_with_the_documented_shape(session):
    run = session["runs"]["forecast_json"]
    s = json.loads(run["stdout"])
    assert [h["days"] for h in s["horizons"]] == [1, 7, 30]
    assert s["ledger"] == {"appended": True, "records": 1}
    assert s["failures"] == []


def test_second_forecast_in_the_same_hour_reuses_everything(session):
    run = session["runs"]["forecast_text"]
    assert "already issued" in run["stdout"].lower() or "already in the ledger" in run["stdout"].lower()
    assert "P(higher)" in run["stdout"] and "always up" in run["stdout"].lower()
    assert "Bringing the backtest" not in run["stderr"] + run["stdout"]


def test_report_and_status_reflect_the_artifacts(session):
    assert (session["home"] / "reports" / "latest.html").is_file()
    assert (session["home"] / "reports" / "site" / "index.html").is_file()
    status = session["runs"]["status"]["stdout"]
    assert "ledger" in status.lower() and "1 forecast" in status
