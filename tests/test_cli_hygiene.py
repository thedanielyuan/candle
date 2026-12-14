"""Process hygiene: the command-line process imports neither PyTorch nor LightGBM.

Checked in a fresh interpreter after importing the CLI, running a command, building the whole
forecaster registry (optional models included) and constructing every forecaster, which is
everything the CLI process itself does with models.  (The slow CLI session test checks the same
after full backtest and forecast runs.)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DRIVER = """
import json, sys
from typer.testing import CliRunner
from candle.cli import app
from candle import pipeline
forbidden = ("candle.backtest", "candle.models", "candle.lab", "candle.intraday",
             "candle.direction", "candle.shadow", "candle.ledger", "candle.move_watch")
assert not [name for name in sys.modules if name.startswith(forbidden)]
from candle.models import get_registry
after_import = sorted({m.split(".")[0] for m in sys.modules} & {"torch", "lightgbm"})
r = CliRunner().invoke(app, ["status"])
assert r.exit_code == 0, r.output
registry = get_registry(include_optional=True)
versions = pipeline.forecaster_versions(pipeline.select_factories(None, tsfm=True))
after_all = sorted({m.split(".")[0] for m in sys.modules} & {"torch", "lightgbm"})
print(json.dumps({"after_import": after_import, "after_all": after_all, "models": sorted(versions)}))
"""


def test_cli_process_stays_free_of_torch_and_lightgbm(tmp_path):
    env = {**os.environ, "CANDLE_HOME": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-c", DRIVER], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["after_import"] == [] and result["after_all"] == []
    assert {"rw_hist", "rw_ewma", "garch", "har", "gbm_vol", "gbm_q"} <= set(result["models"])


def test_python_dash_m_candle_runs_the_cli(tmp_path):
    env = {**os.environ, "CANDLE_HOME": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-m", "candle", "--help"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert "forecast" in proc.stdout and "backtest" in proc.stdout
