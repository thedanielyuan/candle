"""The primary hourly outlook and its live record stay separate from v2."""

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, pipeline


@pytest.fixture
def snapshot(monkeypatch):
    origin = pd.Timestamp("2026-12-13T10:00:00Z")
    monkeypatch.setattr(pipeline, "utc_now", lambda: origin)
    rows = [
        dict(hours=h, target_time=(origin + pd.Timedelta(hours=h)).isoformat(),
             verdict=verdict, prob_up=p, expected_price=100_120, expected_move=.0012,
             lo_80=98_123, hi_80=101_322, prob_pump=.2, prob_dump=.199)
        for h, verdict, p in ((1, "Likely lower", .43), (4, "No edge right now", .62), (24, "No edge right now", .5))
    ]
    close = dict(origin=origin.isoformat(), origin_price=100_000)
    older = dict(rows[0], signal="Down", backtest=None, threshold=.01, pump_price=101_000,
                 dump_price=99_000, median=99_850)
    live = dict(
        outlook=dict(close, model="hourly_direction_v3", horizons=rows),
        shadow=dict(model="hourly_direction_v3", records=1, horizons=[dict(hours=1, n=0)]),
        direction=dict(close, regime="Sideways", horizons=[older]),
        intraday=dict(close, horizons=[older]), news={"items": []},
    )
    summary = dict(spot=dict(price=100_005, time=origin.isoformat(), source="Coinbase"), site="index.html")
    monkeypatch.setattr(pipeline, "run_forecast", lambda *a, **kw: SimpleNamespace(live=live, summary=summary))
    monkeypatch.setattr(pipeline, "hourly_review", lambda *a, **kw: {k: live[k] for k in ("outlook", "shadow", "direction")})
    return live


@pytest.mark.parametrize("command", ["hourly", "dashboard"])
def test_outlook_precedes_comparisons_on_an_80_column_terminal(command, snapshot):
    runner = CliRunner()
    result = runner.invoke(cli.app, [command, "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    for key in ("outlook", "shadow", "direction"):
        assert body[key] == snapshot[key]

    result = runner.invoke(cli.app, [command], env={"COLUMNS": "80", "TTY_COMPATIBLE": "1"})
    assert result.exit_code == 0, result.output
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", result.stdout)
    primary, comparison = text.split("Direction v2 · comparison only")
    assert max(map(len, primary.splitlines())) <= 80
    assert "Live hourly track record · hourly_direction_v3" in primary
    assert "Live hourly" not in comparison
    assert "Likely lower" in primary and "No edge right now · P(higher) 62.0%" in primary
    assert "$100,120 (+0.12%)" in primary and "$98,123–$101,322" in primary
    assert "+1% 20.0% warning" in primary and "−1% 19.9% warning" not in primary
    assert "+5% 20.0% warning" in primary
    if command == "dashboard":
        assert "Intraday v2 · comparison only" in comparison


def test_expired_window_and_absent_outlook(snapshot, monkeypatch):
    monkeypatch.setattr(pipeline, "utc_now", lambda: pd.Timestamp("2026-12-13T11:00:00Z"))
    runner = CliRunner()
    result = runner.invoke(cli.app, ["hourly"])
    assert result.exit_code == 0, result.output
    assert "Expired" in result.stdout and "Likely lower" not in result.stdout
    snapshot["outlook"] = None
    snapshot["shadow"]["model"] = "hourly_direction_v2"
    result = runner.invoke(cli.app, ["dashboard"])
    assert result.exit_code == 0, result.output
    assert "comparison only" not in result.stdout
    assert "Experimental hourly direction" in result.stdout and "Pump (chance)" in result.stdout
