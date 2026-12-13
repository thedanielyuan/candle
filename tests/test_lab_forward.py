"""Exercise the hourly ensemble and forward log with synthetic open-stamped bars."""

import json

import numpy as np
import pandas as pd
import pytest

from candle import pipeline, shadow
from candle.config import Settings
from candle.data.validate import iso
from scripts.stage_state import LOGS, stage

from .helpers_features import hourly_table


@pytest.fixture
def experiment(tmp_path):
    rng = np.random.default_rng(3)
    prices = 40_000 * np.exp(rng.normal(0, .003, 24 * 222).cumsum())
    hourly = hourly_table("2027-01-01", prices)
    hourly["taker_buy_volume"] = hourly.volume * rng.uniform(.25, .75, len(hourly))
    origin = hourly.index[-24]
    live = {"origin": iso(origin), "origin_price": float(hourly.close.iloc[-25])}
    return Settings(home=tmp_path), hourly, origin, live


def test_v3_first_timely_issue_survives_staging_and_scores_separately(experiment):
    settings, hourly, origin, live = experiment
    path = settings.artifacts_dir / "shadow.jsonl"
    # A v2 forecast at this very close must neither block nor count toward v3.
    older = pipeline.forecast_direction(hourly, as_of=origin)
    assert shadow.record_and_score(path, older, None, hourly, origin)["appended"]
    state = settings.home / "state" / "artifacts"
    state.mkdir(parents=True)
    (state / path.name).write_bytes(path.read_bytes())
    for name in set(LOGS) - {"shadow"}:
        for folder in (state, settings.artifacts_dir):
            (folder / f"{name}.jsonl").write_bytes(b'{"format":1}\n')

    pipeline._add_hourly_experiment(settings, live, hourly, pipeline.Reporter(), now=origin + pd.Timedelta("1min"))
    summary = live["shadow"]
    assert summary["model"] == live["outlook"]["model"] == "hourly_direction_v3"
    assert summary["appended"] and summary["records"] == 1
    assert summary["models"] == ["hourly_direction_v2", "hourly_direction_v3"]
    assert [h["pending"] for h in summary["horizons"]] == [1, 1, 1]
    original = path.read_bytes()
    v2, v3 = map(json.loads, original.splitlines())
    assert v2["origin"] == v3["origin"] == live["origin"]
    assert v3["model"] == summary["model"]
    assert v3["regime"] == older["regime"]
    assert [r["hours"] for r in v3["horizons"]] == [1, 4, 24]
    for direction, touch, forecast in zip(v3["horizons"], v3["intraday"], live["outlook"]["horizons"], strict=True):
        assert direction["prob_up"] == forecast["prob_up"]
        assert touch["prob_pump"] == forecast["prob_pump"]
        assert touch["prob_dump"] == forecast["prob_dump"]
        assert "backtest" not in direction and "backtest" not in touch

    pipeline._add_hourly_experiment(settings, live, hourly, pipeline.Reporter(), now=origin + pd.Timedelta("5min"))
    assert not live["shadow"]["appended"] and live["shadow"]["skipped_reason"] is None
    assert path.read_bytes() == original
    stage(settings.home)
    staged = state / path.name
    assert staged.read_bytes() == original
    for model in summary["models"]:
        results = shadow.score(staged, hourly, origin + pd.Timedelta("24h"), model=model)
        assert results["records"] == 1
        assert [h["n"] for h in results["horizons"]] == [1, 1, 1]
        expected = 1 if model == "hourly_direction_v3" else 0
        assert [h["touch_n"] for h in results["horizons"]] == [expected] * 3
    assert staged.read_bytes() == original


def test_v3_late_snapshot_is_never_appended(experiment):
    settings, hourly, origin, live = experiment
    issued = origin + pd.Timedelta(minutes=5, seconds=1)
    pipeline._add_hourly_experiment(settings, live, hourly, pipeline.Reporter(), now=issued)
    assert live["outlook"]["model"] == live["shadow"]["model"] == "hourly_direction_v3"
    assert live["shadow"]["records"] == 0 and not live["shadow"]["appended"]
    assert "five minutes" in live["shadow"]["skipped_reason"]
    assert not (settings.artifacts_dir / "shadow.jsonl").exists()
