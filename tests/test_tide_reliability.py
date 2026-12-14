"""Offline diagnostics use every saved short-horizon outcome, including abstentions."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import tide_reliability as tr


def _frame(hours=1):
    risk = [0., .05, .10, .20, .30, .50, 1.]
    index = pd.date_range("2021-01-01", periods=7, freq=f"{hours}h", tz="UTC", name="origin")
    return pd.DataFrame({
        "asset": "btc", "hours": hours, "threshold": {1: .01, 4: .02, 24: .05, 168: .10}[hours],
        "price": 100., "actual": [100.1, 100., 100.2, 99.8, 99.9, 99.9, 100.2],
        "prob_up": [.50, .45, .60, .35, .70, 0., 1.], "signal": "No clear signal",
        "prob_pump": risk, "prob_dump": risk, "prob_either": risk,
        "pump": [0, 0, 1, 1, 0, 0, 1], "dump": [0, 0, 0, 1, 1, 1, 1],
        "either": [0, 0, 1, 1, 1, 1, 1],
    }, index=index)


def test_edges_joint_events_half_credit_and_flat_non_up():
    result = tr._group(_frame(), 1)
    for name, hits in (("pump", [0, 0, 1, 1, 0, 1]), ("dump", [0, 0, 0, 1, 1, 2]),
                       ("either", [0, 0, 1, 1, 1, 2])):
        summary = result[name]
        bins = summary["bins"]
        assert [b["n"] for b in bins] == [1, 1, 1, 1, 1, 2]
        assert [b["hits"] for b in bins] == hits
        assert [b["mean_probability"] for b in bins] == [0, .05, .10, .20, .30, .75]
        assert summary["hits"] == sum(hits)
        assert summary["observed_frequency"] == sum(hits) / 7
        assert bins[-1]["observed_frequency"] == hits[-1] / 2
    direction = result["direction"]
    assert direction["tied"] == direction["flat"] == 1
    assert direction["observed_frequency"] == 5.5 / 7
    assert [b["n"] for b in direction["bins"]] == [1, 1, 1, 1, 3]
    assert [b["tied"] for b in direction["bins"]] == [1, 0, 0, 0, 0]
    assert [b["hits"] for b in direction["bins"]] == [.5, 1, 1, 1, 2]
    assert [b["mean_probability"] for b in direction["bins"]] == [.50, .55, .60, .65, .90]


def test_empty_bins_are_null_and_boundaries_are_never_rounded():
    frame = _frame().assign(prob_up=np.nextafter(.60, 0.))
    bins = tr._group(frame, 1)["direction"]["bins"]
    assert bins[1]["n"] == 7
    assert bins[2] == {"lower": .60, "upper": .65, "n": 0, "hits": 0, "tied": 0,
                       "mean_probability": None, "observed_frequency": None}


def test_simultaneous_risks_are_separate_from_direction_and_both_touches():
    frame = _frame().assign(
        prob_pump=[.01, .20, .19, .29, .15, .30, .29],
        prob_dump=[.03, .19, .20, .28, .15, .30, .31],
        prob_either=[.04, .26, .22, .50, .27, .49, .52],
    )
    series = tr._group(frame, 1)
    groups = series["warning_groups"]
    assert [x["n"] for x in groups.values()] == [2, 1, 1, 3]
    assert [x["also_either_warning"] for x in groups.values()] == [0, 0, 0, 2]
    assert groups["both"]["outcomes"] == {"neither": 0, "pump_only": 0, "dump_only": 1, "both": 2}
    assert groups["dump_only"]["outcomes"]["pump_only"] == 1
    assert series["single_touch"] == {
        "n": 3, "pump": 1, "dump": 2, "tied": 2, "higher_probability_correct": 1.,
    }


def test_quiet_period_uses_previous_grid_only_and_never_compresses_holes():
    frame = _frame()
    frame.index = pd.date_range("2021-01-31 22:00Z", periods=len(frame), freq="h")
    result = tr._group(frame, 1)
    assert {m: x["n"] for m, x in result["months"].items()} == {"2021-01": 2, "2021-02": 5}
    assert result["months"]["2021-02"]["either"] == {"events": 5, "alerts": 2, "hits": 2}
    prior = result["previous_hours"]
    assert set(prior) == {"1", "4", "24"}
    assert prior["1"]["quiet"]["n"] == 2
    assert prior["1"]["quiet"]["either"] == {"events": 1, "alerts": 0, "hits": 0}
    assert prior["1"]["unknown"]["n"] == 1
    assert prior["4"]["recent_move"]["n"] == 3
    assert prior["24"]["unknown"]["n"] == len(frame)
    gap = tr._group(frame.drop(frame.index[2]), 1)["previous_hours"]
    assert gap["1"]["unknown"]["n"] == 2
    assert gap["4"]["unknown"]["n"] == 6
    assert gap["1"]["quiet"]["either"]["events"] == 0
    for h, keys in ((4, {"4", "24"}), (24, {"24"})):
        series = tr._group(_frame(h), h)
        assert set(series["previous_hours"]) == keys
        for split in series["previous_hours"].values():
            assert sum(g["n"] for g in split.values()) == 7
            assert sum(g["either"]["events"] for g in split.values()) == 5


def test_standalone_json_checks_saved_predictions_and_keeps_series_separate(tmp_path):
    root = tmp_path / "artifacts/tide"
    root.mkdir(parents=True)
    rows = pd.concat([_frame(h).assign(asset=a) for a in ("btc", "market") for h in (1, 4, 24, 168)])
    rows.loc[(rows.asset == "market") & (rows.hours == 24), "prob_up"] = .5
    rows.to_parquet(root / "predictions.parquet")
    digest = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    report = dict(model="tide_v1", predictions_sha256=digest, start="2021-01-01", end="2021-03-01")
    (root / "evaluation.json").write_text(json.dumps(report))
    stdout = subprocess.check_output([sys.executable, "-B", tr.__file__, "--json"],
                                     text=True, cwd=tmp_path, env={**os.environ, "CANDLE_HOME": str(tmp_path)})
    assert stdout == json.dumps(tr.reliability(root), indent=2, allow_nan=False) + "\n"
    saved = json.loads(stdout)
    assert saved["predictions_sha256"] == digest
    assert "Post-hoc" in saved["purpose"]
    assert set(saved["assets"]) == {"btc", "market"}
    for asset, series in saved["assets"].items():
        assert set(series) == {"1", "4", "24"}
        for h, result in series.items():
            assert result["n"] == 7
            assert result["direction"]["tied"] == (7 if (asset, h) == ("market", "24") else 1)
    rows.assign(prob_up=.55).to_parquet(root / "predictions.parquet")
    with pytest.raises(ValueError, match="predictions_sha256"):
        tr.reliability(root)


@pytest.mark.parametrize(("column", "value", "error"), [
    ("price", np.inf, "price"), ("actual", np.nan, "price"), ("prob_up", np.nan, "probability"),
    ("prob_pump", -.01, "probability"), ("prob_dump", 1.01, "probability"),
    ("prob_either", 0., "either probability"), ("either", 0, "either outcome"),
    ("dump", 2, "outcome"), ("pump", np.nan, "outcome"), ("threshold", .05, "threshold"),
])
def test_invalid_rows_never_disappear_silently(column, value, error):
    with pytest.raises(ValueError, match=error):
        tr._group(_frame().assign(**{column: value}), 1)
