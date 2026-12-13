"""Cross-check the published contest tables without reading historical bars."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from candle.lab import contest

REPORTS = Path(__file__).parents[1] / "docs/lab"
FROZEN = json.loads(Path(contest.__file__).with_name("selection.json").read_text())
MODELS = {"coin", "persistence", "v1", "v2", "boost", "sequence", "regime", "micro",
          "quantile", "barrier", "ensemble"}


def check_metrics(score, nonflat):
    n = score["n"]
    for key in ("accuracy", "brier", "logloss", "ece", "mae", "coverage", "risk_brier"):
        point, low, high = score[key]
        assert np.isfinite([point, low, high]).all()
        assert point >= 0 and 0 <= low <= high
        if key not in {"mae", "logloss"}:
            assert max(point, high) <= 1

    bands = score["bands"]
    assert len(bands) == 3
    assert sum(b["n"] for b in bands) == nonflat
    hits = 0
    for band, left, right in zip(bands, (.5, .55, .6), (.55, .6, 1.)):
        if band["n"]:
            assert left - 1e-12 <= band["confidence"] <= right
            hits += band["n"] * band["accuracy"][0]
        else:
            assert band["confidence"] is None and band["accuracy"] == [None] * 3
    assert hits / nonflat == pytest.approx(score["accuracy"][0])
    assert bands[-1]["n"] <= score["trades"] <= bands[-1]["n"] + n - nonflat
    assert (score["net"][0] is None) == (score["trades"] == 0)
    for side in ("pump", "dump"):
        alerts = score[side + "_alerts"]
        assert 0 <= alerts <= n
        hit, false = score[side + "_hit"], score[side + "_false"]
        if alerts:
            assert hit[0] + false[0] == pytest.approx(1.)
            assert hit[0] * alerts == pytest.approx(round(hit[0] * alerts))
        else:
            assert hit == false == [None] * 3
        for suffix in ("_fpr", "_recall"):
            assert 0 <= score[side + suffix][0] <= 1


@pytest.mark.parametrize("stage,partition", [
    ("development", ("2023-01-01", "2026-01-01")),
    ("test", ("2026-01-01", "2026-12-01")),
])
def test_declared_partitions_models_and_metrics(stage, partition):
    assert partition == (contest.DEV if stage == "development" else contest.TEST)
    start, stop = (pd.Timestamp(s, tz="UTC") for s in partition)
    results = json.loads((REPORTS / f"{stage}.json").read_text())
    assert results.keys() == FROZEN.keys() == {"1", "4", "24"}
    for h, result in results.items():
        step = pd.Timedelta(hours=int(h))
        assert pd.Timestamp(result["start"]) == start
        assert pd.Timestamp(result["end"]) == stop - 2 * step
        assert result["selection"] == FROZEN[h]
        scores = result["models"]
        assert scores.keys() == MODELS
        n = scores["coin"]["n"]
        assert 0 < result["nonflat"] <= n <= (stop - start) // step - 1
        assert scores["coin"]["brier"][0] == .25
        for score in scores.values():
            assert score["n"] == n
            check_metrics(score, result["nonflat"])
        if stage == "development":
            assert "challenge" not in result
            continue

        challenge = result["challenge"]
        assert challenge["n"] == n
        keys = {"direction": "brier", "risk": "risk_brier"}
        expected = {(k, b, t) for k in MODELS for b in ("coin", "v2") if k != b for t in keys}
        for row in challenge["comparisons"]:
            model, base, target = row["model"], row["baseline"], row["target"]
            expected.remove((model, base, target))
            metric = keys[target]
            diff = scores[model][metric][0] - scores[base][metric][0]
            assert row["delta"] == pytest.approx(diff, abs=1e-12)
        assert not expected
