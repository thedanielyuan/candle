"""Every starting hour must use the same fitted law, including after a data gap."""
import json
from statistics import median

import pytest

from candle.tide import replay
from candle.tide.frame import HOUR, SHORT
from scripts import tide_phases

from .test_tide_law import END, SPLIT, history, laws, raw


def test_every_offset_preserves_cutoff_and_recomputes_pooled_ratios(raw, monkeypatch):
    btc, basket = raw
    basket = basket | {"ADA": basket["ADA"].drop(index=SPLIT + 34 * 24 * HOUR)}
    primary = replay.verify(btc, basket, start=SPLIT, end=END, resamples=0)
    cutoffs = []
    learn = replay.learn

    def count_fits(btc, basket, cutoff):
        cutoffs.append(cutoff)
        return learn(btc, basket, cutoff)

    monkeypatch.setattr(replay, "learn", count_fits)
    report = tide_phases.sensitivity(btc, basket, primary, start=SPLIT, end=END)
    assert cutoffs == [SPLIT] and report["zero_offset_matches_primary"]
    assert "ci95" not in json.dumps(report, allow_nan=False)
    total = (END - SPLIT) // HOUR
    for asset in replay.ASSETS:
        for h in SHORT:
            saved = primary.report["assets"][asset][str(h)]
            block = report["assets"][asset][str(h)]
            offsets, pool, spread = block["offsets"], block["pooled"], block["spread"]
            assert [p["offset_hours"] for p in offsets] == list(range(h))
            assert [p["scheduled"] for p in offsets] == [(total - k) // h for k in range(h)]
            assert all(p["scheduled"] == p["n"] + p["skipped"] for p in offsets)
            assert offsets[0]["accuracy"] == saved["direction"]["accuracy"]
            assert offsets[0]["mae"] == saved["price"]["mae"]
            assert pool["overlapping"] == (h > 1)
            assert pool["scheduled"] == total - h + 1
            assert pool["n"] == sum(p["n"] for p in offsets)
            assert pool["skipped"] == sum(p["skipped"] for p in offsets)
            if asset == "market":
                assert pool["skipped"] > 0
            accuracy = [p["accuracy"] for p in offsets]
            assert spread["accuracy"] == dict(defined=h, min=min(accuracy), median=median(accuracy), max=max(accuracy))
            for metric in ("mae", "no_change_mae", "accuracy"):
                expected = sum(p["n"] * p[metric] for p in offsets) / pool["n"]
                assert pool[metric] == pytest.approx(expected)
            assert pool["signal"]["calls"] + pool["signal"]["abstentions"] == pool["n"]
            if h == 24:
                assert spread["signal"]["precision"]["defined"] == 0
                assert pool["signal"]["precision"] is None
            for side in tide_phases.SIDES:
                warning = pool[side]
                for key in ("events", "hits", "alerts", "misses", "false_alarms"):
                    assert warning[key] == sum(p[side][key] for p in offsets)
                for metric, count in (("precision", "alerts"), ("recall", "events")):
                    assert warning[metric] == (warning["hits"] / warning[count] if warning[count] else None)


def test_phase_zero_rejects_changed_rows_or_point_estimates(history, laws):
    law = laws["btc", 4]
    frame, n = replay._window(law, history["btc"], SPLIT, END)
    scores = replay._details(law, frame, n, resamples=0)
    rows = frame.assign(asset="btc", hours=4, deadline=frame.index + 4 * HOUR)
    report = {"assets": {"btc": {"4": scores}}}
    with pytest.raises(ValueError, match="offset zero"):
        tide_phases._check_primary(replay.Replay(report, rows.assign(median=1.)), law, frame, n)
    scores["pump"]["hits"] += 1
    with pytest.raises(ValueError, match="offset zero"):
        tide_phases._check_primary(replay.Replay(report, rows), law, frame, n)
