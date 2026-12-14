"""Synthetic archived readings and Tide issues. No provider, fitting or backfill."""
import json

import pandas as pd
import pytest

from candle.config import Settings
from candle.intelligence import SIGNALS, _archive
from candle.tide.context import evaluate_context
from candle.tide.forward import _issue
from candle.tide.frame import HOUR

from .helpers_features import hourly_table
from .test_tide_forward import T0, _fitted_snapshots, _panels, _snapshots

MIN = pd.Timedelta(minutes=1)


def _reading(settings, seen, *, source=None):
    stamp = (source if source is not None else seen).isoformat()
    item = {
        "status": "ok", "as_of": stamp, "checked_at": stamp,
        "expires_at": (seen + 15 * MIN).isoformat(), "values": {"imbalance": .1},
    }
    _archive(settings.artifacts_dir / "intelligence.jsonl",
             {"observed_at": seen.isoformat(), "signals": {"order_book": item}})


def _sample(tmp_path, issues=1, *, model="tide_v1"):
    settings, panels = Settings(tmp_path), _panels()
    settings.artifacts_dir.mkdir()
    with (settings.artifacts_dir / "tide.jsonl").open("w") as file:
        for i in range(issues):
            t = T0 + i * HOUR
            snapshots = _snapshots(panels, t, model)
            for row in snapshots["btc"]["horizons"]:
                row["prob_up"] = {4: .3, 24: .85}.get(row["hours"], .7)
            file.write(json.dumps(_issue(snapshots, t + 2 * MIN)) + "\n")
    bars = hourly_table(T0 - HOUR, panels["btc"].price.iloc[:50])
    return settings, bars


def test_empty_logs_and_context_without_issues_never_backfill(tmp_path):
    settings = Settings(tmp_path)
    bars = hourly_table(T0 - HOUR, [100., 101., 102.])
    result = evaluate_context(settings, bars, as_of=T0 + HOUR)
    assert not settings.artifacts_dir.exists()
    assert set(result["signals"]) == set(SIGNALS)
    assert result["observations"] == result["issued"] == 0
    _reading(settings, T0)
    result = evaluate_context(settings, bars, as_of=T0 + HOUR)
    assert result["observations"] == 1
    assert result["signals"]["order_book"]["eligible_hours"] == 0
    assert not (settings.artifacts_dir / "tide.jsonl").exists()
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_disjoint_utc_windows_actual_probabilities_and_flats(tmp_path):
    settings, bars = _sample(tmp_path, 25)
    for i in range(25):
        _reading(settings, T0 + i * HOUR)
    end = T0 + 24 * HOUR
    saved = {p: p.read_bytes() for p in settings.artifacts_dir.iterdir()}
    result = evaluate_context(settings, bars, as_of=end)
    assert result["issued"] == 24 and result["observations"] == 25
    assert result["signals"]["order_book"]["eligible_hours"] == 24
    rows = result["signals"]["order_book"]["horizons"]
    assert [(r["hours"], r["n"]) for r in rows] == [(1, 24), (4, 6), (24, 1)]
    # Two gains, one decline, then flat. The 4h and 24h grid endpoints are all 100.
    for row, expected in zip(rows, [(2 * .3**2 + 22 * .7**2) / 24, .3**2, .85**2], strict=True):
        assert row["base_brier"] == .25
        assert row["brier"] == pytest.approx(expected)
        assert row["delta_brier"] == pytest.approx(expected - .25)
    assert "even odds" in result["comparison"]
    assert result["signals"]["etf_flows"]["eligible_hours"] == 0
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    # A duplicate open at the cutoff is outside the scored range.
    assert evaluate_context(settings, pd.concat([bars, bars.loc[[end]]]), as_of=end) == result
    earlier = evaluate_context(settings, bars, as_of=end - MIN)["signals"]["order_book"]
    assert [r["n"] for r in earlier["horizons"]] == [23, 5, 0]
    assert earlier["horizons"][2]["delta_brier"] is None
    later = evaluate_context(settings, bars, as_of=end + 2 * MIN)["signals"]["order_book"]
    assert later["eligible_hours"] == 25 and later["horizons"] == rows
    assert saved == {p: p.read_bytes() for p in settings.artifacts_dir.iterdir()}


def test_receipt_after_origin_is_too_late_even_before_issue(tmp_path):
    settings, bars = _sample(tmp_path)
    _reading(settings, T0 + MIN, source=T0 - MIN)
    _reading(settings, T0 + 2 * HOUR)
    result = evaluate_context(settings, bars, as_of=T0 + HOUR)
    assert result["observations"] == result["issued"] == 1
    assert result["signals"]["order_book"]["eligible_hours"] == 0


def test_review_uses_latest_fit_visible_at_its_cutoff_and_excludes_other_fits(tmp_path):
    settings, bars = _sample(tmp_path, issues=0)
    panels = _panels()
    with (settings.artifacts_dir / "tide.jsonl").open("a") as file:
        for i, char in enumerate("aabb"):
            t = T0 + i * HOUR
            snap = _fitted_snapshots(panels, t, char * 64)
            file.write(json.dumps(_issue(snap, t + MIN)) + "\n")
            _reading(settings, t)
    earlier = evaluate_context(settings, bars, as_of=T0 + 2 * HOUR)
    assert earlier["issued"] == 2 and earlier["fit_sha256"] == "a" * 64 and earlier["other_fits"] == 0
    later = evaluate_context(settings, bars, as_of=T0 + 4 * HOUR)
    assert later["issued"] == 2 and later["fit_sha256"] == "b" * 64 and later["other_fits"] == 2
    assert later["signals"]["order_book"]["horizons"][0]["n"] == 2


@pytest.mark.parametrize("problem", ["gap", "bad_bar", "revised", "missing"])
def test_complete_windows_and_matching_reference_required(tmp_path, problem):
    settings, bars = _sample(tmp_path)
    _reading(settings, T0)
    if problem == "gap":
        bars = bars.drop(T0 + 2 * HOUR)
    elif problem == "bad_bar":
        bars.loc[T0 + 2 * HOUR, "volume"] = 0
    elif problem == "revised":
        bars.loc[T0 - HOUR, "close"] += .01
    else:
        bars = pd.DataFrame()
    summary = evaluate_context(settings, bars, as_of=T0 + 24 * HOUR)["signals"]["order_book"]
    eligible = int(problem in {"gap", "bad_bar"})
    assert summary["eligible_hours"] == eligible
    assert [r["n"] for r in summary["horizons"]] == [eligible, 0, 0]


def test_exclude_other_model_and_reject_mistimed_issue(tmp_path):
    settings, bars = _sample(tmp_path, model="other")
    _reading(settings, T0)
    assert evaluate_context(settings, bars, as_of=T0 + HOUR)["issued"] == 0
    path = settings.artifacts_dir / "tide.jsonl"
    row = json.loads(path.read_text())
    row.update(model="tide_v1", issued_at=(T0 + 6 * MIN).isoformat())
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="mistimed"):
        evaluate_context(settings, bars, as_of=T0 + HOUR)
