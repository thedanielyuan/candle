"""Prospective scoring uses only the forecast as issued and paths complete by the given clock."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest

from candle.tide.feeds import SYMBOLS
from candle.tide.forward import record_and_score
from candle.tide.frame import BARRIERS, HOUR, Panel

T0 = pd.Timestamp("2024-01-01", tz="UTC")


def _panels():
    index = pd.date_range(T0, periods=725, freq="h")
    p = pd.Series(100.0, index=index)
    p.iloc[1:3] = [100.5, 98]
    high, low = p.copy(), p.copy()
    high.iloc[:2], low.iloc[:2] = [120, 101], [80, 99]
    basket = pd.Series(4.0, index=index)
    basket.iloc[1:3] = [3.96, 4.2]
    state = pd.DataFrame(index=index)
    return {
        "btc": Panel("btc", p, high, low, state, state),
        "market": Panel("market", basket, basket, basket, state, state),
    }


def _snapshots(panels, t=T0, model="tide_v1"):
    result = {}
    for asset, panel in panels.items():
        price = 100.0 if asset == "market" else float(panel.price.at[t])
        result[asset] = {
            "model": model, "origin": t.isoformat(), "origin_price": price,
            "horizons": [{
                "hours": h, "threshold": level, "target_time": (t + h * HOUR).isoformat(),
                "median": price + 0.4, "lo_80": price - 1, "hi_80": price + 1,
                "prob_up": 0.7, "baseline_up": 0.51, "signal": "Up",
                "prob_pump": 0.1, "baseline_pump": 0.12, "warn_pump": True,
                "prob_dump": 0.8, "baseline_dump": 0.13, "warn_dump": False,
            } for h, level in BARRIERS.items()],
        }
    return result


def _basket():
    opens = pd.date_range(T0 - 2 * HOUR, periods=6, freq="h")
    return {symbol: pd.DataFrame({"close": np.arange(6.) + 10 * i}, index=opens)
            for i, symbol in enumerate(SYMBOLS, 1)}


def _fitted_snapshots(panels, t=T0, digest="a" * 64):
    result = _snapshots(panels, t)
    for ref in result.values():
        ref["fit_sha256"] = digest
        for row in ref["horizons"]:
            row.update(warn_pump=False, warn_dump=True, prob_either=.82, warn_either=True,
                       baseline_either=.21, signal="Up" if row["hours"] <= 4 else "No clear signal")
    return result


@pytest.mark.parametrize(("field", "wrong"), [
    ("threshold", .025), ("prob_pump", .2), ("warn_pump", True), ("warn_dump", False),
    ("prob_either", .799), ("prob_either", .95), ("signal", "Down"),
])
def test_fit_identified_record_cannot_silently_change_the_rules(tmp_path, field, wrong):
    path, panels = tmp_path / "tide.jsonl", _panels()
    snapshots = _fitted_snapshots(panels)
    result = record_and_score(path, snapshots, panels, T0, basket=_basket())
    assert result["appended"] and not result["other_fits"]
    record = json.loads(path.read_text())
    record["btc"]["windows"]["1"][field] = wrong
    path.write_text(json.dumps(record) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid Tide log"):
        record_and_score(path, snapshots, panels, T0 + HOUR, record=False)
    assert path.read_bytes() == before


def test_basket_anchor_uses_just_the_eight_starting_closes(tmp_path):
    path, panels, basket = tmp_path / "tide.jsonl", _panels(), _basket()
    snapshots = _snapshots(panels)
    result = record_and_score(path, snapshots, panels, T0, basket=basket)
    assert result["appended"]
    original = path.read_bytes()
    digest = json.loads(original)["market"]["anchor_sha256"]
    assert len(digest) == 64 and bytes.fromhex(digest).hex() == digest

    def later():
        return record_and_score(path, snapshots, panels, T0 + 4 * HOUR, basket=basket, record=False)["assets"]

    # A changed earlier level or forming bar must not invalidate the opening quotes.
    basket = dict(reversed(basket.items()))
    basket["ADA"].loc[[T0 - 2 * HOUR, T0], "close"] *= 2
    rebased = panels["market"].price * 3
    panels["market"] = replace(panels["market"], price=rebased, high=rebased, low=rebased)
    assert later()["market"]["4"]["n"] == 1
    # Offset two components so the mean remains unchanged.
    basket["ADA"].at[T0 - HOUR, "close"] += 1
    basket["XRP"].at[T0 - HOUR, "close"] -= 1
    scores = later()
    for h in ("1", "4"):
        assert scores["market"][h]["n"] == 0 and scores["market"][h]["missing"] == 1
        assert scores["btc"][h]["n"] == 1
    assert scores["market"]["24"]["pending"] == 1 and not scores["market"]["24"]["missing"]
    basket = _basket()
    assert later()["market"]["1"]["n"] == 1
    basket["LINK"] = basket["LINK"].drop(T0 - HOUR)
    assert later()["market"]["1"]["missing"] == 1
    assert path.read_bytes() == original


def test_guarded_and_legacy_basket_records_coexist(tmp_path):
    path, panels, basket = tmp_path / "tide.jsonl", _panels(), _basket()
    snapshots = _snapshots(panels)
    record_and_score(path, snapshots, panels, T0)
    record_and_score(path, _snapshots(panels, T0 + HOUR), panels, T0 + HOUR, basket=basket)
    for source, count in ((basket, 2), (None, 1), ({}, 1)):
        assets = record_and_score(path, snapshots, panels, T0 + 2 * HOUR, basket=source, record=False)["assets"]
        assert assets["market"]["1"]["n"] == count and assets["market"]["1"]["missing"] == 2 - count
        assert assets["btc"]["1"]["n"] == 2
    lines = path.read_text().splitlines()
    second = json.loads(lines[1])
    second["market"]["anchor_sha256"] = "x" * 64
    path.write_text(lines[0] + "\n" + json.dumps(second) + "\n")
    with pytest.raises(ValueError, match="basket anchor digest"):
        record_and_score(path, snapshots, panels, T0 + 2 * HOUR, basket=basket, record=False)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_bad_component_close_blocks_new_pair(tmp_path, value):
    path, panels, basket = tmp_path / "tide.jsonl", _panels(), _basket()
    basket["ETH"].at[T0 - HOUR, "close"] = value
    result = record_and_score(path, _snapshots(panels), panels, T0, basket=basket)
    assert result["skipped_reason"] == "missing_origin" and not path.exists()


def test_first_pair_frozen_actual_touch_and_deadline(tmp_path):
    path, panels = tmp_path / "tide.jsonl", _panels()
    snaps = _snapshots(panels)
    issued = T0 + pd.Timedelta(minutes=5)
    first = record_and_score(path, snaps, panels, issued)
    original = path.read_bytes()
    assert first["appended"] and first["records"] == 1
    assert first["first_issued_at"] == first["last_issued_at"] == "2024-01-01T00:05:00Z"
    snaps["btc"]["horizons"][0].update(prob_up=0.1, warn_pump=False)
    assert record_and_score(path, snaps, panels, issued)["skipped_reason"] == "duplicate"
    before = record_and_score(path, snaps, panels, T0 + HOUR - pd.Timedelta("1ns"), record=False)
    assert before["assets"]["btc"]["1"]["pending"] == 1
    assert before["assets"]["btc"]["1"]["accuracy"] is None

    result = record_and_score(path, snaps, panels, T0 + HOUR, record=False)
    json.dumps(result, allow_nan=False)
    btc, market = (result["assets"][asset]["1"] for asset in ("btc", "market"))
    assert (btc["n"], btc["pending"], btc["missing"]) == (1, 0, 0)
    assert btc["accuracy"] == 1 and btc["brier"] == pytest.approx(0.09)
    assert btc["mae"] == pytest.approx(0.1) and btc["no_change_mae"] == 0.5
    assert btc["signal"]["precision"] == 1 and btc["coverage_80"] == 1
    assert btc["pump"]["events"] == btc["dump"]["events"] == 1
    assert btc["pump"]["hits"] == 1 and btc["dump"]["alerts"] == 0
    assert market["accuracy"] == 0 and market["mae"] == pytest.approx(1.4)
    assert market["dump"]["events"] == 1 and market["pump"]["false_alarms"] == 1
    assert result["assets"]["btc"]["4"]["pending"] == 1
    final = record_and_score(path, snaps, panels, T0 + 720 * HOUR, record=False)
    assert all(s["n"] == 1 for asset in final["assets"].values() for s in asset.values())
    assert original == path.read_bytes()


def test_skips_do_not_create_logs_or_fill_missed_hours(tmp_path):
    path, panels = tmp_path / "new" / "tide.jsonl", _panels()
    snaps = _snapshots(panels)
    for t, enabled, reason in [
        (T0, False, "disabled"),
        (T0 - HOUR, True, "future_origin"),
        (T0 + pd.Timedelta("300s") + pd.Timedelta("1ns"), True, "late"),
    ]:
        summary = record_and_score(path, snaps, panels, t, record=enabled)
        assert summary["skipped_reason"] == reason
        assert not summary["appended"] and summary["records"] == 0
    snaps["btc"]["origin_price"] += 1
    assert record_and_score(path, snaps, panels, T0)["skipped_reason"] == "reference_mismatch"
    panels["market"].price.at[T0] = np.nan
    assert record_and_score(path, snaps, panels, T0)["skipped_reason"] == "missing_origin"
    assert not path.parent.exists()


@pytest.mark.parametrize("invalid", [None, pd.NaT])
def test_missing_issue_time_cannot_create_an_unreadable_log(tmp_path, invalid):
    path, panels = tmp_path / "tide.jsonl", _panels()
    with pytest.raises(ValueError, match="missing Tide issue time"):
        record_and_score(path, _snapshots(panels), panels, invalid)
    assert not path.exists()


def test_overlapping_issues_count_separately_with_missing_or_revised_data(tmp_path):
    path, panels = tmp_path / "tide.jsonl", _panels()
    snaps = _snapshots(panels)
    record_and_score(path, snaps, panels, T0)
    record_and_score(path, _snapshots(panels, T0 + HOUR), panels, T0 + HOUR)
    earlier = record_and_score(path, snaps, panels, T0, record=False)
    assert earlier["records"] == 1  # Later issue is invisible to an as-of read.
    later = record_and_score(path, snaps, panels, T0 + 5 * HOUR, record=False)
    assert later["assets"]["btc"]["4"]["n"] == 2
    assert "overlap" in later["windows"] and "ci95" not in json.dumps(later)
    high = panels["btc"].high.copy()
    high.at[T0 + 2 * HOUR] = np.nan
    panels["btc"] = replace(panels["btc"], high=high)
    missing = record_and_score(path, snaps, panels, T0 + 5 * HOUR, record=False)
    assert missing["assets"]["btc"]["4"]["missing"] == 2
    assert missing["assets"]["btc"]["1"]["missing"] == 1
    assert missing["assets"]["market"]["4"]["n"] == 2
    panels["btc"].price.at[T0] = 101
    revised = record_and_score(path, snaps, panels, T0 + 5 * HOUR, record=False)
    assert revised["assets"]["btc"]["1"]["missing"] == 2


def test_log_separates_versions_and_rejects_out_of_order_insert(tmp_path):
    path, panels = tmp_path / "tide.jsonl", _panels()
    later = T0 + HOUR
    record_and_score(path, _snapshots(panels, later), panels, later)
    earlier = record_and_score(path, _snapshots(panels), panels, T0)
    assert earlier["skipped_reason"] == "out_of_order" and earlier["records"] == 0
    other = record_and_score(path, _snapshots(panels, later, "tide_v2"), panels, later)
    assert other["appended"] and other["records"] == 1
    assert len(path.read_text().splitlines()) == 2


def test_joint_forecast_is_optional_never_backfilled_and_counts_two_touches_once(tmp_path):
    path, panels = tmp_path / "tide.jsonl", _panels()
    record_and_score(path, _snapshots(panels), panels, T0)
    original = path.read_bytes()
    panels["btc"].high.iloc[2] = 105  # Low already below the lower level.
    current = _snapshots(panels, T0 + HOUR)
    for snapshot in current.values():
        for row in snapshot["horizons"]:
            row.update(prob_either=0.5, baseline_either=0.33, warn_either=True)
    before = record_and_score(path, current, panels, T0 + HOUR)["assets"]["btc"]["1"]
    assert before["n"] == 1 and before["either"]["n"] == 0
    assert before["either"]["pending"] == 1 and before["either"]["precision"] is None
    after = record_and_score(path, current, panels, T0 + 2 * HOUR, record=False)["assets"]["btc"]["1"]
    assert path.read_bytes().startswith(original)
    assert after["n"] == after["pump"]["events"] == after["dump"]["events"] == 2
    either = after["either"]
    assert either["n"] == either["alerts"] == either["events"] == either["hits"] == 1
    assert either["pending"] == either["missing"] == 0 and either["brier"] == 0.25


def test_concurrent_writers_save_one_whole_pair(tmp_path):
    path, panels = tmp_path / "tide.jsonl", _panels()
    snaps = _snapshots(panels)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(record_and_score, path, snaps, panels, T0) for _ in range(4)]
    assert sum(f.result()["appended"] for f in futures) == 1
    assert all(f.result()["records"] == 1 for f in futures)
    issue = json.loads(path.read_text())
    assert all(len(issue[a]["windows"]) == 5 for a in panels)


def test_failed_replacement_preserves_issued_bytes(tmp_path, monkeypatch):
    path, panels = tmp_path / "tide.jsonl", _panels()
    record_and_score(path, _snapshots(panels), panels, T0)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("injected write error")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="injected"):
        record_and_score(path, _snapshots(panels, T0 + HOUR), panels, T0 + HOUR)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_malformed_inputs_and_foreign_logs_never_get_overwritten(tmp_path):
    path, panels = tmp_path / "tide.jsonl", _panels()
    snaps = _snapshots(panels)
    snaps["btc"]["horizons"][0]["target_time"] = T0.isoformat()
    with pytest.raises(ValueError, match="horizon"):
        record_and_score(path, snaps, panels, T0)
    assert not path.exists()
    for name in ("shadow.jsonl", "ledger.jsonl", "tide.jsonl"):
        log = tmp_path / name
        log.write_bytes(b'{"origin":"unrelated log"}\n')
        with pytest.raises(ValueError, match="Tide"):
            record_and_score(log, _snapshots(panels), panels, T0)
        assert log.read_bytes() == b'{"origin":"unrelated log"}\n'
