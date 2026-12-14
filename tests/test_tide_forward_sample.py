"""Fixed prospective sample on synthetic bars and a temporary, synthetic fit."""
import hashlib
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from candle.tide.forward import _anchors
from scripts import tide_forward_sample as sample
from scripts.tide_forward_sample import END, START

from .helpers_features import hourly_table
from .test_audit_tide_live import _sample

HOUR = pd.Timedelta(hours=1)


def _write(path, records):
    path.write_text("".join(sample._json(r) + "\n" for r in records))


@pytest.fixture
def session(tmp_path, monkeypatch):
    root = _sample(tmp_path)
    live = json.loads((root / "live/forecast.json").read_text())
    monkeypatch.setattr(sample, "RELEASE", live)
    monkeypatch.setattr(sample, "_now", lambda: END + pd.Timedelta(seconds=45))
    raw = tmp_path / "data/raw"
    closes = np.resize([99., 100., 101., 99., 100., 103., 105., 106.], 32)
    btc = hourly_table(START - 2 * HOUR, closes)
    btc.loc[START, ["high", "low"]] = [101., 99.]
    btc.to_parquet(raw / "btc_1h.parquet")
    basket = {k: hourly_table(START - 2 * HOUR, closes * i) for i, k in enumerate(sample.audit.SYMBOLS, 1)}
    pd.concat(basket, names=["symbol", "time"]).to_parquet(raw / "tide/binance-spot-1h.parquet")
    path = root / "tide.jsonl"
    template = json.loads(path.read_text().splitlines()[0])
    grid = pd.date_range(START, END, freq="h")
    anchors = _anchors(basket, list(grid))
    records = []
    for i, t in enumerate(grid):
        r = deepcopy(template)
        elapsed = {1: 0, 2: 300}.get(i, 39.002049)
        r.update(origin=sample._iso(t), issued_at=sample._iso(t + pd.Timedelta(seconds=elapsed)))
        r["btc"]["price"] = float(btc.at[t - HOUR, "close"])
        r["market"]["anchor_sha256"] = anchors[t]
        records.append(r)
    _write(path, records)
    first = path.read_bytes().splitlines(keepends=True)[0]
    monkeypatch.setattr(sample, "FIRST", hashlib.sha256(first).hexdigest())
    monkeypatch.setattr(sample, "FIRST_CANONICAL", sample._digest(records[0]))
    # The exporter must never need a news-bearing live dashboard snapshot.
    (root / "live/forecast.json").write_text("private")
    return tmp_path, path, records


def test_full_sample_overlapping_four_hour_and_later_issues(session):
    home, path, records = session
    report = sample.export(home)
    assert report["status"] == "fixed" and report["issues"] == records
    assert report["scheduled"] == report["issued"] == 23 and report["open_or_future_slots"] == 0
    assert report["missed_origins"] == []
    for group in report["assets"].values():
        for h, n in ((1, 22), (4, 19), (24, 0), (168, 0), (720, 0)):
            s = group[str(h)]
            assert s["due_slots"] == s["n"] == len(s["outcomes"]) == n
            assert s["pending"] == len(s["pending_origins"]) == 23 - n
            assert s["missed_issues"] == s["missing"] == 0
        four = group["4"]["outcomes"]
        assert four[1]["origin"] < four[0]["target"]
        assert four[-1]["target"] == report["end"]
    one = report["assets"]["btc"]["1"]
    r = one["outcomes"][0]
    assert r["actual"] == 101 and r["direction_credit"] == 1 and r["covered_80"]
    assert r["absolute_error"] == pytest.approx(.6) and r["no_change_error"] == 1
    assert r["pump"] and r["dump"] and r["either"]
    assert one["either"]["hits"] == one["either"]["events"]
    assert one["dump"]["misses"] == one["dump"]["events"] > 0
    encoded = json.dumps(report, sort_keys=True, allow_nan=False)
    assert str(home) not in encoded and "private" not in encoded
    late = dict(records[-1], origin=sample._iso(END + HOUR), issued_at=sample._iso(END + HOUR))
    _write(path, [*records, late])
    assert sample.export(home) == report
    assert sample.verify(home, json.loads(encoded))["verified"]
    path.write_text("unavailable")
    (home / "artifacts/tide/fit.npz").write_text("unavailable")
    assert "unchecked" in sample.verify(home, json.loads(encoded), raw_only=True)["checks"]


def test_preview_is_distinct_and_uses_no_future_records(session, monkeypatch):
    home, _, _ = session
    monkeypatch.setattr(sample, "_now", lambda: START + pd.Timedelta(minutes=15))
    with pytest.raises(ValueError, match="still open"):
        sample.export(home)
    early = sample.export(home, preview=True)
    assert early["status"] == "preview" and early["issued"] == 1
    assert early["open_or_future_slots"] == 22 and not early["missed_origins"]
    assert early["assets"]["btc"]["1"]["n"] == 0
    monkeypatch.setattr(sample, "_now", lambda: END + HOUR)
    assert sample.verify(home, early)["status"] == "preview"
    early["status"] = "fixed"
    with pytest.raises(ValueError):
        sample.verify(home, early)


def test_missed_issues_missing_prices_and_pending_windows_are_distinct(session):
    home, path, records = session
    records[8]["fit_sha256"] = "0" * 64
    _write(path, records)
    btc = home / "data/raw/btc_1h.parquet"
    pd.read_parquet(btc).drop(START + 7 * HOUR).to_parquet(btc)
    report = sample.export(home)
    assert report["status"] == "fixed_with_gaps" and report["missed_origins"] == [records[8]["origin"]]
    assert "0" * 64 not in json.dumps(report)
    one, four = (report["assets"]["btc"][k] for k in ("1", "4"))
    assert (one["n"], one["missed_issues"], one["missing"], one["pending"]) == (20, 1, 1, 1)
    assert (four["n"], four["missed_issues"], four["missing"], four["pending"]) == (14, 1, 4, 4)
    assert report["assets"]["market"]["1"]["n"] == 21


def test_no_final_export_while_last_slot_can_still_arrive(session, monkeypatch):
    home, path, records = session
    _write(path, records[:-1])
    with pytest.raises(ValueError, match="may still arrive"):
        sample.export(home)
    monkeypatch.setattr(sample, "_now", lambda: END + sample.LIMIT + pd.Timedelta(nanoseconds=1))
    report = sample.export(home)
    assert report["status"] == "fixed_with_gaps" and report["missed_origins"] == [sample._iso(END)]
    assert report["assets"]["btc"]["1"]["missed_issues"] == 0


@pytest.mark.parametrize("damage", ["early", "late", "duplicate", "first", "btc", "anchor", "unexpected"])
def test_reject_invalid_or_changed_issues(session, damage):
    home, path, records = session
    if damage in ("early", "late"):
        delta = -pd.Timedelta("1ns") if damage == "early" else sample.LIMIT + pd.Timedelta("1ns")
        records[1]["issued_at"] = sample._iso(START + HOUR + delta)
    elif damage == "duplicate":
        records.insert(1, records[0])
    elif damage == "first":
        records[0]["btc"]["windows"]["4"]["median"] += .1
    elif damage == "btc":
        records[3]["btc"]["price"] += .1
    elif damage == "anchor":
        records[3]["market"]["anchor_sha256"] = "a" * 64
    else:
        records[3]["btc"]["windows"]["1"]["extra"] = "private"
    _write(path, records)
    with pytest.raises(ValueError):
        sample.export(home)


@pytest.mark.parametrize("damage", ["summary", "forecast", "row", "raw_price"])
def test_reconstruct_even_if_checksum_is_replaced(session, damage):
    home, _, _ = session
    report = sample.export(home)
    if damage == "summary":
        report["assets"]["market"]["4"]["mae"] += .15
    elif damage == "forecast":
        report["issues"][-1]["market"]["windows"]["720"]["median"] += .1
    elif damage == "row":
        report["assets"]["btc"]["1"]["outcomes"][0]["actual"] += .1
    else:
        path = home / "data/raw/btc_1h.parquet"
        frame = pd.read_parquet(path)
        frame.loc[START, "high"] += .1
        frame.to_parquet(path)
    report["sha256"] = sample._digest({k: v for k, v in report.items() if k != "sha256"})
    with pytest.raises(ValueError, match="disagrees"):
        sample.verify(home, report)
