"""Live ledger: building records, appending, de-duplication, corrupted lines, empty state."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from candle.core import QUANTILE_LEVELS, ContractError, level_index
from candle.ledger import LEDGER_LEVELS, Ledger, make_record

from .helpers_pipeline import grid_quantiles, record_at


def test_make_record_holds_the_fixed_levels_as_log_returns_and_prices():
    q = {h: grid_quantiles(0.01 * h, 0.03 * np.sqrt(h)) for h in (1, 7, 30)}
    rec = make_record(
        issued_at="2026-12-11 02:05",
        origin="2026-12-11 01:00",
        origin_price=50_000.0,
        anchor_hour=1,
        quantiles=q,
        prob_up={1: 0.52, 7: 0.55, 30: 0.6},
        tool_version="0.1.0",
        model_versions={"garch": "1"},
        ensemble_as_of="2026-12-11 00:00",
        weights={1: {"garch": 1.0}, 7: {"garch": 1.0}, 30: {"garch": 1.0}},
    )
    assert rec["origin"] == "2026-12-11T01:00:00Z" and rec["issued_at"] == "2026-12-11T02:05:00Z"
    assert rec["levels"] == list(LEDGER_LEVELS)
    by_days = {row["days"]: row for row in rec["horizons"]}
    assert sorted(by_days) == [1, 7, 30]
    for h, row in by_days.items():
        assert row["target_time"] == (pd.Timestamp("2026-12-11 01:00", tz="UTC") + pd.Timedelta(days=h)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        expected = [q[h][level_index(level)] for level in LEDGER_LEVELS]
        np.testing.assert_allclose(row["log_return_quantiles"], expected, rtol=0, atol=0)
        np.testing.assert_allclose(row["price_quantiles"], 50_000.0 * np.exp(expected), rtol=1e-12)
    assert by_days[7]["prob_up"] == 0.55
    assert rec["weights"] == {"1": {"garch": 1.0}, "7": {"garch": 1.0}, "30": {"garch": 1.0}}
    json.dumps(rec)  # plain JSON, no numpy scalars


def test_make_record_keeps_a_missing_horizon_as_null():
    q = {1: grid_quantiles(0.0, 0.03), 7: np.full(len(QUANTILE_LEVELS), np.nan), 30: grid_quantiles(0.0, 0.15)}
    rec = make_record(
        issued_at="2026-12-11 02:05", origin="2026-12-11 01:00", origin_price=50_000.0, anchor_hour=1,
        quantiles=q, prob_up={1: 0.5, 7: float("nan"), 30: 0.5}, tool_version="0.1.0",
        model_versions={}, ensemble_as_of="2026-12-11 00:00", weights={},
    )
    row7 = next(r for r in rec["horizons"] if r["days"] == 7)
    assert row7["log_return_quantiles"] is None and row7["price_quantiles"] is None and row7["prob_up"] is None


def test_make_record_rejects_a_bad_price_or_crossed_quantiles():
    good = {1: grid_quantiles(0.0, 0.03)}
    with pytest.raises(ContractError, match="origin_price"):
        make_record(issued_at="2026-12-11", origin="2026-12-11", origin_price=0.0, anchor_hour=0,
                    quantiles=good, prob_up={1: 0.5}, tool_version="0.1.0", model_versions={},
                    ensemble_as_of="2026-12-11", weights={})
    with pytest.raises(ContractError, match="non-decreasing"):
        make_record(issued_at="2026-12-11", origin="2026-12-11", origin_price=1.0, anchor_hour=0,
                    quantiles={1: good[1][::-1]}, prob_up={1: 0.5}, tool_version="0.1.0", model_versions={},
                    ensemble_as_of="2026-12-11", weights={})


def test_an_empty_or_absent_ledger_reads_as_no_records(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    assert ledger.read() == [] and ledger.n_corrupt == 0
    (tmp_path / "ledger.jsonl").write_text("")
    assert ledger.read() == []


def test_append_writes_one_json_line_per_record_and_reads_back(tmp_path):
    ledger = Ledger(tmp_path / "sub" / "ledger.jsonl")
    a, b = record_at("2026-12-10 01:00"), record_at("2026-12-11 01:00")
    assert ledger.append(a) is True
    assert ledger.append(b) is True
    lines = (tmp_path / "sub" / "ledger.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0]) == a
    assert ledger.read() == [a, b]


def test_at_most_one_record_per_live_origin(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    first = record_at("2026-12-11 01:00", issued_at="2026-12-11 01:05")
    again = record_at("2026-12-11 01:00", issued_at="2026-12-11 01:40", shift=0.01)
    assert ledger.append(first) is True
    assert ledger.append(again) is False  # a re-run in the same hour issues nothing new
    assert ledger.read() == [first]
    assert ledger.has_origin("2026-12-11T01:00:00+00:00") and not ledger.has_origin("2026-12-11 02:00")


def test_corrupted_lines_are_skipped_and_counted(tmp_path, caplog):
    path = tmp_path / "ledger.jsonl"
    a, b = record_at("2026-12-09 01:00"), record_at("2026-12-10 01:00")
    path.write_text(
        json.dumps(a) + "\n"
        + "{not json\n"
        + json.dumps({"format": 1, "origin": "2026-12-09T05:00:00Z"}) + "\n"  # valid JSON, not a record
        + "\n"
        + json.dumps(b) + "\n"
    )
    ledger = Ledger(path)
    with caplog.at_level("WARNING", logger="candle.ledger"):
        assert ledger.read() == [a, b]
    assert ledger.n_corrupt == 2
    assert "line 2" in caplog.text and "line 3" in caplog.text


def test_a_torn_last_line_does_not_swallow_the_next_record(tmp_path):
    path = tmp_path / "ledger.jsonl"
    a, c = record_at("2026-12-09 01:00"), record_at("2026-12-11 01:00")
    path.write_text(json.dumps(a) + "\n" + json.dumps(record_at("2026-12-10 01:00"))[:40])  # crash mid-write
    ledger = Ledger(path)
    assert ledger.append(c) is True
    assert ledger.read() == [a, c] and ledger.n_corrupt == 1


def test_records_come_back_in_file_order_even_if_origins_are_not_sorted(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    late, early = record_at("2026-12-11 01:00"), record_at("2026-12-01 05:00")
    ledger.append(late)
    ledger.append(early)
    assert [r["origin"] for r in ledger.read()] == [late["origin"], early["origin"]]
