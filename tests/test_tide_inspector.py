"""Regression tests for the offline holdout inspector. No external resources."""
from __future__ import annotations

import hashlib
import json
import re

import pandas as pd
import pytest

from candle.tide.replay import Replay, verify
from candle.tide.release import ORIGINAL
from scripts.inspect_tide import FIELDS, payload, read_sample, render

from .test_tide_law import END, SPLIT, raw


@pytest.fixture(scope="module")
def saved(raw):
    return verify(*raw, start=SPLIT, end=END, resamples=0)


def test_viewer_preserves_all_forecasts_and_unrounded_prices(saved, tmp_path):
    saved.save(tmp_path)
    html = render(tmp_path)
    assert "default-src 'none'" in html
    assert not re.search(r"<(?:script|link|img|iframe) [^>]*(?:src|href)=", html)
    assert "https://" not in html and "fetch(" not in html
    match = re.search(r'<script id="archive" type="application/json">(.+?)</script>', html)
    view = json.loads(match[1])
    assert view["count"] == len(saved.rows)
    assert view["fields"] == ["origin", *FIELDS]
    assert view["report"] == saved.report
    for (asset, hours), group in saved.rows.groupby(["asset", "hours"]):
        rows = view["data"][asset][str(hours)]
        assert len(rows) == len(group)
        assert [t for t, *_ in rows] == [int(t.timestamp()) for t in group.index]
        actual = pd.DataFrame([row[1:] for row in rows], columns=FIELDS, index=group.index)
        pd.testing.assert_frame_equal(actual, group[list(FIELDS)], check_exact=True, check_dtype=False)


def test_broken_artifacts_are_rejected_before_rendering(saved, tmp_path):
    with pytest.raises(FileNotFoundError):
        render(tmp_path)
    saved.save(tmp_path)
    (tmp_path / "predictions.parquet").write_bytes(b"not the original data")
    with pytest.raises(ValueError, match="damaged"):
        payload(tmp_path)


def test_inspector_checks_optional_minute_diagnostics_against_the_replay(saved, tmp_path):
    saved.save(tmp_path)
    measures = saved.report["assets"]["btc"]["1"]
    summary = {s: {
        "alerts": measures[s]["alerts"], "hits": measures[s]["hits"],
        "hits_with_5m_lead": measures[s]["hits"], "hits_in_first_minutes": {"1": 0, "5": 0, "15": 0},
    } for s in ("pump", "dump", "either")}
    diagnostic = {"predictions_sha256": saved.report["predictions_sha256"], "assets": {"btc": {"1": summary}}}
    path = tmp_path / "latency.json"
    path.write_text(json.dumps(diagnostic))
    assert payload(tmp_path)["timing"] == {"1": summary}
    summary["pump"]["hits_with_5m_lead"] += 1
    path.write_text(json.dumps(diagnostic))
    with pytest.raises(ValueError, match="disagree"):
        payload(tmp_path)
    diagnostic["predictions_sha256"] = "wrong"
    path.write_text(json.dumps(diagnostic))
    with pytest.raises(ValueError, match="different replay"):
        payload(tmp_path)


def test_optional_live_bundle_must_match_release_and_explicitly_label_previews(tmp_path):
    path = tmp_path / "forward-sample.json"
    replay = ORIGINAL["predictions_sha256"]
    fit = ORIGINAL["fit_sha256"]
    sample = {
        "format": "tide-forward-sample/1", "model": "tide_v1", "status": "preview",
        "fit_sha256": fit, "issued": 1, "issues": [{"fit_sha256": fit}],
    }

    def write():
        canonical = json.dumps(sample, sort_keys=True, separators=(",", ":")).encode()
        path.write_text(json.dumps(dict(sample, sha256=hashlib.sha256(canonical).hexdigest())))

    write()
    with pytest.raises(ValueError, match="partial"):
        read_sample(path, replay)
    assert read_sample(path, replay, preview=True)["issued"] == 1
    for status in ("fixed", "fixed_with_gaps"):
        sample["status"] = status
        write()
        assert read_sample(path, replay)["status"] == status
    with pytest.raises(ValueError, match="different release"):
        read_sample(path, "wrong digest")
    path.write_text(path.read_text().replace("tide_v1", "other"))
    with pytest.raises(ValueError, match="Damaged"):
        read_sample(path, replay)
    sample["issues"][0]["fit_sha256"] = "0" * 64
    write()
    with pytest.raises(ValueError, match="Inconsistent"):
        read_sample(path, replay)


@pytest.mark.parametrize("fault", ["count", "order", "empty", "threshold", "digest", "model"])
def test_mismatched_series_are_rejected_even_with_fresh_file_checksums(saved, tmp_path, fault):
    rows = saved.rows.copy()
    report = saved.report.copy()
    if fault == "count":
        rows = rows.iloc[1:]
    if fault == "order":
        rows = rows.iloc[::-1]
    if fault == "empty":
        rows.iloc[0, rows.columns.get_loc("median")] = float("nan")
    if fault == "threshold":
        rows.iloc[0, rows.columns.get_loc("threshold")] = .33
    report["predictions_sha256"] = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    if fault == "digest":
        report["predictions_sha256"] = "0" * 64
    if fault == "model":
        report["model"] = "other"
    Replay(report, rows).save(tmp_path)
    with pytest.raises(ValueError, match="Invalid series|Unexpected model"):
        payload(tmp_path)
