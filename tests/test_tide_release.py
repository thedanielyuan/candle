"""Optional offline release check against the locally saved test predictions and fitted arrays."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from candle import data
from candle.config import get_settings
from candle.tide import live, release, replay
from candle.tide.feeds import load_market
from candle.tide.frame import panels
from candle.tide.law import design
from candle.tide.weights import fitted
from scripts.audit_tide import audit


def test_release_comparison_matches_the_archive_and_reports_specific_differences():
    root = Path(__file__).resolve().parents[1] / "evidence" / "tide-v1"
    report = replay.saved_report(root)
    parameter_id = release.ORIGINAL["fit_sha256"]
    assert release.compare(report, parameter_id) == {"matches": True, "different": [], "notice": None}
    assert release.compare(report, "bad")["different"] == ["fit_sha256"]
    for key in release.ORIGINAL.keys() - {"fit_sha256"}:
        local = release.compare({**report, key: "changed"}, parameter_id)
        assert not local["matches"] and local["different"] == [key]
        assert local["notice"] and "local build" in local["notice"]


@pytest.mark.slow
def test_fitted_release_replays_every_saved_forecast_without_refitting(monkeypatch):
    settings = get_settings()
    directory = settings.artifacts_dir / "tide"
    if not all((directory / name).is_file() for name in
               ("fit.npz", "evaluation.json", "predictions.parquet", "checksums.json")):
        pytest.skip("Run candle backtest to build local release files")
    report = replay.saved_report(directory)
    assert audit(settings.home, directory)["verified"]
    assert report["model_sha256"] == replay.code_hash()
    assert report["evaluation_sha256"] == replay.code_hash("metrics", "replay")
    assert pd.Timestamp(report["start"]) == replay.CUTOFF and pd.Timestamp(report["end"]) == replay.END
    btc = data.load("btc_1h", settings)
    basket = load_market(settings.raw_dir)
    snapshots = panels(btc, basket, through=replay.END)
    rows = pd.read_parquet(directory / "predictions.parquet")

    def forbidden(*args, **kwargs):
        pytest.fail("Loading the release should not require training")

    monkeypatch.setattr(replay, "learn", forbidden)
    models, digest, reused = fitted(btc, basket, directory, save=False)
    assert reused
    published = settings.artifacts_dir / "live" / "forecast.json"
    if published.exists():
        current = json.loads(published.read_text())
        if current.get("model") == report["model"] and "fit_sha256" in current:
            assert current["fit_sha256"] == digest

    checked = 0
    with threadpool_limits(limits=1):
        for (asset, hours), law in models.items():
            assert pd.Timestamp(law.last_outcome) < replay.CUTOFF
            view = snapshots[asset]
            group = rows[(rows.asset == asset) & (rows.hours == hours)]
            estimates = law.predict(view, design(view, hours), group.index)
            pd.testing.assert_frame_equal(estimates, group[estimates.columns], check_exact=True, check_dtype=False)
            checked += len(estimates)
    assert checked == len(rows) > 0


@pytest.mark.slow
def test_live_command_matches_release_with_future_bars_physically_unavailable():
    """Compare single-origin production issues to the checked-in batch replay.

    Every call receives just the open-indexed bars that would have closed by
    that moment. The cases include the US and UK clock changes and the first,
    middle and last available grid point for each duration.
    """
    settings = get_settings()
    root = Path(__file__).resolve().parents[1] / "evidence" / "tide-v1"
    if not (settings.artifacts_dir / "tide" / "fit.npz").exists():
        pytest.skip("Run candle backtest to build the local release files")
    report = replay.saved_report(root)
    btc = data.load("btc_1h", settings)
    basket = load_market(settings.raw_dir)
    if report["data_sha256"] != replay.fingerprint(btc, basket, replay.END):
        pytest.skip("The exchange history differs from the original v1 data")

    # Even the parameter loader sees no bars closing on or after the split.
    def before(origin):
        return btc.loc[btc.index < origin], {s: f.loc[f.index < origin] for s, f in basket.items()}

    args = before(replay.CUTOFF - replay.HOUR)
    models, _, reused = fitted(*args, settings.artifacts_dir / "tide", save=False)
    assert reused
    rows = pd.read_parquet(root / "predictions.parquet")
    times = {pd.Timestamp(t, tz="UTC") for t in (
        "2026-03-08 07:00", "2026-03-29 01:00", "2026-10-25 01:00", "2026-11-01 06:00",
    )}
    for _, group in rows.groupby("hours"):
        origins = group.index.unique().sort_values()
        times.update((origins[0], origins[len(origins) // 2], origins[-1]))
    checked = {key: 0 for key in models}
    for instant in sorted(times):
        cut = before(instant)
        pair = live.issue(*cut, as_of=instant, laws=models)
        for observed in rows.loc[[instant]].itertuples():
            forecast = pair.snapshots[observed.asset]
            assert pd.Timestamp(forecast["origin"]) == instant
            assert forecast["origin_price"] == observed.price
            row = next(h for h in forecast["horizons"] if h["hours"] == observed.hours)
            assert pd.Timestamp(row["target_time"]) == observed.deadline
            for key in ("median", "lo_80", "hi_80", "lo_95", "hi_95", "prob_up",
                        "prob_pump", "prob_dump", "prob_either", "threshold"):
                assert row[key] == pytest.approx(getattr(observed, key), rel=1e-12, abs=1e-14)
            for key in ("signal", "warn_pump", "warn_dump", "warn_either"):
                assert row[key] == getattr(observed, key)
            for earlier in row["checkpoints"]:
                for side in ("pump", "dump", "either"):
                    key = "prob_" + side
                    expected = getattr(observed, key + f"_by_{earlier['hours']}h")
                    assert earlier[key] == pytest.approx(expected, rel=1e-12, abs=1e-14)
            checked[observed.asset, observed.hours] += 1
    assert min(checked.values()) >= 3
