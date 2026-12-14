"""Challenge the independent verifier with an actual replay on synthetic source bars."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from candle.tide.replay import verify
from scripts import audit_tide


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    home = tmp_path_factory.mktemp("audit")
    raw = home / "data/raw"
    (raw / "tide").mkdir(parents=True)
    start = pd.Timestamp("2021-11-01", tz="UTC")
    end = start + pd.Timedelta(days=65)
    index = pd.date_range(audit_tide.BEGIN, end, freq="h", name="time")
    rng = np.random.default_rng(801)
    common = rng.normal(0, .006, len(index))

    def bars(initial):
        close = initial * np.exp((common + rng.normal(0, .003, len(index))).cumsum())
        opening = np.r_[initial, close[:-1]]
        volume = rng.lognormal(5, .6, len(index))
        return pd.DataFrame({
            "open": opening, "close": close, "high": np.maximum(close, opening) * 1.003,
            "low": np.minimum(close, opening) * .997, "volume": volume,
            "quote_volume": volume * (opening + close) / 2, "trades": rng.integers(10, 500, len(index)),
            "taker_buy_volume": volume * rng.uniform(.2, .8, len(index)),
        }, index=index)

    btc = bars(32000)
    basket = {symbol: bars(i + 1) for i, symbol in enumerate(audit_tide.SYMBOLS)}
    # One missing constituent invalidates some paths and trailing reference rates.
    basket["ADA"] = basket["ADA"].drop(start + pd.Timedelta(hours=880))
    btc.to_parquet(raw / "btc_1h.parquet")
    pd.concat(basket, names=["symbol", "time"]).to_parquet(raw / "tide/binance-spot-1h.parquet")
    verify(btc, basket, start=start, end=end, resamples=0).save(home / "artifacts/tide")
    return home


def test_standalone_cli_honors_candle_home_and_checks_gapped_windows(sample, tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(Path(audit_tide.__file__).resolve()), "--json"], cwd=tmp_path,
        env={**os.environ, "CANDLE_HOME": str(sample)}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["verified"] and report["rows"] > 1000 and report["skipped"] > 0
    assert report["rows"] + report["skipped"] == 2 * sum(65 * 24 // h for h in audit_tide.BARRIERS)


@pytest.mark.parametrize(("change", "message"), [
    ("stale_predictions", "predictions_sha256"),
    ("training_data", "train_sha256"),
    ("train_overlap", "training cutoff"),
    ("deadline", "deadlines"),
    ("off_grid", "origin grid"),
    ("omitted", "unexplained missing forecast"),
    ("market_close", "raw price path"),
    ("alert", "warn_either"),
    ("joint_label", "either"),
    ("checkpoint", "pump_by_1h"),
    ("missing_checkpoint", "checkpoint hours"),
    ("recent", "recent rate"),
    ("direction", "accuracy"),
    ("baseline_mae", "no_change_mae"),
    ("coverage", "coverage_80"),
    ("brier", "brier"),
])
def test_rejects_corrupt_reports_and_rows_even_with_refreshed_hash(sample, tmp_path, change, message):
    root = sample / "artifacts/tide"
    rows = pd.read_parquet(root / "predictions.parquet")
    report = json.loads((root / "evaluation.json").read_text())
    btc = report["assets"]["btc"]["4"]
    i = np.flatnonzero((rows.asset == "btc") & (rows.hours == 4))[0]
    if change == "stale_predictions":
        rows.iat[i, rows.columns.get_loc("median")] += 1
    elif change == "training_data":
        report["train_sha256"] = "0" * 64
    elif change == "train_overlap":
        btc["last_train_outcome"] = report["start"]
    elif change == "deadline":
        rows.iat[i, rows.columns.get_loc("deadline")] += pd.Timedelta(hours=1)
    elif change == "off_grid":
        stamps = rows.index.to_list()
        stamps[i] += pd.Timedelta(hours=1)
        rows.index = pd.DatetimeIndex(stamps, name="origin")
    elif change == "omitted":
        rows = rows.iloc[np.arange(len(rows)) != i + 1]
        btc["n"] -= 1
        btc["skipped"] += 1
    elif change == "market_close":
        rows.loc[rows.asset == "market", "actual"] += .1
    elif change in ("alert", "joint_label", "checkpoint"):
        key = {"alert": "warn_either", "joint_label": "either", "checkpoint": "pump_by_1h"}[change]
        j = rows.columns.get_loc(key)
        rows.iat[i, j] = not rows.iat[i, j]
    elif change == "direction":
        btc["direction"]["accuracy"] += .01
    elif change == "missing_checkpoint":
        del btc["pump"]["by_hours"]["1"]
    elif change == "recent":
        rows.iat[i, rows.columns.get_loc("recent_pump")] += .05
    elif change == "baseline_mae":
        btc["price"]["no_change_mae"] += 1
    elif change == "coverage":
        btc["price"]["coverage_80"] += .02
    else:
        btc["pump"]["brier"] += .01
    if change != "stale_predictions":
        report["predictions_sha256"] = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    rows.to_parquet(tmp_path / "predictions.parquet")
    (tmp_path / "evaluation.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match=message):
        audit_tide.audit(sample, tmp_path)
