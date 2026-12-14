"""Synthetic prospective records. The check itself uses no Candle imports or writes."""
import json

import numpy as np
import pandas as pd
import pytest

from candle.tide.forward import record_and_score
from candle.tide.frame import BARRIERS, HOUR, panels
from candle.tide.weights import _digest
from scripts import audit_tide_live as auditor

from .helpers_features import hourly_table
from .test_tide_forward import T0, _snapshots


def _sample(home, *, gap=False, empty=False):
    raw, artifacts = home / "data/raw", home / "artifacts"
    for directory in (raw / "tide", artifacts / "live", artifacts / "tide"):
        directory.mkdir(parents=True)
    start = T0 - 2 * HOUR
    btc = hourly_table(start, [99., 100., 101., 99., 100., 103., 105., 106., 103.])
    btc.loc[T0, ["high", "low"]] = [101., 99.]  # A single hour touches both thresholds.
    basket = {k: hourly_table(start, btc.close * i) for i, k in enumerate(auditor.SYMBOLS, 1)}
    if gap:
        btc = btc.drop(T0 + 2 * HOUR)
        basket["ADA"] = basket["ADA"].drop(T0 + 2 * HOUR)
    btc.to_parquet(raw / "btc_1h.parquet")
    pd.concat(basket, names=["symbol", "time"]).to_parquet(raw / "tide/binance-spot-1h.parquet")
    view = panels(btc, basket, start=start, through=T0 + 7 * HOUR)

    identity = {"model": "tide_v1", "schema": 1, "train_before": "2023-12-31T00:00:00Z",
                "train_sha256": "a" * 64, "model_sha256": "b" * 64}
    priors = {"baseline_up": .51, "baseline_pump": .12, "baseline_dump": .13, "baseline_either": .2}
    laws = {f"{asset}_{h}": priors for asset in view for h in BARRIERS}
    metadata = json.dumps({"identity": identity, "laws": laws})
    params = {"metadata": np.frombuffer(metadata.encode(), dtype=np.uint8), "parameter": np.arange(5.)}
    fit = _digest(params)
    np.savez(artifacts / "tide/fit.npz", **params, sha256=np.frombuffer(bytes.fromhex(fit), dtype=np.uint8))

    for i in ([5] if empty else [0, 5]):
        t = T0 + i * HOUR
        snapshots = _snapshots(view, t)
        for asset, snap in snapshots.items():
            snap.update(fit_sha256=fit)
            for w in snap["horizons"]:
                if asset == "market":
                    # Avoid a machine-precision tie between separately compounded indices.
                    w["hi_80"] += .5
                w.update(prob_pump=.45, prob_dump=.1, warn_pump=True, warn_dump=False, prob_either=.5,
                         warn_either=True, baseline_either=.2, signal="Up" if w["hours"] <= 4 else "No clear signal")
        issued = t + pd.Timedelta(seconds=61, nanoseconds=321512345)
        if empty:
            issued += pd.Timedelta(minutes=6)
        scores = record_and_score(artifacts / "tide.jsonl", snapshots, view, issued, basket=basket)
    windows = snapshots["btc"]["horizons"]
    live = {
        "format": 1, "model": "tide_v1", "fit_sha256": fit, "train_before": identity["train_before"],
        "backtest": identity, "origin": t.isoformat(), "issued_at": issued.floor("s").isoformat(),
        "origin_price": snapshots["btc"]["origin_price"], "forward": scores,
        "outlook": dict(snapshots["btc"], horizons=windows[:3]), "horizons": windows[2:],
        "market_outlook": snapshots["market"],
    }
    (artifacts / "live/forecast.json").write_text(json.dumps(live))
    return artifacts


def test_empty_log_is_read_only(tmp_path):
    artifacts = _sample(tmp_path, empty=True)
    result = auditor.audit(tmp_path)
    assert result["verified"] and result["records"] == 0
    assert result["assets"]["btc"]["1"]["accuracy"] is None
    assert not (artifacts / "tide.jsonl").exists()


@pytest.mark.parametrize("gap", [False, True])
def test_snapshot_cutoff_fractional_issue_and_complete_windows(tmp_path, gap):
    _sample(tmp_path, gap=gap)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = auditor.audit(tmp_path)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["records"] == 2 and "321512345" in result["as_of"]
    for asset, scores in result["assets"].items():
        assert scores["1"]["n"] == scores["1"]["pending"] == 1
        assert scores["1"]["accuracy"] == 1 and scores["1"]["mae"] == pytest.approx(.6)
        assert scores["1"]["either"] == {"hits": 1, "misses": 0, "alerts": 1}
        assert scores["1"]["pump"]["hits"] == 1
        assert scores["1"]["dump"]["misses"] == int(asset == "btc")
        assert scores["4"]["missing"] == int(gap)
        assert scores["4"]["n"] == int(not gap)
        assert scores["24"]["pending"] == 2


def test_other_fits_and_issues_after_snapshot_are_never_scored(tmp_path):
    artifacts = _sample(tmp_path)
    ledger, snapshot = artifacts / "tide.jsonl", artifacts / "live/forecast.json"
    first, last = map(json.loads, ledger.read_text().splitlines())
    other = dict(first, origin=(T0 + HOUR).isoformat(), issued_at=(T0 + HOUR).isoformat(), fit_sha256="0" * 64)
    later = dict(last, origin=(T0 + 6 * HOUR).isoformat(), issued_at=(T0 + 6 * HOUR).isoformat())
    ledger.write_text("".join(json.dumps(r) + "\n" for r in (first, other, last, later)))
    live = json.loads(snapshot.read_text())
    live["forward"]["other_fits"] = 1
    snapshot.write_text(json.dumps(live))
    result = auditor.audit(tmp_path)
    assert (result["records"], result["other_fits"], result["later_issues"]) == (2, 1, 1)


@pytest.mark.parametrize("seconds", [0, 300])
def test_both_ends_of_the_on_time_interval_are_inclusive(tmp_path, seconds):
    artifacts = _sample(tmp_path)
    ledger, snapshot = artifacts / "tide.jsonl", artifacts / "live/forecast.json"
    first, last = map(json.loads, ledger.read_text().splitlines())
    live = json.loads(snapshot.read_text())
    first["issued_at"] = (T0 + pd.Timedelta(seconds=seconds)).isoformat()
    live["forward"]["first_issued_at"] = first["issued_at"]
    ledger.write_text(json.dumps(first) + "\n" + json.dumps(last))
    snapshot.write_text(json.dumps(live))
    assert auditor.audit(tmp_path)["records"] == 2


@pytest.mark.parametrize("fault", ["early", "late", "order", "model", "fit", "threshold", "alert",
                                   "btc", "market", "archive", "metric", "pending", "issue", "last",
                                   "coverage", "deadline", "snapshot_price"])
def test_tampering_cannot_silently_pass(tmp_path, fault):
    artifacts = _sample(tmp_path)
    ledger, snapshot = artifacts / "tide.jsonl", artifacts / "live/forecast.json"
    first, last = map(json.loads, ledger.read_text().splitlines())
    live = json.loads(snapshot.read_text())
    if fault in ("early", "late"):
        delta = pd.Timedelta(minutes=5, nanoseconds=1) if fault == "late" else pd.Timedelta(nanoseconds=-1)
        first["issued_at"] = (T0 + delta).isoformat()
    elif fault == "order":
        first = last
    elif fault == "model":
        first["model"] = "other"
    elif fault == "fit":
        last["fit_sha256"] = "0" * 64
    elif fault == "threshold":
        first["btc"]["windows"]["1"]["threshold"] = .03
    elif fault == "alert":
        first["market"]["windows"]["1"]["warn_dump"] = True
    elif fault == "btc":
        first["btc"]["price"] += .01
    elif fault == "market":
        first["market"]["anchor_sha256"] = "0" * 64
    elif fault == "archive":
        path = artifacts / "tide/fit.npz"
        with np.load(path) as fit:
            params = dict(fit)
        params["parameter"][0] += 1.
        np.savez(path, **params)
    elif fault == "metric":
        live["forward"]["assets"]["btc"]["1"]["dump"]["events"] = 0
    elif fault == "pending":
        live["forward"]["assets"]["market"]["4"]["pending"] = 0
    elif fault == "issue":
        last["btc"]["windows"]["1"]["median"] += .01
    elif fault == "coverage":
        live["forward"]["assets"]["market"]["1"]["coverage_80"] = 0.
    elif fault == "deadline":
        live["outlook"]["horizons"][0]["target_time"] = T0.isoformat()
    elif fault == "snapshot_price":
        live["origin_price"] *= 1.5
    else:
        live["forward"]["last_issued_at"] = (T0 + 6 * HOUR).isoformat()
    ledger.write_text(json.dumps(first) + "\n" + json.dumps(last))
    snapshot.write_text(json.dumps(live))
    with pytest.raises(ValueError):
        auditor.audit(tmp_path)
