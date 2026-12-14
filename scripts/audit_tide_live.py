"""Independently check Tide's local issue log and the forward scores saved with its live snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

if __package__:
    from . import audit_tide as checks
else:
    import audit_tide as checks

HOUR, SYMBOLS, BARRIERS = checks.HOUR, checks.SYMBOLS, checks.BARRIERS
SIDES = ("pump", "dump", "either")
MODEL = "tide_v1"


def _time(value):
    t = pd.Timestamp(value)
    checks._check(t.tz is not None and not pd.isna(t), "issue timestamp")
    return t.tz_convert("UTC")


def _fit(path, live):
    """Recompute the parameter ID independently of the archive container."""
    sha = hashlib.sha256()
    with np.load(path, allow_pickle=False) as archive:
        for key in sorted(set(archive.files) - {"sha256"}):
            value = archive[key]
            sha.update(json.dumps([key, value.dtype.str, value.shape]).encode())
            sha.update(value.tobytes())
        checks._check(sha.hexdigest() == live["fit_sha256"] == archive["sha256"].tobytes().hex(), "fit ID")
        header = json.loads(archive["metadata"].tobytes())
    checks._fields(header["identity"], schema=1, model=MODEL, train_before=live["train_before"],
                   train_sha256=live["backtest"]["train_sha256"], model_sha256=live["backtest"]["model_sha256"])
    return header["laws"]


def _validate(row, laws):
    checks._fields(row, model=MODEL, format="tide-forward/1")
    checks._check(re.fullmatch("[a-f0-9]{64}", row["fit_sha256"]), "fit ID")
    for asset in ("btc", "market"):
        windows = row[asset]["windows"]
        checks._check(set(windows) == set(map(str, BARRIERS)), "horizons")
        for h, level in BARRIERS.items():
            w = windows[str(h)]
            checks._check(w["threshold"] == level, "barrier threshold")
            checks._check(0 < w["lo_80"] <= w["median"] <= w["hi_80"] < math.inf, "interval")
            for side in ("up", *SIDES):
                prob, prior = w["prob_" + side], w["baseline_" + side]
                checks._check(0 <= prob <= 1 and 0 <= prior <= 1, "probabilities")
                if laws is not None:
                    checks._check(prior == laws[f"{asset}_{h}"]["baseline_" + side], "fit baseline")
                if side != "up":
                    checks._check(w["warn_" + side] is (prob >= (.5 if side == "either" else .2)), "alert")
            a, b, u = (w["prob_" + k] for k in SIDES)
            checks._check(max(a, b) - 1e-12 <= u <= a + b + 1e-12, "joint probability")
            p = w["prob_up"]
            expected = "Up" if h <= 4 and p >= .6 else "Down" if h <= 4 and 1 - p >= .6 else "No clear signal"
            checks._fields(w, signal=expected)


def _records(path, live, laws):
    saved, fit = live["forward"], live["fit_sha256"]
    now = _time(live["issued_at"])
    origin = checks._hour(live["origin"])
    checks._check(origin == now.floor("h"), "snapshot clock")
    if saved["last_issued_at"]:
        last = _time(saved["last_issued_at"])
        # The outer timestamp is truncated to seconds. Only recover subsecond precision.
        checks._check(last.floor("s") <= now, "last issue after snapshot")
        now = max(now, last)
    current, other, later, previous = [], 0, 0, None
    for line in path.read_bytes().splitlines() if path.exists() else ():
        row = json.loads(line)
        t, issued = checks._hour(row["origin"]), _time(row["issued_at"])
        checks._check(t <= issued <= t + pd.Timedelta(minutes=5), "issue outside first five minutes")
        checks._check(previous is None or previous < t, "duplicate or unordered origin")
        previous = t
        same = row["fit_sha256"] == fit
        _validate(row, laws if same else None)
        if issued > now:
            later += 1
        elif same:
            current.append(row)
        else:
            other += 1
    checks._fields(saved, model=MODEL, records=len(current), other_fits=other,
                   first_issued_at=current[0]["issued_at"] if current else None,
                   last_issued_at=current[-1]["issued_at"] if current else None)
    checks._check(saved["appended"] is (saved["skipped_reason"] is None), "append status")
    checks._fields(live, origin_price=live["outlook"]["origin_price"])
    for asset, section in (("btc", "outlook"), ("market", "market_outlook")):
        snap = live[section]
        checks._fields(snap, fit_sha256=fit, model=MODEL, origin=live["origin"])
        if saved["appended"]:
            checks._check(current and _time(current[-1]["issued_at"]) == now, "snapshot issue")
            recorded = current[-1][asset]
            checks._fields(snap, origin_price=recorded["price"])
            windows = snap["horizons"] + (live["horizons"] if asset == "btc" else [])
            checks._check({w["hours"] for w in windows} == set(BARRIERS), "snapshot horizons")
            for w in windows:
                checks._check(checks._hour(w["target_time"]) == origin + w["hours"] * HOUR, "deadline")
                checks._fields(w, **recorded["windows"][str(w["hours"])])
    return now, current, other, later


def _raw(home, records, now):
    """Read only closed bars, retaining a hole if any constituent bar is invalid."""
    if not records:
        return {}
    raw = home / "data/raw"
    meta = raw / "btc_1h.meta.json"
    if meta.exists():
        checks._fields(json.loads(meta.read_text()), source="binance")
    start, end = checks._hour(records[0]["origin"]) - 2 * HOUR, now.floor("h")
    times = pd.date_range(start, end, freq="h", inclusive="left")
    filters = [("time", ">=", start.to_pydatetime()), ("time", "<", end.to_pydatetime())]

    def clean(frame):
        b = frame.reindex(times)
        valid = (np.isfinite(b).all(axis=1) & (b[["low", "volume", "quote_volume", "trades"]] > 0).all(axis=1)
                 & b.open.between(b.low, b.high) & b.close.between(b.low, b.high)
                 & b.taker_buy_volume.between(0, b.volume))
        return b.where(valid)

    btc = clean(pd.read_parquet(raw / "btc_1h.parquet", columns=checks.COLUMNS, filters=filters))
    market = pd.read_parquet(raw / "tide/binance-spot-1h.parquet", columns=checks.COLUMNS, filters=filters)
    coins = np.column_stack([clean(market.xs(k, level="symbol")).close for k in SYMBOLS])
    prefix = ("tide-forward/1:" + ",".join(SYMBOLS) + ":").encode()
    prices = btc[["high", "low", "close"]].to_numpy()
    gross = (coins[1:] / coins[:-1]).mean(axis=1)
    paths = {}
    for r in records:
        origin = checks._hour(r["origin"])
        i = times.get_loc(origin - HOUR)
        checks._check(math.isclose(prices[i, 2], r["btc"]["price"], rel_tol=1e-12), "BTC anchor")
        digest = hashlib.sha256(prefix + struct.pack("<q8d", origin.value, *coins[i])).hexdigest()
        checks._check(np.isfinite(coins[i]).all() and r["market"]["price"] == 100
                      and digest == r["market"]["anchor_sha256"], "basket anchor")
        # The synchronized index also needs a valid return ending at the origin.
        market_path = gross[i:i + 720] if np.isfinite(gross[i - 1]) else np.array([])
        paths[r["origin"]] = {"btc": prices[i + 1:i + 721], "market": market_path}
    return paths


def _window(records, paths, now, saved, asset, h):
    pending, scored = 0, []
    for r in records:
        if checks._hour(r["origin"]) + h * HOUR > now:
            pending += 1
            continue
        path = paths[r["origin"]][asset][:h]
        if len(path) != h or not np.isfinite(path).all():
            continue
        ref, w = r[asset]["price"], r[asset]["windows"][str(h)]
        if asset == "btc":
            high, low, actual = path[:, 0].max() / ref, path[:, 1].min() / ref, path[-1, 2]
        else:
            gains = np.cumprod(path)
            high, low, actual = gains.max(), gains.min(), 100 * gains[-1]
        pump, dump = high >= 1 + BARRIERS[h] - 1e-14, low <= 1 - BARRIERS[h] + 1e-14
        scored.append(dict(w, price=ref, actual=actual, pump=pump, dump=dump, either=pump or dump))

    n = len(scored)
    def column(name):
        return np.array([s[name] for s in scored], dtype=float)

    def mean(x):
        return float(x.mean()) if n else None

    y, ref, p = column("actual"), column("price"), column("prob_up")
    higher = y > ref
    error = abs(y - column("median"))
    result = {"hours": h, "n": n, "pending": pending, "missing": len(records) - pending - n,
              "accuracy": mean(np.where(p == .5, .5, (p > .5) == higher)), "mae": mean(error)}
    checks._fields(saved, **result, always_up=mean(higher), brier=mean((p - higher)**2),
                   no_change_mae=mean(abs(y - ref)), mape=mean(error / y),
                   coverage_80=mean((column("lo_80") <= y) & (y <= column("hi_80"))))
    calls = [s for s in scored if s["signal"] != "No clear signal"]
    hits = sum((s["signal"] == "Up") == (s["actual"] > s["price"]) for s in calls)
    checks._fields(saved["signal"], calls=len(calls), hits=hits, coverage=checks._ratio(len(calls), n),
                   precision=checks._ratio(hits, len(calls)))
    for side in SIDES:
        event, alert = column(side), column("warn_" + side)
        events, alerts, hits = int(event.sum()), int(alert.sum()), int(event @ alert)
        checks._fields(saved[side], events=events, alerts=alerts, hits=hits, false_alarms=alerts - hits,
                       precision=checks._ratio(hits, alerts), recall=checks._ratio(hits, events),
                       brier=mean((column("prob_" + side) - event)**2))
        result[side] = {"alerts": alerts, "hits": hits, "misses": events - hits}
    checks._fields(saved["either"], n=n, pending=pending, missing=result["missing"])
    return result


def audit(home: Path) -> dict:
    root = home / "artifacts"
    live = json.loads((root / "live/forecast.json").read_text())
    checks._fields(live, model=MODEL, format=1)
    laws = _fit(root / "tide/fit.npz", live)
    now, records, other, later = _records(root / "tide.jsonl", live, laws)
    paths = _raw(home, records, now)
    assets = {}
    for asset in ("btc", "market"):
        saved = live["forward"]["assets"][asset]
        assets[asset] = {str(h): _window(records, paths, now, saved[str(h)], asset, h) for h in BARRIERS}
    return {
        "verified": True, "model": MODEL, "fit_sha256": live["fit_sha256"], "as_of": now.isoformat(),
        "records": len(records), "other_fits": other, "later_issues": later, "assets": assets,
        "limits": "Local files and timestamps cannot establish an independently witnessed live trial. "
                  "Hourly issues above 1h can overlap. No confidence intervals.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit compact JSON (the default)")
    parser.parse_args()
    root = Path(os.environ.get("CANDLE_HOME") or Path(__file__).resolve().parents[1]).expanduser()
    try:
        print(json.dumps(audit(root), allow_nan=False, separators=(",", ":")))
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
