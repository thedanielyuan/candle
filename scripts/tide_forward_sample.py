"""Export the 23 scheduled Tide v1 issues and their elapsed outcomes as JSON.

Use --preview for a partial snapshot or --verify FILE to reconstruct a saved
sample offline. Exact forecasts come only from the local log, never a refit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from candle.tide.metrics import issued_summary

if __package__:
    from . import audit_tide_live as audit
else:
    import audit_tide_live as audit

START = pd.Timestamp("2026-12-13T18:00:00Z")
END = pd.Timestamp("2026-12-14T16:00:00Z")
LIMIT = pd.Timedelta(minutes=5)
# Pinned before the first hourly outcome, as recorded in forward-plan.md.
FIRST = "79a51ef274b5972ff0e1d2566e9dbfd31d3a8b9b102f459c0b20f1624f74baee"
# The same line after parsing and sorting keys, for copies reformatted by a JSON reader.
FIRST_CANONICAL = "3b1a201358f79ba1e8071d24fb80d185919f2ea8fbdfca5616c58fba9ba727bf"
RELEASE = {
    "fit_sha256": "1d0a4a70f70154f5d0c81ab26def028b11b0da35c721926da28acd2ba51abee8",
    "train_before": "2026-01-01T00:00:00Z",
    "backtest": {
        "model_sha256": "e59fc2ca15aaec2eb96db21160fdb7e058e64975764963d48fb1f6fd7e1012e9",
        "train_sha256": "9b238fa35beaabab40c16651a5ca3f4486f2d20bfb4b074383d745b681d773aa",
    },
}
FIELDS = ("median", "lo_80", "hi_80", "threshold", "prob_up", "baseline_up", "signal",
          *(f"{prefix}_{side}" for side in audit.SIDES for prefix in ("prob", "baseline", "warn")))


def _now():
    return pd.Timestamp.now(tz="UTC")


def _iso(t):
    return t.isoformat().replace("+00:00", "Z")


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _public(row):
    """Fail closed if the logger ever adds fields outside the published issue schema."""
    if set(row) != {"format", "model", "origin", "issued_at", "fit_sha256", "btc", "market"}:
        raise ValueError("Unexpected issue fields")
    for asset in ("btc", "market"):
        expected = {"price", "windows"} | ({"anchor_sha256"} if asset == "market" else set())
        if set(row[asset]) != expected or any(set(w) != set(FIELDS) for w in row[asset]["windows"].values()):
            raise ValueError("Unexpected forecast fields")


def _issues(home, now, supplied):
    if supplied is None:
        root = home / "artifacts"
        laws = audit._fit(root / "tide/fit.npz", RELEASE)
        lines = (root / "tide.jsonl").read_bytes().splitlines(keepends=True)
    else:
        laws = None
        lines = [(_json(row) + "\n").encode() for row in supplied]
    selected = {}
    previous = None
    for line in lines:
        row = json.loads(line)
        t = audit.checks._hour(row["origin"])
        if not START <= t <= min(now, END) or row["model"] != audit.MODEL:
            continue
        issued = audit._time(row["issued_at"])
        if not t <= issued <= t + LIMIT:
            raise ValueError("Issue outside the first five minutes")
        if issued > now:
            continue
        if previous is not None and t <= previous:
            raise ValueError("Duplicate or unordered issue")
        previous = t
        if row.get("fit_sha256") != RELEASE["fit_sha256"]:
            continue  # A different fit never fills a missing slot.
        _public(row)
        audit._validate(row, laws)
        if t == START and (_digest(row) != FIRST_CANONICAL
                           or supplied is None and hashlib.sha256(line).hexdigest() != FIRST):
            raise ValueError("First issue disagrees with the prospective plan")
        selected[t] = row
    if START not in selected:
        raise ValueError("Missing the first issue pinned in the prospective plan")
    return selected


def _scores(selected, paths, through, gaps, asset, h):
    pending, missing, rows, values = [], [], [], []
    for t, record in selected.items():
        origin, target = record["origin"], t + h * audit.HOUR
        if target > through:
            pending.append(origin)
            continue
        path = paths[origin][asset][:h]
        if len(path) != h or not np.isfinite(path).all():
            missing.append(origin)
            continue
        ref, w = record[asset]["price"], record[asset]["windows"][str(h)]
        if asset == "btc":
            high, low, actual = path[:, 0].max(), path[:, 1].min(), path[-1, 2]
        else:
            levels = 100 * path.cumprod()
            high, low, actual = levels.max(), levels.min(), levels[-1]
        actual, high, low = map(float, (actual, high, low))
        pump = high / ref >= 1 + w["threshold"] - 1e-14
        dump = low / ref <= 1 - w["threshold"] + 1e-14
        p, up = w["prob_up"], actual > ref
        rows.append({
            "origin": origin, "target": _iso(target), "actual": actual, "high": high, "low": low,
            "up": up, "direction_credit": .5 if p == .5 else int((p > .5) == up),
            "absolute_error": abs(actual - w["median"]), "no_change_error": abs(actual - ref),
            "covered_80": w["lo_80"] <= actual <= w["hi_80"],
            "pump": pump, "dump": dump, "either": pump or dump,
        })
        values.append(dict(w, price=ref, actual=actual, pump=pump, dump=dump))
    index = pd.DatetimeIndex([r["origin"] for r in rows], tz="UTC")
    table = pd.DataFrame(values, index=index, columns=[*FIELDS, "price", "actual", "pump", "dump"])
    scores = issued_summary(table)
    scores.update(hours=h, pending=len(pending), missing=len(missing))
    scores["either"].update(n=len(rows), pending=len(pending), missing=len(missing))
    # Check the same results independently from raw paths, without the scoring helpers.
    audit._window(list(selected.values()), paths, through, scores, asset, h)
    for side in audit.SIDES:
        scores[side]["misses"] = scores[side]["events"] - scores[side]["hits"]
    missed = sum(t + h * audit.HOUR <= through for t in gaps)
    return dict(scores, due_slots=len(rows) + len(missing) + missed, missed_issues=missed,
                missing_origins=missing, pending_origins=pending, outcomes=rows)


def _build(home, now, preview, supplied=None):
    if not preview and now < END:
        raise ValueError("Observation window still open. Use --preview.")
    selected = _issues(home, now, supplied)
    if not preview and END not in selected and now <= END + LIMIT:
        raise ValueError("Last issue may still arrive. Use --preview.")
    through = min(now.floor("h"), END)
    slots = pd.date_range(START, END, freq="h")
    gaps = [t for t in slots if t not in selected and now > t + LIMIT]
    paths = audit._raw(home, list(selected.values()), through)
    assets = {
        a: {str(h): _scores(selected, paths, through, gaps, a, h) for h in audit.BARRIERS}
        for a in ("btc", "market")
    }
    incomplete = gaps or any(s["missing"] for group in assets.values() for s in group.values())
    report = {
        "format": "tide-forward-sample/1", "model": audit.MODEL, "fit_sha256": RELEASE["fit_sha256"],
        "status": "preview" if preview else "fixed_with_gaps" if incomplete else "fixed",
        "preview_as_of": _iso(now) if preview else None, "first_line_sha256": FIRST,
        "start": _iso(START), "end": _iso(END), "outcomes_through": _iso(through),
        "scheduled": len(slots), "issued": len(selected), "missed_origins": [_iso(t) for t in gaps],
        "open_or_future_slots": len(slots) - len(gaps) - len(selected),
        "symbols": audit.SYMBOLS, "issues": list(selected.values()), "assets": assets,
        "measurement": "First issues within five minutes. BTC/USDT uses hourly highs and lows. "
                       "The equal-weight basket starts at 100, rebalances hourly and uses synchronized closes. "
                       "A flat close is non-up. Probability ties earn half credit. Both barriers can be hit.",
        "limits": "Local timestamps have no independent witness. Moves may precede delivery. "
                  "Four-hour windows overlap and the two markets are correlated. "
                  "This short observation cannot establish statistical confidence.",
    }
    return dict(report, sha256=_digest(report))


def export(home: Path, *, preview=False) -> dict:
    return _build(home, _now(), preview)


def verify(home: Path, bundle: dict, *, raw_only=False) -> dict:
    """Compare against the fixed time slice, ignoring every later watcher issue."""
    now = _now()
    preview = bundle["status"] == "preview"
    if preview:
        when = audit._time(bundle["preview_as_of"])
        if when > now:
            raise ValueError("Preview claims a future time")
        now = when
    rebuilt = _build(home, now, preview, bundle["issues"] if raw_only else None)
    if _digest(bundle) != _digest(rebuilt):
        raise ValueError("Sample disagrees with reconstructed issues, outcomes or scores")
    return {
        "verified": True, "status": rebuilt["status"], "issued": rebuilt["issued"],
        "missed_origins": rebuilt["missed_origins"], "sha256": rebuilt["sha256"],
        "checks": "Bundled issues against raw prices only. Original log and fitted parameters unchecked."
                  if raw_only else "Original log, pinned fit, raw prices, all outcomes and scores.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preview", action="store_true", help="Mark this incomplete observation as a preview")
    group.add_argument("--verify", type=Path, help="Check an existing JSON sample and print a short verdict")
    parser.add_argument("--raw-only", action="store_true", help="Verify without the original issue log or fit file")
    args = parser.parse_args()
    if args.raw_only and not args.verify:
        parser.error("--raw-only requires --verify FILE")
    root = Path(os.environ.get("CANDLE_HOME") or Path(__file__).resolve().parents[1]).expanduser()
    try:
        result = (verify(root, json.loads(args.verify.read_text()), raw_only=args.raw_only)
                  if args.verify else export(root, preview=args.preview))
        print(_json(result))
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
