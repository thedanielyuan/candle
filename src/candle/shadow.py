"""Forward-only evaluation of issued hourly forecasts, separate from the daily ledger.

The first timely issue per (model, origin) wins.  Touches use whole hourly
candles, so a hit in the first five minutes may precede publication.  No
historical predictions or backtest scores are imported into this record.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from .core import check_time_index, utc_timestamp
from .data.validate import iso
from .direction import CONFIDENCE, reliability
from .intraday import WINDOWS

log = logging.getLogger(__name__)
_HOUR = pd.Timedelta(hours=1)
_GRACE = pd.Timedelta(minutes=5)
_HOURS = tuple(h for h, _ in WINDOWS)
_DIRECTION = ("prob_up", "baseline_up", "reversal_up", "signal", "lo_80", "hi_80")
_BANDS = ("baseline_lo_80", "baseline_hi_80")
_TOUCH = ("prob_pump", "prob_dump", "baseline_pump", "baseline_dump", "pump_price", "dump_price")


def _number(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def _delay(origin: pd.Timestamp, issued: pd.Timestamp) -> str | None:
    if issued < origin:
        return "Forecast origin is in the future."
    if issued - origin > _GRACE:
        return "Forecast issued more than five minutes after the hourly close."
    return None


def _validate(rec: dict) -> None:
    if not isinstance(rec, dict) or rec["format"] != 1:
        raise ValueError("unknown format")
    if not all(isinstance(rec[k], str) for k in ("origin", "issued_at")):
        raise ValueError("invalid timestamps")
    origin, issued = utc_timestamp(rec["origin"]), utc_timestamp(rec["issued_at"])
    if pd.isna(issued) or origin != origin.floor("h") or _delay(origin, issued):
        raise ValueError("invalid issue time")
    price = rec["origin_price"]
    if not _number(price) or price <= 0:
        raise ValueError("invalid origin price")
    if not all(isinstance(rec[k], str) and rec[k] for k in ("model", "regime")):
        raise ValueError("missing model or regime")
    if not rec["horizons"] and not rec["intraday"]:
        raise ValueError("empty record")
    for name, keys in (("horizons", _DIRECTION), ("intraday", _TOUCH)):
        seen = set()
        if not isinstance(rec[name], list):
            raise ValueError("invalid horizon list")
        for row in rec[name]:
            h = row["hours"]
            if type(h) is not int or h not in _HOURS or h in seen:
                raise ValueError("invalid or duplicate horizon")
            seen.add(h)
            if utc_timestamp(row["target_time"]) != origin + h * _HOUR:
                raise ValueError("invalid target")
            for key in keys:
                if key.startswith(("prob_", "baseline_")) and not (_number(row[key]) and 0 <= row[key] <= 1):
                    raise ValueError(f"invalid {key}")
            if name == "horizons":
                if type(row["reversal_up"]) is not bool or not isinstance(row["signal"], str):
                    raise ValueError("invalid direction")
                lo, hi = row["lo_80"], row["hi_80"]
                if any(k in row for k in _BANDS):
                    a, b = (row[k] for k in _BANDS)
                    if not (_number(a) and _number(b) and 0 < a <= b):
                        raise ValueError("invalid baseline range")
            else:
                lo, hi = row["dump_price"], row["pump_price"]
            if not (_number(lo) and _number(hi) and 0 < lo <= hi):
                raise ValueError("invalid price range")


def _record(direction: dict | None, intraday: dict | None, issued: pd.Timestamp) -> dict:
    source = direction or intraday
    origin = utc_timestamp(source["origin"])
    price = source["origin_price"]
    if intraday and (utc_timestamp(intraday["origin"]) != origin or intraday["origin_price"] != price):
        intraday = None  # Never attach a path forecast from another origin.

    def compact(forecast, keys):
        return [
            {k: r[k] for k in ("hours", "target_time", *keys) if k in r}
            for r in (forecast or {}).get("horizons", [])
        ]

    rec = {
        "format": 1, "issued_at": iso(issued), "origin": iso(origin), "origin_price": price,
        "model": direction["model"] if direction else intraday.get("model", "intraday_v1"),
        "regime": direction["regime"] if direction else "Unknown",
        "horizons": compact(direction, (*_DIRECTION, *_BANDS)), "intraday": compact(intraday, _TOUCH),
    }
    _validate(rec)
    return rec


def _read(file: BinaryIO) -> dict[tuple[str, str], dict]:
    records = {}
    file.seek(0)
    for line_no, line in enumerate(file, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            _validate(rec)
            key = rec["model"], iso(utc_timestamp(rec["origin"]))
            records.setdefault(key, rec)
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            log.warning("shadow ledger: skipping unreadable line %d (%s)", line_no, exc)
    return records


def _append(path: Path, rec: dict) -> tuple[list[dict], bool, str | None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with path.open("a+b") as file:
        if os.name == "posix":
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX)
        records = _read(file)
        key = rec["model"], rec["origin"]
        if key in records:
            return list(records.values()), False, None
        if any(origin > key[1] for _, origin in records):
            return list(records.values()), False, "A newer forecast has already been issued."
        if file.tell():
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                file.write(b"\n")  # Isolate an incomplete last line after a crash.
        file.write(line)
        file.flush()
        os.fsync(file.fileno())
        records[key] = rec
        return list(records.values()), True, None


def _interval_score(lo: float, hi: float, actual: float) -> float:
    """80% interval score in log-return units, as in the historical evaluation."""
    left, right, y = math.log(lo), math.log(hi), math.log(actual)
    return right - left + 10 * max(left - y, y - right, 0.0)


def _outcomes(records: list[dict], hourly: pd.DataFrame, cutoff: pd.Timestamp) -> dict[int, list]:
    """Require every open-stamped candle in [origin, target) for either score."""
    check_time_index(hourly.index, what="btc_1h index")
    bars = hourly.loc[:cutoff - _HOUR]
    if (bars.index.asi8 % _HOUR.value).any():
        raise ValueError("btc_1h timestamps must be aligned to the hour")
    values = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    op, hi, lo, close = values.T
    valid = np.isfinite(values).all(axis=1) & (lo > 0) & (lo <= np.minimum(op, close)) & (hi >= np.maximum(op, close))
    if "volume" in bars:
        valid &= (bars.volume > 0).fillna(False).to_numpy(dtype=bool)
    # A gap must never silently shorten a path. The index is unique, sorted and on-grid.
    idx = bars.index[valid]
    hi, lo, close = hi[valid], lo[valid], close[valid]
    result = {h: [] for h in _HOURS}
    for rec in records:
        origin = utc_timestamp(rec["origin"])
        price = rec["origin_price"]
        direction = {r["hours"]: r for r in rec["horizons"]}
        touches = {r["hours"]: r for r in rec["intraday"]}
        start = idx.searchsorted(origin)
        for h in direction.keys() | touches.keys():
            target = origin + _HOUR * h
            row = {"origin": origin, "regime": rec["regime"], "direction": h in direction, "touch": h in touches}
            result[h].append(row)
            if target > cutoff:
                row["status"] = "pending"
                continue
            stop = start + h
            if stop > len(idx) or idx[stop - 1] != target - _HOUR:
                row["status"] = "missing"
                continue
            row["status"] = "matured"
            if h in direction:
                d = direction[h]
                actual = close[stop - 1]
                row.update(
                    up=actual > price, nonflat=actual != price, prob=d["prob_up"], signal=d["signal"],
                    reversal=d["reversal_up"], baseline=d["baseline_up"],
                    inside=d["lo_80"] <= actual <= d["hi_80"],
                    interval_score=_interval_score(d["lo_80"], d["hi_80"], actual),
                )
                if "baseline_lo_80" in d:
                    low, high = (d[k] for k in _BANDS)
                    row["baseline_interval_score"] = _interval_score(low, high, actual)
                    row["baseline_inside"] = low <= actual <= high
            if h in touches:
                t = touches[h]
                pump = hi[start:stop].max() >= t["pump_price"]
                dump = lo[start:stop].min() <= t["dump_price"]
                row.update(pump=pump, dump=dump)
                for key, prefix in (("touch_brier", "prob"), ("touch_baseline_brier", "baseline")):
                    row[key] = ((t[f"{prefix}_pump"] - pump) ** 2 + (t[f"{prefix}_dump"] - dump) ** 2) / 2
    return result


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def _metrics(rows: list[dict]) -> dict:
    forecasts = [r for r in rows if r["direction"]]
    done = [r for r in forecasts if r["status"] == "matured"]
    touches = [r for r in rows if r["touch"] and r["status"] == "matured"]
    prob = np.array([r["prob"] for r in done])
    baseline = np.array([r["baseline"] for r in done])
    up = np.array([r["up"] for r in done], dtype=float)
    nonflat = np.array([r["nonflat"] for r in done], dtype=bool)
    reversal = np.array([r["reversal"] for r in done], dtype=bool)
    hit = np.where(prob == 0.5, 0.5, (prob > 0.5) == up)
    # The issued verdict can abstain even at high odds. Score the recorded side.
    signals = np.array([r["signal"] for r in done], dtype=str)
    called = nonflat & np.isin(signals, ("Up", "Down"))
    correct = (signals == "Up") == up
    strong = nonflat & ((prob >= CONFIDENCE) | (prob <= 1 - CONFIDENCE))
    loss, reference = (prob - up) ** 2, (baseline - up) ** 2
    paired = [r for r in done if "baseline_interval_score" in r]
    return {
        "issued": len(forecasts), "n": len(done), "n_direction": int(nonflat.sum()),
        "pending": sum(r["status"] == "pending" for r in forecasts),
        "missing": sum(r["status"] == "missing" for r in forecasts),
        "hit_rate": _mean(hit[nonflat]), "always_up_hit_rate": _mean(up[nonflat]),
        "reversal_hit_rate": _mean((reversal == up)[nonflat]),
        "brier": _mean(loss), "baseline_brier": _mean(reference), "brier_gap": _mean(loss - reference),
        "interval_score": _mean(np.array([r["interval_score"] for r in done])),
        "baseline_interval_n": len(paired),
        "baseline_interval_score": _mean(np.array([r["baseline_interval_score"] for r in paired])),
        "baseline_coverage_80": _mean(np.array([r["baseline_inside"] for r in paired])),
        "coverage_80": _mean(np.array([r["inside"] for r in done])),
        "signal_n": int(called.sum()), "signal_hit_rate": _mean(correct[called]),
        "signal_coverage": _mean(called[nonflat]),
        "strong_n": int(strong.sum()), "strong_hit_rate": _mean(hit[strong]),
        "strong_coverage": _mean(strong[nonflat]), "reliability": reliability(prob, up),
        "touch_n": len(touches),
        "pump_rate": _mean(np.array([r["pump"] for r in touches])),
        "dump_rate": _mean(np.array([r["dump"] for r in touches])),
        **{key: _mean(np.array([r[key] for r in touches])) for key in ("touch_brier", "touch_baseline_brier")},
    }


def _summary(records: list[dict], hourly: pd.DataFrame, cutoff: pd.Timestamp, model: str | None) -> dict:
    records = [r for r in records if utc_timestamp(r["issued_at"]) <= cutoff]
    if model is None and records:
        model = records[-1]["model"]
    selected = [r for r in records if r["model"] == model]
    # Compare the most recent 30 days of origins with the complete record.
    # Brier gaps use forecast loss minus baseline loss (negative favours the model).
    start = cutoff - pd.Timedelta(days=30)

    def windows(rows):
        return {**_metrics(rows), "recent": _metrics([r for r in rows if r["origin"] > start])}

    horizons = []
    for hours, rows in _outcomes(selected, hourly, cutoff).items():
        by_regime = {
            name: windows([r for r in rows if r["regime"] == name])
            for name in sorted({r["regime"] for r in rows})
        }
        horizons.append({"hours": hours, **windows(rows), "by_regime": by_regime})
    return {
        "model": model, "models": sorted({r["model"] for r in records}),
        "records": len(selected), "appended": False, "skipped_reason": None, "horizons": horizons,
    }


def score(path: Path, hourly: pd.DataFrame, as_of: Any = None, *, model: str | None = None) -> dict:
    """Re-evaluate one model (default latest) on completed bars without writing."""
    cutoff = utc_timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    records = []
    if path.exists():
        with path.open("rb") as file:
            records = list(_read(file).values())
    return _summary(records, hourly, cutoff, model)


def record_and_score(
    path: Path, direction: dict | None, intraday: dict | None, hourly: pd.DataFrame, issued_at: Any,
) -> dict:
    """Record a new timely forecast once, then score that model at actual issue time."""
    cutoff = utc_timestamp(issued_at)
    if pd.isna(cutoff):
        raise ValueError("issued_at must be a valid timestamp")
    source = direction or intraday
    reason = _delay(utc_timestamp(source["origin"]), cutoff) if source else "No current hourly forecast."
    if reason:
        model = direction["model"] if direction else (intraday.get("model", "intraday_v1") if intraday else None)
        return {**score(path, hourly, cutoff, model=model), "skipped_reason": reason}
    rec = _record(direction, intraday, cutoff)
    records, appended, reason = _append(path, rec)
    return {**_summary(records, hourly, cutoff, rec["model"]), "appended": appended, "skipped_reason": reason}
