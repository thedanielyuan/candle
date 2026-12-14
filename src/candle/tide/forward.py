"""Prospective Tide forecasts. An issued pair is immutable and scored as of the caller's clock."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from candle.core import utc_timestamp
from candle.data.store import _atomic_write
from .feeds import SYMBOLS
from .frame import BARRIERS, HOUR, Panel
from .law import CALL, EITHER, MODEL, WARNING
from .metrics import EITHER_FIELDS, issued_summary

_FORMAT = "tide-forward/1"
_ASSETS = ("btc", "market")
_LIMIT = pd.Timedelta(minutes=5)
_PROBS = ("prob_up", "prob_pump", "prob_dump", "baseline_up", "baseline_pump", "baseline_dump")
_NUMERIC = ("median", "lo_80", "hi_80", "threshold", *_PROBS)
_FLAGS = ("warn_pump", "warn_dump")
_FIELDS = (*_NUMERIC, *_FLAGS, "signal")


def _iso(t: pd.Timestamp) -> str:
    return t.isoformat().replace("+00:00", "Z")  # Keep subsecond issue precision.


def _anchors(basket: Mapping[str, pd.DataFrame] | None, origins: list[pd.Timestamp]) -> dict[pd.Timestamp, str]:
    """Identify the eight actual starting closes, independent of the rebased index level."""
    if not origins or basket is None or any(k not in basket or "close" not in basket[k] for k in SYMBOLS):
        return {}
    opens = pd.DatetimeIndex(origins) - HOUR
    closes = np.column_stack([basket[k]["close"].reindex(opens).to_numpy(dtype=float, na_value=np.nan)
                              for k in SYMBOLS]).astype("<f8", copy=False)
    prefix = ("tide-forward/1:" + ",".join(SYMBOLS) + ":").encode("ascii")
    return {
        t: hashlib.sha256(prefix + t.value.to_bytes(8, "little", signed=True) + row.tobytes()).hexdigest()
        for t, row in zip(origins, closes) if np.isfinite(row).all() and (row > 0).all()
    }


def _either(row: dict) -> bool:
    if not any(k in row for k in EITHER_FIELDS):
        return False
    if not all(k in row for k in EITHER_FIELDS):
        raise ValueError("incomplete either-side forecast")
    return True


def _issue(snapshots: dict, now: pd.Timestamp) -> dict:
    """Persist only what was actually forecast, including both issued alert flags."""
    model = snapshots["btc"]["model"]
    origin = utc_timestamp(snapshots["btc"]["origin"])
    if not isinstance(model, str) or not model or origin != origin.floor("h"):
        raise ValueError("invalid Tide model or origin")
    issue = {"format": _FORMAT, "origin": _iso(origin), "issued_at": _iso(now), "model": model}
    digest = snapshots["btc"].get("fit_sha256")
    if digest != snapshots["market"].get("fit_sha256"):
        raise ValueError("Tide snapshots must share the same fit")
    if digest is not None:
        issue["fit_sha256"] = digest
    for asset in _ASSETS:
        snap = snapshots[asset]
        if snap["model"] != model or utc_timestamp(snap["origin"]) != origin:
            raise ValueError("the two Tide snapshots must be simultaneous and from the same model")
        windows = {}
        for row in snap["horizons"]:
            h = row["hours"]
            if h not in BARRIERS or str(h) in windows or utc_timestamp(row["target_time"]) != origin + h * HOUR:
                raise ValueError("invalid, duplicate or misdated forecast horizon")
            values = {k: float(row[k]) for k in _NUMERIC}
            if _either(row):
                values.update(prob_either=float(row["prob_either"]), baseline_either=float(row["baseline_either"]))
            for key in ((*_FLAGS, "warn_either") if "prob_either" in values else _FLAGS):
                if not isinstance(row[key], (bool, np.bool_)):
                    raise ValueError(f"{key} must be a boolean")
                values[key] = bool(row[key])
            values["signal"] = row["signal"]
            windows[str(h)] = values
        issue[asset] = {"price": float(snap["origin_price"]), "windows": windows}
    _validate(issue)
    return issue


def _validate(issue: dict) -> None:
    if issue["format"] != _FORMAT or not isinstance(issue["model"], str) or not issue["model"]:
        raise ValueError("unexpected Tide log format")
    if "fit_sha256" in issue and (not isinstance(issue["fit_sha256"], str)
                                 or not re.fullmatch("[a-f0-9]{64}", issue["fit_sha256"])):
        raise ValueError("invalid Tide fit checksum")
    if "anchor_sha256" in issue["market"]:
        digest = issue["market"]["anchor_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("invalid basket anchor digest")
    for asset in _ASSETS:
        price, windows = issue[asset]["price"], issue[asset]["windows"]
        if not (0 < price < math.inf) or set(windows) != {str(h) for h in BARRIERS}:
            raise ValueError("invalid reference price or missing horizon")
        for horizon, row in windows.items():
            if not (0 < row["lo_80"] <= row["median"] <= row["hi_80"] < math.inf):
                raise ValueError("invalid closing range")
            if not (0 < row["threshold"] < 1) or not all(0 <= row[k] <= 1 for k in _PROBS):
                raise ValueError("invalid threshold or probability")
            if not all(isinstance(row[k], bool) for k in _FLAGS):
                raise ValueError("invalid issued warning")
            if _either(row) and not (0 <= row["prob_either"] <= 1 and 0 <= row["baseline_either"] <= 1
                                     and row["warn_either"] is (row["prob_either"] >= EITHER)):
                raise ValueError("invalid either-side probability or warning")
            if row["signal"] not in ("Up", "Down", "No clear signal"):
                raise ValueError("invalid signal")
            if issue["model"] == MODEL and "fit_sha256" in issue:
                # Preserve the behavior of older unversioned research rows.
                # A production record must match the v1 rules exactly.
                h, p = int(horizon), row["prob_up"]
                signal = "Up" if h <= 4 and p >= CALL else "Down" if h <= 4 and 1 - p >= CALL else "No clear signal"
                if row["threshold"] != BARRIERS[h] or row["signal"] != signal:
                    raise ValueError("inconsistent Tide threshold or signal")
                if any(row["warn_" + side] is not (row["prob_" + side] >= WARNING)
                       for side in ("pump", "dump")):
                    raise ValueError("inconsistent Tide side warning")
                up, down = row["prob_pump"], row["prob_dump"]
                if not _either(row) or not max(up, down) - 1e-12 <= row["prob_either"] <= up + down + 1e-12:
                    raise ValueError("inconsistent Tide joint probability")


def _read(path: Path) -> tuple[bytes, list[dict]]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return b"", []
    records, seen = [], set()
    for i, line in enumerate(raw.splitlines(), 1):
        try:
            issue = json.loads(line)
            _validate(issue)
            origin, issued = utc_timestamp(issue["origin"]), utc_timestamp(issue["issued_at"])
            key = (issue["model"], origin)
            if origin != origin.floor("h") or not origin <= issued <= origin + _LIMIT or key in seen:
                raise ValueError("duplicate or mistimed forecast")
            if records and origin < records[-1]["origin"]:
                raise ValueError("out-of-order forecast")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError(f"invalid Tide log {path} on line {i}: {exc}") from exc
        seen.add(key)
        issue.update(origin=origin, issued_at=issued)
        records.append(issue)
    return raw, records


def _append(path: Path, issue: dict) -> tuple[list[dict], str | None]:
    """Lock a stable sibling, since replacing the JSONL changes the log's inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        raw, records = _read(path)
        origin = utc_timestamp(issue["origin"])
        if any(r["model"] == issue["model"] and r["origin"] == origin for r in records):
            return records, "duplicate"
        if records and origin < records[-1]["origin"]:
            return records, "out_of_order"
        line = json.dumps(issue, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        separator = b"\n" if raw and not raw.endswith(b"\n") else b""
        _atomic_write(path, lambda tmp: tmp.write_bytes(raw + separator + line))
        records.append(dict(issue, origin=origin, issued_at=utc_timestamp(issue["issued_at"])))
        return records, None


def _window(records: list[dict], panel: Panel, hours: int, now: pd.Timestamp, current: dict,
            revised: set[pd.Timestamp]) -> dict:
    cutoff = now - hours * HOUR
    due = [r for r in records if r["origin"] <= cutoff]
    origins = pd.DatetimeIndex([r["origin"] for r in due], tz="UTC")
    forecasts = [r[panel.asset] for r in due]
    either = ["prob_either" in r[panel.asset]["windows"][str(hours)] for r in records]
    optional = EITHER_FIELDS if any(either) or "prob_either" in current else ()
    rows = pd.DataFrame(
        [dict(v["windows"][str(hours)], price=v["price"]) for v in forecasts],
        index=origins, columns=["price", *_FIELDS, *optional, "actual", "pump", "dump"],
    )
    if due:
        paths = panel.paths(hours).reindex(origins)
        # Do not quietly score a revised anchor as if it were the forecast's reference.
        valid = np.isfinite(paths).all(axis=1) & np.isclose(paths.price, rows.price, rtol=1e-12, atol=0)
        if panel.asset == "market":
            valid &= ~origins.isin(revised)
        paths, rows = paths.loc[valid], rows.loc[valid].copy()
        rows["actual"] = paths.actual
        rows["pump"] = paths.peak >= np.log1p(rows.threshold) - 1e-14
        rows["dump"] = paths.trough <= np.log1p(-rows.threshold) + 1e-14
    # Logs predating the joint forecast must never acquire retrospective alerts.
    if optional and rows.prob_either.isna().any():
        scores = issued_summary(rows.drop(columns=list(optional)))
        scores["either"] = issued_summary(rows.loc[rows.prob_either.notna()])["either"]
    else:
        scores = issued_summary(rows)
    if optional:
        n = int(rows.prob_either.count())
        scores["either"].update(n=n, pending=sum(either[len(due):]), missing=sum(either[:len(due)]) - n)
    return {
        "hours": hours, "pending": len(records) - len(due), "missing": len(due) - len(rows),
        **scores,
    }


def record_and_score(path: Path, snapshots: dict[str, dict], panels: dict[str, Panel], issued_at,
                     *, record: bool = True, basket: Mapping[str, pd.DataFrame] | None = None) -> dict:
    """Keep the first issue per model and origin in [origin, origin + five minutes].

    Pass the real issue time after forecasting. Historical replays and re-renders
    must use record=False. Even with a longer panel, only records and fully elapsed
    windows visible at issued_at may contribute to this model's track record.
    Pass the raw open-indexed basket tables on both write and read. A missing
    or revised starting quote invalidates a fingerprinted basket outcome.
    Legacy records without a fingerprint retain their original scoring rules.
    """
    path = Path(path)
    if path.is_symlink() or path.name in {"ledger.jsonl", "intelligence.jsonl", "shadow.jsonl"}:
        raise ValueError("use a dedicated Tide forward log")
    now = utc_timestamp(issued_at)
    if pd.isna(now):
        raise ValueError("missing Tide issue time")
    issue = _issue(snapshots, now)
    origin = utc_timestamp(issue["origin"])
    if record and (digest := _anchors(basket, [origin]).get(origin)):
        issue["market"]["anchor_sha256"] = digest
    if any(panels[a].asset != a for a in _ASSETS):
        raise ValueError("mislabelled Tide panel")
    if not record:
        reason = "disabled"
    elif now < origin:
        reason = "future_origin"
    elif now > origin + _LIMIT:
        reason = "late"
    elif basket is not None and "anchor_sha256" not in issue["market"]:
        reason = "missing_origin"
    elif not all(0 < panels[a].price.get(origin, np.nan) < math.inf for a in _ASSETS):
        reason = "missing_origin"
    elif issue["market"]["price"] != 100 or not math.isclose(
            issue["btc"]["price"], panels["btc"].price.at[origin], rel_tol=1e-12):
        reason = "reference_mismatch"
    else:
        reason = None
    if reason is None:
        records, reason = _append(path, issue)
    else:
        _, records = _read(path)
    records = [r for r in records if r["model"] == issue["model"] and r["issued_at"] <= now]
    count = len(records)
    records = [r for r in records if r.get("fit_sha256") == issue.get("fit_sha256")]
    stored = {r["origin"]: r["market"]["anchor_sha256"] for r in records if "anchor_sha256" in r["market"]}
    current = _anchors(basket, list(stored))
    revised = {t for t, digest in stored.items() if current.get(t) != digest}
    return {
        "model": issue["model"], "records": len(records), "appended": reason is None,
        "other_fits": count - len(records),
        "skipped_reason": reason,
        "first_issued_at": _iso(records[0]["issued_at"]) if records else None,
        "last_issued_at": _iso(records[-1]["issued_at"]) if records else None,
        "windows": "All issued hourly windows overlap for horizons above 1h. No confidence intervals.",
        "assets": {
            a: {str(h): _window(records, panels[a], h, now, issue[a]["windows"][str(h)], revised)
                for h in BARRIERS} for a in _ASSETS
        },
    }
