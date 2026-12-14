"""Check Tide v1 BTC alert lead times against Binance spot one-minute bars.

Run with --download once to cache the public files. Subsequent runs are offline.
Only the saved forecasts are scored. No model is imported, fit or updated.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from candle.data import SourceError
from candle.data.http import Http
from candle.data.store import _atomic_write

START = pd.Timestamp("2026-01-01", tz="UTC")
DEC = pd.Timestamp("2026-12-01", tz="UTC")
END = pd.Timestamp("2026-12-13", tz="UTC")
HOUR = pd.Timedelta(hours=1)
MINUTE = pd.Timedelta(minutes=1)
ARCHIVES = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m"
REST = "https://data-api.binance.vision/api/v3/klines"
FIELDS = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
          "taker_buy_volume", "taker_buy_quote_volume"]
SIDES = ("pump", "dump", "either")
BARRIERS = {1: .01, 4: .02, 24: .05}
# Pin the original replay and the normalized public bars, including December's
# REST pages for which Binance does not publish archive checksums.
PREDICTIONS_SHA256 = "d06e0e995aab3affd0d6920d23072775d70aca2bc2dd37f60e2820ead8a0a914"
MINUTES_SHA256 = "f41318cddf7159520ebb4f75f15cace9a132333ac1b214205f3dcfe5d34091d1"


def _read(path, http, url, *, params=None):
    if path.exists():
        return path.read_bytes()
    if http is None:
        raise ValueError(f"Missing {path.name}. Run with --download.")
    return http.get(url, source="Binance BTCUSDT 1m", params=params).content


def _cache(path, payload):
    if not path.exists():
        _atomic_write(path, lambda tmp: tmp.write_bytes(payload))


def _parse(rows, start, end, unit):
    expected = pd.date_range(start, end, freq="min", inclusive="left", name="time")
    if rows.shape != (len(expected), 12):
        raise ValueError(f"wrong minute count or row width from {start}")
    stamps = expected.as_unit(unit).asi8
    duration = {"ms": 60_000, "us": 60_000_000}[unit]
    if not (np.array_equal(rows[0], stamps) and np.array_equal(rows[6], stamps + duration - 1)):
        raise ValueError(f"missing, partial or off-grid minute from {start}")
    values = rows[[1, 2, 3, 4, 5, 7, 8, 9, 10]].to_numpy(dtype=float)
    o, high, low, close, vol, quote, trades, buy, buy_quote = values.T
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4:] < 0).any()
            or (high < np.maximum(o, close)).any() or (low > np.minimum(o, close)).any()
            or (buy > vol).any() or (buy_quote > quote).any() or (trades % 1 != 0).any()):
        raise ValueError(f"invalid minute values from {start}")
    return pd.DataFrame(values, columns=FIELDS, index=expected)


def _month(cache, http, start):
    name = f"BTCUSDT-1m-{start:%Y-%m}"
    path = cache / (name + ".zip")
    url = f"{ARCHIVES}/{path.name}"
    sidecar = cache / (path.name + ".CHECKSUM")
    checksum = _read(sidecar, http, url + ".CHECKSUM")
    payload = _read(path, http, url)
    digest = hashlib.sha256(payload).hexdigest()
    if checksum.decode("ascii").split() != [digest, path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        info = archive.getinfo(name + ".csv")
        if info.file_size > 16_000_000:
            raise ValueError(f"unexpected archive size for {path.name}")
        rows = pd.read_csv(archive.open(info), header=None)
    bars = _parse(rows, start, start + pd.offsets.MonthBegin(), "us")
    _cache(sidecar, checksum)
    _cache(path, payload)
    return bars, digest


def _rest(cache, http, start, end):
    while start < end:
        stop = min(start + 1000 * MINUTE, end)
        path = cache / f"BTCUSDT-1m-{start:%Y%m%dT%H%M}-{stop:%Y%m%dT%H%M}.json"
        params = {"symbol": "BTCUSDT", "interval": "1m", "limit": 1000,
                  "startTime": start.value // 1_000_000, "endTime": stop.value // 1_000_000 - 1}
        payload = _read(path, http, REST, params=params)
        data = json.loads(payload)
        if not isinstance(data, list) or any(not isinstance(r, list) or len(r) != 12 for r in data):
            raise ValueError(f"malformed REST response at {start}")
        bars = _parse(pd.DataFrame(data), start, stop, "ms")
        _cache(path, payload)
        yield bars
        start = stop


def _minutes(cache, http=None):
    pieces, checks = [], {}
    for start in pd.date_range(START, DEC, freq="MS", inclusive="left"):
        bars, checks[f"{start:%Y-%m}"] = _month(cache, http, start)
        pieces.append(bars)
    pieces.extend(_rest(cache, http, DEC, END))
    return pd.concat(pieces), checks


def _check(ok, what):
    if not ok:
        raise ValueError(f"mismatch in {what}")


def _check_hourly(minutes, hourly):
    """Hourly includes the prior close, the reference for the first forecast."""
    for grid, start, step in ((minutes, START, MINUTE), (hourly, START - HOUR, HOUR)):
        expected = pd.date_range(start, END, freq=step, inclusive="left", unit="ns")
        _check(grid.index.as_unit("ns").equals(expected), f"{step} UTC grid")
    ref = hourly.iloc[1:]
    for name in FIELDS:
        values = minutes[name].to_numpy().reshape(-1, 60)
        if name in ("open", "close"):
            rebuilt = values[:, 0 if name == "open" else -1]
        elif name in ("high", "low"):
            rebuilt = values.max(axis=1) if name == "high" else values.min(axis=1)
        else:
            # Exact sums of integer ticks. BTC trades at 5 size decimals and
            # 2 price decimals here. Some hourly quote totals exceed 2**53 ticks.
            scale = 1 if name == "trades" else 10 ** (7 if "quote" in name else 5)
            ticks = np.rint(values * scale).astype(np.int64)
            _check(np.array_equal(ticks / scale, values), f"minute {name} precision")
            rebuilt = np.array([int(v) / scale for v in ticks.sum(axis=1)])
        bad = np.flatnonzero(rebuilt != ref[name].to_numpy())
        if len(bad):
            raise ValueError(f"hourly {name} disagrees at {ref.index[bad[0]]} ({len(bad)} hours)")


def _first_minutes(high, low, price, threshold):
    """Minutes are zero-based. Each row covers one whole window. -1 means no hit."""
    pump = high / price[:, None] >= 1 + threshold - 1e-14
    dump = low / price[:, None] <= 1 - threshold + 1e-14
    return {name: np.where(mask.any(axis=1), mask.argmax(axis=1), -1)
            for name, mask in zip(SIDES, (pump, dump, pump | dump))}


def _summary(first, alerts):
    hits = first[alerts & (first >= 0)]
    count = int(alerts.sum())
    lead = int((hits >= 5).sum())
    return {
        "alerts": count, "hits": len(hits), "precision": len(hits) / count if count else None,
        "hits_in_first_minutes": {str(k): int((hits < k).sum()) for k in (1, 5, 15)},
        "median_first_minute": float(np.median(hits)) if len(hits) else None,
        "hits_with_5m_lead": lead, "precision_with_5m_lead": lead / count if count else None,
    }


def _series(f, h, minutes, hourly, scores):
    barrier = BARRIERS[h]
    _check(f.index.as_unit("ns").equals(hourly.index[1::h].as_unit("ns"))
           and (f.deadline == f.index + h * HOUR).all(), "forecast grid or deadline")
    _check((f.threshold == barrier).all() and len(f) == scores["n"], "barrier or count")
    _check(np.array_equal(f.price, hourly.close.iloc[:-1:h])
           and np.array_equal(f.actual, hourly.close.iloc[h::h]), "reference or final price")
    high, low = (minutes[name].to_numpy().reshape(len(f), 60 * h) for name in ("high", "low"))
    first = _first_minutes(high, low, f.price.to_numpy(), barrier)
    out = {"n": len(f), "threshold": barrier}
    for side, offsets in first.items():
        cutoff = .5 if side == "either" else .2
        warn = (f["prob_" + side] >= cutoff).to_numpy()
        _check(np.array_equal(warn, f["warn_" + side]), f"{side} alerts")
        _check(np.array_equal(offsets >= 0, f[side]), f"{side} outcomes")
        s = _summary(offsets, warn)
        _check(all(s[k] == scores[side][k] for k in ("alerts", "hits")), f"{side} totals")
        if h == 4:
            for k in (1, 2):
                early = (offsets >= 0) & (offsets < k * 60)
                _check(np.array_equal(early, f[f"{side}_by_{k}h"]), f"{side} by {k}h")
        out[side] = s
    return out


def latency(home: Path, directory: Path, http=None):
    manifest = json.loads((directory / "checksums.json").read_text())
    scores = (directory / "evaluation.json").read_bytes()
    predictions = (directory / "predictions.parquet").read_bytes()
    _check(hashlib.sha256(scores).hexdigest() == manifest["evaluation"]
           and hashlib.sha256(predictions).hexdigest() == manifest["predictions"], "release checksums")
    report = json.loads(scores)
    rows = pd.read_parquet(io.BytesIO(predictions))
    digest = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    _check(digest == report["predictions_sha256"] == PREDICTIONS_SHA256, "locked predictions")
    _check(report["model"] == "tide_v1" and pd.Timestamp(report["start"]) == START
           and pd.Timestamp(report["end"]) == END and report["warning_cutoff"] == .2
           and report["either_cutoff"] == .5, "locked replay settings")
    raw = home / "data/raw"
    _check(json.loads((raw / "btc_1h.meta.json").read_text())["source"] == "binance", "hourly source")
    btc = pd.read_parquet(raw / "btc_1h.parquet", columns=FIELDS)
    hourly = btc.loc[(btc.index >= START - HOUR) & (btc.index < END)]
    minutes, checks = _minutes(raw / "tide/latency", http)
    _check_hourly(minutes, hourly)
    sha = hashlib.sha256(minutes.index.as_unit("ns").asi8.astype("<i8").tobytes())
    sha.update(minutes.to_numpy(dtype="<f8").tobytes())
    _check(sha.hexdigest() == MINUTES_SHA256, "normalized UTC minute SHA-256")
    series = {}
    for h in BARRIERS:
        frame = rows.loc[(rows.asset == "btc") & (rows.hours == h)]
        series[str(h)] = _series(frame, h, minutes, hourly, report["assets"]["btc"][str(h)])
    return {
        **{k: report[k] for k in ("model", "start", "end", "predictions_sha256", "warning_cutoff", "either_cutoff")},
        "purpose": "Post-hoc BTC alert timing diagnostic on the locked replay. No changes to primary outcomes.",
        "timing": "Zero-based first touch from the UTC forecast origin to the exclusive deadline. "
                  "Minute 0 covers [0, 1) minutes. Counts are cumulative among alert hits. "
                  "Medians use the opening offset of the first touching minute among hits. "
                  "Either uses the earliest touch on either side.",
        "lead": "All original alerts remain in the denominator. Only first touches in minute 5 or later "
                "count as hits with five minutes of lead. This measures time from the scheduled origin. "
                "Actual publication, delivery and trade execution delays are unknown.",
        "source": {
            "symbol": "BTCUSDT", "market": "Binance spot", "interval": "1m",
            "archives": ARCHIVES, "verified_zip_sha256": checks, "rest": REST, "rest_start": "2026-12-01T00:00:00Z",
            "rest_minutes": int((END - DEC) // MINUTE), "minutes": len(minutes), "minutes_sha256": sha.hexdigest(),
            "matched_hours": len(hourly) - 1, "matched_fields": FIELDS,
            "matched_btc_windows": sum(s["n"] for s in series.values()),
        },
        "assets": {"btc": series},
    }


def _display(report):
    for key in ("purpose", "timing", "lead"):
        print(report[key])
    print("Hour   Side     Alerts   Hits    <1m    <5m   <15m  Median min   ≥5m hits   ≥5m / alerts")
    for h, scores in report["assets"]["btc"].items():
        for side in SIDES:
            s = scores[side]
            early = s["hits_in_first_minutes"]
            med, rate = s["median_first_minute"], s["precision_with_5m_lead"]
            print(f"{h:>4}   {side:6} {s['alerts']:8} {s['hits']:6} {early['1']:6} {early['5']:6} {early['15']:6}"
                  f" {med if med is not None else 'n/a':>11} {s['hits_with_5m_lead']:10} "
                  f"{format(rate, '.2%') if rate is not None else 'n/a':>13}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public minute files only")
    parser.add_argument("--artifacts", type=Path, help="Tide evidence directory, default evidence/tide-v1")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    home = Path(os.environ.get("CANDLE_HOME") or Path(__file__).resolve().parents[1]).expanduser()
    evidence = args.artifacts or Path(__file__).resolve().parents[1] / "evidence/tide-v1"
    try:
        with Http(max_attempts=3) if args.download else nullcontext() as client:
            result = latency(home, evidence, client)
    except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile, SourceError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        _display(result)
