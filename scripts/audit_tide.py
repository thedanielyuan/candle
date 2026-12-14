"""Audit Tide v1's saved forecasts offline, without importing or fitting any Candle model.

Rebuild paths from open-indexed Binance bars and verify the reported point scores.
A matching hash checks internal consistency. It cannot authenticate the files,
certify how a fit was run, or validate the reported bootstrap confidence limits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
BEGIN = pd.Timestamp("2020-10-01", tz="UTC")
SYMBOLS = ["ETH", "BNB", "XRP", "ADA", "SOL", "DOGE", "LTC", "LINK"]
BARRIERS = {1: .01, 4: .02, 24: .05, 168: .10, 720: .20}
COLUMNS = "open high low close volume quote_volume trades taker_buy_volume".split()


def _check(ok, what):
    if not ok:
        raise ValueError(f"mismatch in {what}")


def _fields(saved, **expected):
    for key, value in expected.items():
        got = saved[key]
        if isinstance(value, (float, np.floating)):
            _check(got is not None and math.isclose(got, value, rel_tol=1e-9, abs_tol=1e-11), key)
        else:
            _check(got == value, key)


def _hour(text):
    stamp = pd.Timestamp(text)
    _check(stamp.tz is not None and stamp == stamp.floor("h"), "UTC hour")
    return stamp.tz_convert("UTC")


def _raw(home, start, end, report):
    root = home / "data" / "raw"
    meta = root / "btc_1h.meta.json"
    if meta.exists():
        _fields(json.loads(meta.read_text()), source="binance")
    limits = [("time", ">=", BEGIN.to_pydatetime()), ("time", "<", end.to_pydatetime())]
    btc = pd.read_parquet(root / "btc_1h.parquet", filters=limits, columns=COLUMNS)
    market = pd.read_parquet(root / "tide/binance-spot-1h.parquet", filters=limits, columns=COLUMNS)
    _check(set(market.index.get_level_values("symbol")) == set(SYMBOLS), "cached symbols")
    raw = {"BTC": btc, **{k: market.xs(k, level="symbol") for k in SYMBOLS}}
    for key, stop in (("train_sha256", start - HOUR), ("data_sha256", end)):
        sha = hashlib.sha256()
        for symbol, bars in sorted(raw.items()):
            part = bars.loc[bars.index < stop]
            sha.update(symbol.encode("ascii"))
            sha.update(part.index.as_unit("ns").asi8.astype("<i8").tobytes())
            sha.update(part.to_numpy(dtype="<f8").tobytes())
        _check(sha.hexdigest() == report[key], key)

    index = pd.date_range(BEGIN, end, freq="h", inclusive="left")
    for symbol, bars in raw.items():
        _check(not bars.empty and bars.index.is_unique and bars.index.is_monotonic_increasing
               and bars.index.isin(index).all() and bars.index[-1] == end - HOUR, f"{symbol} hourly bars")
        good = (np.isfinite(bars).all(axis=1) & (bars[["low", "trades", "volume", "quote_volume"]] > 0).all(axis=1)
                & bars.open.between(bars.low, bars.high) & bars.close.between(bars.low, bars.high)
                & bars.taker_buy_volume.between(0, bars.volume))
        raw[symbol] = bars.where(good).reindex(index)
    coins = np.column_stack([raw[s].close for s in SYMBOLS])
    # Equal amounts rebalanced at each synchronized close. Never take the
    # average of nonsynchronous highs or lows, or drop a missing constituent.
    gross = (coins[1:] / coins[:-1]).mean(axis=1)
    return raw["BTC"], gross


def _ratio(x, total):
    return x / total if total else None


def _probability(s, p, y, base, train_n):
    _check(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), "forecast probability")
    _check(base.nunique(dropna=False) == 1 and base.between(0, 1).all()
           and abs(round(base.iloc[0] * train_n) - base.iloc[0] * train_n) < 1e-7, "training frequency")
    loss, naive = np.mean((p - y) ** 2), np.mean((base - y) ** 2)
    ap = auc = None
    if y.any() and not y.all():
        # Group equal scores before integrating the empirical ROC and precision-recall curves.
        order = np.argsort(-p)
        stops = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
        tp = np.cumsum(y[order])[stops]
        fp = stops + 1 - tp
        ap = np.dot(np.diff(np.r_[0, tp]), tp / (stops + 1)) / tp[-1]
        auc = np.trapezoid(np.r_[0, tp], np.r_[0, fp]) / (tp[-1] * fp[-1])
    _fields(s, events=y.sum(), rate=y.mean(), mean_probability=p.mean(), baseline_probability=base.mean(),
            brier=loss, baseline_brier=naive, brier_skill=_ratio(naive - loss, naive), average_precision=ap, auc=auc)


def _close_scores(f, summary, ref, actual, h):
    p = f.prob_up.to_numpy()
    higher = actual > ref
    hit = np.where(p == .5, .5, (p > .5) == higher)
    direction = summary["direction"]
    _probability(direction, p, higher, f.baseline_up, summary["train_n"])
    moved = actual != ref
    _fields(direction, n=len(f), flat=(~moved).sum(), nonflat=moved.sum(), up=higher.sum(), tied=(p == .5).sum(),
            accuracy=hit.mean(), always_up=higher.mean(), accuracy_gain=hit.mean() - higher.mean(),
            nonflat_accuracy=_ratio(hit[moved].sum(), moved.sum()), even_brier=.25, even_accuracy=.5,
            brier_skill_vs_even=1 - 4 * np.mean((p - higher) ** 2))

    up, down = (h <= 4) & (p >= .60), (h <= 4) & (1 - p >= .60)
    _check(np.array_equal(f.signal, np.select([up, down], ["Up", "Down"], "No clear signal")), "signals")
    called, right = up | down, (up & higher) | (down & ~higher)
    n, naive = called.sum(), higher[called].sum()
    _fields(summary["signal"], calls=n, hits=right.sum(), up=up.sum(), down=down.sum(), coverage=called.mean(),
            precision=_ratio(right.sum(), n), always_up=_ratio(naive, n), accuracy_gain=_ratio(right.sum() - naive, n))

    q = f[["lo_95", "lo_80", "median", "hi_80", "hi_95"]].to_numpy()
    _check(np.isfinite(q).all() and (q > 0).all() and (np.diff(q, axis=1) >= 0).all(), "price quantiles")
    lo, mid, hi = q[:, 1:4].T
    error, baseline = abs(actual - mid), abs(actual - ref)
    outside = np.maximum.reduce([lo - actual, actual - hi, np.zeros(len(f))])
    _fields(summary["price"], mae=error.mean(), no_change_mae=baseline.mean(),
            mae_skill=_ratio(baseline.sum() - error.sum(), baseline.sum()), coverage_80=(outside == 0).mean(),
            mape=(error / actual).mean(), mdape=np.median(error / actual),
            no_change_mape=(baseline / actual).mean(), no_change_mdape=np.median(baseline / actual),
            width_80=(hi - lo).mean(), interval_score_80=(hi - lo + 10 * outside).mean())


def _alerts(f, summary, h, upper, lower, valid, select):
    threshold = BARRIERS[h]
    prior = np.zeros((len(f), 3))
    labels = {k.removeprefix("prob_pump_by_")[:-1] for k in f if k.startswith("prob_pump_by_") and f[k].notna().any()}
    checkpoints = sorted(map(int, labels))
    _check(all(0 < k < h for k in checkpoints) and (h != 4 or checkpoints == [1, 2])
           and all(set(summary[k]["by_hours"]) == labels for k in ("pump", "dump", "either")), "checkpoint hours")
    for elapsed in [*checkpoints, h]:
        pump = upper[:, :elapsed].max(axis=1) >= 1 + threshold - 1e-14
        dump = lower[:, :elapsed].min(axis=1) <= 1 - threshold + 1e-14
        suffix = "" if elapsed == h else f"_by_{elapsed}h"
        probs = f[[f"prob_{k}{suffix}" for k in ("pump", "dump", "either")]].to_numpy()
        a, b, union = probs.T
        _check((probs >= prior).all() and (probs <= 1).all() and (union >= np.maximum(a, b) - 1e-12).all()
               and (union <= a + b + 1e-12).all(), "cumulative probabilities")
        prior = probs
        for side, event, p in zip(("pump", "dump", "either"), (pump, dump, pump | dump), probs.T):
            s, y = summary[side], event[select]
            _check(np.array_equal(f[side + suffix], y), side + suffix)
            warn = f["warn_" + side].to_numpy()
            hits = (warn & y).sum()
            if elapsed < h:
                _fields(s["by_hours"][str(elapsed)], events=y.sum(), rate=y.mean(), hits_by_then=hits,
                        mean_probability=p.mean(), brier=np.mean((p - y) ** 2))
                continue
            _check(np.array_equal(warn, p >= (.5 if side == "either" else .2)), f"warn_{side}")
            _probability(s, p, y, f["baseline_" + side], summary["train_n"])
            count, false = warn.sum(), warn.sum() - hits
            _fields(s, alerts=count, hits=hits, misses=y.sum() - hits, false_alarms=false, alert_rate=warn.mean(),
                    precision=_ratio(hits, count), recall=_ratio(hits, y.sum()),
                    false_alarm_rate=_ratio(false, (~y).sum()), false_share=_ratio(false, count))
            if h <= 24:
                # The latest comparison path starts h hours before the forecast.
                past = np.lib.stride_tricks.sliding_window_view(np.where(valid, event, np.nan), 720)
                recent = past.mean(axis=1)[select - h - 719]
                _check(np.allclose(f["recent_" + side], recent, equal_nan=True, atol=1e-12, rtol=0), "recent rate")
                use = np.isfinite(recent)
                naive = ((recent[use] - y[use]) ** 2).sum()
                loss = ((p[use] - y[use]) ** 2).sum()
                _fields(s, recent_n=use.sum(), recent_brier=_ratio(naive, use.sum()),
                        skill_vs_recent=_ratio(naive - loss, naive))


def _group(f, s, asset, h, start, end, btc, gross):
    slots = pd.date_range(start, end - h * HOUR, freq=h * HOUR)
    _check(len(f) and f.index.is_unique and f.index.is_monotonic_increasing and f.index.isin(slots).all(),
           "non-overlapping origin grid")
    _check((f.deadline == f.index + h * HOUR).all(), "deadlines")
    _check((f.threshold == BARRIERS[h]).all(), "threshold")
    _fields(s, n=len(f), hours=h, scheduled=len(slots), skipped=len(slots) - len(f), threshold=BARRIERS[h])
    _check(_hour(s["first_origin"]) == f.index[0] and _hour(s["last_origin"]) == f.index[-1], "origin range")
    first, last, outcome = map(_hour, (s["train_start"], s["last_train_origin"], s["last_train_outcome"]))
    _check(BEGIN < first <= last and last + h * HOUR == outcome < start
           and 0 < s["train_n"] <= (last - first) // HOUR + 1, "training cutoff")
    # A skipped slot needs an observable gap in the path or the preceding
    # history. Use a conservative 90 days covering the full 12-week lookback.
    for i in btc.index.get_indexer(slots.difference(f.index)):
        left = max(0, i - 90 * 24)
        _check(btc.close.iloc[left:i + h].isna().any() or not np.isfinite(gross[left:i + h - 1]).all(),
               "unexplained missing forecast")

    # BTC uses intrabar extremes. The basket compounds hourly close-to-close gains.
    origin = btc.index.get_indexer(f.index)
    ix = np.arange(origin[0] - h - 719, origin[-1] + 1) if h <= 24 else origin
    _check(ix[0] >= 2, "source history")
    select = np.searchsorted(ix, origin)
    bars = ix[:, None] + np.arange(h)
    if asset == "btc":
        ref = btc.close.to_numpy()[ix - 1]
        upper = btc.high.to_numpy()[bars] / ref[:, None]
        lower = btc.low.to_numpy()[bars] / ref[:, None]
        end_price = btc.close.to_numpy()[ix + h - 1]
    else:
        ref = np.full(len(ix), 100.)
        upper = lower = np.cumprod(gross[bars - 1], axis=1)
        end_price = 100 * upper[:, -1]
    valid = np.isfinite(upper).all(axis=1) & np.isfinite(lower).all(axis=1) & np.isfinite(end_price)
    if asset == "market":
        valid &= np.isfinite(gross[ix - 2])  # A return through the origin is needed for its index level.
    _check(valid[select].all() and np.allclose(f.price, ref[select], rtol=1e-12, atol=0)
           and np.allclose(f.actual, end_price[select], rtol=1e-12, atol=0), "raw price path")
    _close_scores(f, s, ref[select], end_price[select], h)
    _alerts(f, s, h, upper, lower, valid, select)
    return len(slots) - len(f)


def audit(home: Path, artifacts: Path | None = None) -> dict:
    directory = artifacts or home / "artifacts/tide"
    report = json.loads((directory / "evaluation.json").read_text())
    _fields(report, model="tide_v1", symbols=SYMBOLS, warning_cutoff=.2, either_cutoff=.5, call_cutoff=.6)
    start, end = _hour(report["start"]), _hour(report["end"])
    _check(_hour(report["train_before"]) == start and end >= start + 720 * HOUR, "evaluation cutoff")
    rows = pd.read_parquet(directory / "predictions.parquet")
    digest = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    _check(digest == report["predictions_sha256"], "predictions_sha256")
    btc, gross = _raw(home, start, end, report)
    assets = {"btc", "market"}
    _check(set(report["assets"]) == assets and rows.asset.isin(assets).all()
           and rows.hours.isin(BARRIERS).all(), "asset or horizon")
    skipped = 0
    for asset in sorted(assets):
        scores = report["assets"][asset]
        _check(set(scores) == set(map(str, BARRIERS)), "reported horizons")
        for h in BARRIERS:
            f = rows.loc[(rows.asset == asset) & (rows.hours == h)]
            try:
                skipped += _group(f, scores[str(h)], asset, h, start, end, btc, gross)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{asset} {h}h audit failed for {exc}") from exc
    return {"verified": True, "start": report["start"], "end": report["end"], "rows": len(rows),
            "skipped": skipped, "predictions_sha256": digest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, help="Directory containing evaluation.json and predictions.parquet")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ.get("CANDLE_HOME") or Path(__file__).resolve().parents[1]).expanduser()
    try:
        result = audit(root, args.artifacts)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result) if args.json else
          f"Verified {result['rows']:,} BTC and basket windows from {result['start']} to {result['end']}. "
          f"Skipped {result['skipped']} windows. Checked raw paths, splits, point scores and data hashes.")
