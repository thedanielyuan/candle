"""Check every UTC start offset against the fixed Tide replay, offline.

Run after candle backtest. Use --json for all individual phases and pooled scores.
Each offset contains disjoint windows. Offsets share outcomes, so the spread
describes sensitivity to the schedule and is not a confidence interval.
"""
from __future__ import annotations

import argparse
import json
from statistics import median

import pandas as pd
from threadpoolctl import threadpool_limits

from candle import data
from candle.config import get_settings
from candle.data.validate import iso
from candle.tide import replay
from candle.tide.feeds import SYMBOLS, load_market
from candle.tide.frame import BARRIERS, HOUR, SHORT, panels
from candle.tide.law import CALL, EITHER, MODEL, WARNING
from candle.tide.metrics import issued_summary

SIDES = ("pump", "dump", "either")


def _summary(frame, scheduled):
    """Recompute all ratios on their own denominators, including the pooled ratios."""
    s = issued_summary(frame)
    flat = s["no_change_mae"]
    s.update(scheduled=scheduled, skipped=scheduled - len(frame),
             mae_skill=1 - s["mae"] / flat if flat else None)
    s["signal"]["abstentions"] = s["n"] - s["signal"]["calls"]
    for side in SIDES:
        w = s[side]
        w["rate"] = w["events"] / s["n"] if s["n"] else None
        w["misses"] = w["events"] - w["hits"]
    return s


def _spread(values):
    """One vote per offset. An undefined precision is never a zero."""
    if isinstance(values[0], dict):
        return {k: _spread([v[k] for v in values]) for k in values[0]}
    defined = [v for v in values if v is not None]
    return {"defined": len(defined), "min": min(defined, default=None),
            "median": median(defined) if defined else None, "max": max(defined, default=None)}


def _points(d):
    return {k: _points(v) if isinstance(v, dict) else v for k, v in d.items() if k not in ("ci95", "uncertainty")}


def _check_primary(primary, law, frame, scheduled):
    """Check every original row and point estimate before comparing schedules."""
    rows = primary.rows
    expected = rows.loc[(rows.asset == law.asset) & (rows.hours == law.hours)]
    actual = frame.assign(deadline=frame.index + law.hours * HOUR)
    scores = replay._details(law, frame, scheduled, resamples=0)
    saved = primary.report["assets"][law.asset][str(law.hours)]
    try:
        pd.testing.assert_frame_equal(actual, expected[actual.columns], check_freq=False,
                                      check_dtype=False, check_exact=True)
        pd.testing.assert_frame_equal(pd.json_normalize(_points(scores)), pd.json_normalize(_points(saved)),
                                      check_like=True, check_exact=True)
    except AssertionError as exc:
        raise ValueError(f"{law.asset} {law.hours}h offset zero differs from the primary replay") from exc


def sensitivity(btc, basket, primary, *, start=replay.CUTOFF, end=replay.END):
    """Fit once on the release history. Move only the first test origin of each grid."""
    identity = {
        "model": MODEL, "symbols": list(SYMBOLS), "start": iso(start), "end": iso(end),
        "train_before": iso(start), "warning_cutoff": WARNING, "either_cutoff": EITHER,
        "call_cutoff": CALL, "model_sha256": replay.code_hash(),
        "evaluation_sha256": replay.code_hash("metrics", "replay"),
        "train_sha256": replay.fingerprint(btc, basket, start - HOUR),
        "data_sha256": replay.fingerprint(btc, basket, end),
    }
    for k, v in identity.items():
        if primary.report[k] != v:
            raise ValueError(f"Primary replay mismatch in {k}")
    laws = replay.learn(btc, basket, start)
    views = panels(btc, basket, through=end)
    assets = {a: {} for a in replay.ASSETS}
    with threadpool_limits(limits=1):
        for asset, view in views.items():
            for h in SHORT:
                law = laws[asset, h]
                phases, blocks = [], []
                for offset in range(h):
                    frame, scheduled = replay._window(law, view, start + offset * HOUR, end)
                    if offset == 0:
                        _check_primary(primary, law, frame, scheduled)
                    phases.append(_summary(frame, scheduled))
                    blocks.append(frame)
                pooled = _summary(pd.concat(blocks).sort_index(), sum(p["scheduled"] for p in phases))
                assets[asset][str(h)] = {
                    "threshold": BARRIERS[h], "train_n": law.n, "last_train_outcome": law.last_outcome,
                    "spread": _spread(phases), "pooled": {"overlapping": h > 1, **pooled},
                    "offsets": [{"offset_hours": k, **phase} for k, phase in enumerate(phases)],
                }
    return {
        **identity, "primary_predictions_sha256": primary.report["predictions_sha256"],
        "zero_offset_matches_primary": True,
        "schedule": "Offset k starts k hours after the UTC cutoff, then every horizon hours through the final complete window.",
        "interpretation": "Pooled 4h and 24h windows overlap. Counts include repeated exposure to the same moves. "
                          "No confidence intervals. Spread uses each defined offset once. Rates are fractions.",
        "assets": assets,
    }


def _display(report):
    print("Offset zero matches the primary replay. Pooled 4h and 24h windows overlap. No confidence intervals.")
    print("The minimum, median and maximum use each defined offset once. See --json for each offset.")
    for asset, horizons in report["assets"].items():
        for h, block in horizons.items():
            p, spread = block["pooled"], block["spread"]
            print(f"{asset} {h}h · {p['n']:,} windows · {p['skipped']:,} skipped · "
                  f"MAE {p['mae']:.4f} vs flat {p['no_change_mae']:.4f}")
            print(f"  {p['signal']['calls']:,} calls · {p['signal']['abstentions']:,} abstentions · "
                  + " · ".join(f"{p[side]['alerts']:,} {side} alerts" for side in SIDES))
            print("  Rates               pooled     min    median     max")
            for name, value, bounds in [
                ("Direction", p["accuracy"], spread["accuracy"]),
                ("Always up", p["always_up"], spread["always_up"]),
                ("Call precision", p["signal"]["precision"], spread["signal"]["precision"]),
                *((f"{side} {metric}", p[side][metric], spread[side][metric])
                  for side in SIDES for metric in ("precision", "recall")),
            ]:
                rates = [value, bounds["min"], bounds["median"], bounds["max"]]
                print(f"  {name:17}" + "".join(f"{r:9.2%}" if r is not None else "      n/a" for r in rates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print all offset and pooled results")
    args = parser.parse_args()
    settings = get_settings()
    root = settings.artifacts_dir / "tide"
    try:
        primary = replay.Replay(replay.saved_report(root), pd.read_parquet(root / "predictions.parquet"))
        if data.load_meta("btc_1h", settings).get("source") != "binance":
            raise ValueError("Expected Binance BTC/USDT bars")
        result = sensitivity(data.load("btc_1h", settings), load_market(settings.raw_dir), primary)
    except (KeyError, OSError, TypeError, ValueError, data.DataMissing, data.SourceError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        _display(result)
