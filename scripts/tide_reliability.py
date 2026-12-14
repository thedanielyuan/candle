"""Tabulate post-hoc reliability diagnostics from saved Tide predictions, offline.

Run after candle backtest. Use --json for full precision and explicit empty bins.
No forecasts are fit, recalibrated or selected here.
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

RISK = (0., .05, .10, .20, .30, .50, 1.)
CONFIDENCE = (.50, .55, .60, .65, .70, 1.)
SIDES = ("pump", "dump", "either")
THRESHOLDS = {1: .01, 4: .02, 24: .05}
WARNS = ("neither", "pump_only", "dump_only", "both")


def _overlap(pump, dump, either, events):
    """Which sides were warned about, kept separate from which sides touched."""
    positive, negative = pump >= .20, dump >= .20
    warned = positive.astype(int) + 2 * negative.astype(int)
    actual = events[0].astype(int) + 2 * events[1].astype(int)
    overlap = {}
    for index, name in enumerate(WARNS):
        rows = warned == index
        overlap[name] = {
            "n": int(rows.sum()),
            "also_either_warning": int((rows & (either >= .50)).sum()),
            "outcomes": {label: int((rows & (actual == k)).sum()) for k, label in enumerate(WARNS)},
        }
    # A diagnostic conditional on the future path, never a live call rule.
    one = events[0] ^ events[1]
    tied = pump == dump
    correct = (pump > dump) == events[0]
    credit = np.where(tied, .5, correct)
    return {
        "warning_groups": overlap,
        "single_touch": {
            "n": int(one.sum()), "pump": int((one & events[0]).sum()),
            "dump": int((one & events[1]).sum()), "tied": int((one & tied).sum()),
            "higher_probability_correct": float(credit[one].sum()),
        },
    }


def _timing_groups(frame, hours, probs, events, credit):
    """Check concentration and whether alerts came before the first large move.

    A quiet lookback means no *individual* grid window hit a barrier. A price
    can still drift by more than the threshold across the whole lookback.
    """
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or not index.is_monotonic_increasing:
        raise ValueError("expected increasing, timezone-aware forecast origins")
    index = index.tz_convert("UTC")
    grid = pd.date_range(index.min(), index.max(), freq=f"{hours}h")
    if not index.isin(grid).all():
        raise ValueError("off-grid forecast origin")
    flags = probs >= np.array([.20, .20, .50])[:, None]

    def stats(mask):
        sample = int(mask.sum())
        group = {"n": sample, "direction_accuracy": float(credit[mask].mean()) if sample else None}
        for side, y, a in zip(SIDES, events, flags):
            group[side] = {"events": int(y[mask].sum()), "alerts": int(a[mask].sum()),
                           "hits": int((y[mask] & a[mask]).sum())}
        return group

    months = index.strftime("%Y-%m")
    monthly = {m: stats(months == m) for m in months.unique()}
    past = pd.Series(events[2].astype(int), index=index).reindex(grid).shift(1)
    groups = {}
    for lookback in sorted({hours, 4, 24}):
        if lookback < hours:
            continue
        earlier = past.rolling(lookback // hours).sum().reindex(index).to_numpy()
        groups[str(lookback)] = {
            "quiet": stats(earlier == 0),
            "recent_move": stats(earlier > 0),
            "unknown": stats(~np.isfinite(earlier)),
        }
    return {"months": monthly, "previous_hours": groups}


def _reliability(prob, hit, edges, tied=None):
    """Bin raw, unrounded probabilities. Keep empty bins and the endpoint 1."""
    index = np.searchsorted(edges[1:-1], prob, side="right")

    def counts(mask):
        n = int(mask.sum())
        hits = hit[mask].sum().item()
        out = {
            "n": n, "hits": hits,
            "mean_probability": math.fsum(prob[mask]) / n if n else None,
            "observed_frequency": hits / n if n else None,
        }
        if tied is not None:
            out["tied"] = int(tied[mask].sum())
        return out

    return {
        **counts(np.ones(len(prob), dtype=bool)),
        "bins": [
            {"lower": lo, "upper": hi, **counts(index == i)}
            for i, (lo, hi) in enumerate(zip(edges, edges[1:]))
        ],
    }


def _group(frame, hours):
    if frame.empty or not frame.index.is_unique:
        raise ValueError("expected distinct forecast origins in each series")
    if not frame.threshold.eq(THRESHOLDS[hours]).fillna(False).all():
        raise ValueError("unexpected barrier threshold")
    prices = frame[["price", "actual"]].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("missing or invalid price")
    price, actual = prices.T
    probs = frame[["prob_up", "prob_pump", "prob_dump", "prob_either"]].to_numpy(dtype=float, na_value=np.nan)
    if not ((0 <= probs) & (probs <= 1)).all():
        raise ValueError("missing or invalid probability")
    up, pump, dump, either = probs.T
    if (either < np.maximum(pump, dump) - 1e-12).any() or (either > pump + dump + 1e-12).any():
        raise ValueError("inconsistent either probability")
    labels = frame[list(SIDES)]
    if not labels.isin([0, 1]).to_numpy().all():
        raise ValueError("missing or invalid outcome")
    events = labels.to_numpy(dtype=bool).T
    if not np.array_equal(events[0] | events[1], events[2]):
        raise ValueError("inconsistent either outcome")

    tied = up == .5
    credit = np.where(tied, .5, (up > .5) == (actual > price))
    direction = _reliability(np.maximum(up, 1 - up), credit, CONFIDENCE, tied)
    return {
        "n": len(frame), "threshold": THRESHOLDS[hours],
        "direction": {**direction, "flat": int((actual == price).sum())},
        **_overlap(pump, dump, either, events),
        **_timing_groups(frame, hours, probs.T[1:], events, credit),
        **{side: _reliability(p, y, RISK) for side, p, y in zip(SIDES, probs.T[1:], events)},
    }


def reliability(directory: Path) -> dict:
    rows = pd.read_parquet(directory / "predictions.parquet")
    digest = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    evaluation = directory / "evaluation.json"
    metadata = {}
    if evaluation.exists():
        report = json.loads(evaluation.read_text())
        if digest != report["predictions_sha256"]:
            raise ValueError("predictions_sha256 differs from evaluation.json")
        metadata = {k: report[k] for k in ("model", "start", "end")}
    assets = {}
    for asset in ("btc", "market"):
        assets[asset] = {}
        for hours in THRESHOLDS:
            group = rows.loc[(rows.asset == asset) & (rows.hours == hours)]
            try:
                assets[asset][str(hours)] = _group(group, hours)
            except ValueError as exc:
                raise ValueError(f"{asset} {hours}h: {exc}") from exc
    return {
        **metadata, "predictions_sha256": digest,
        "purpose": "Post-hoc diagnostic bins. Prespecified primary outcomes remain in evaluation.json. "
                   "Sparse bins can be noisy and observations can be dependent.",
        "bin_rule": "Rates are fractions. Lower edges included, upper edges excluded except 100%.",
        "direction_rule": "All forecasts, including abstentions. Confidence is max(p_up, 1 - p_up). "
                          "A flat close is non-up. Exact 50% probability ties get half a hit.",
        "risk_rule": "Hits count barrier touches. A path touching both sides counts once in either.",
        "overlap_rule": "Group the 20% side warnings independently of the 50% either warning. "
                        "Within each group count the four mutually exclusive realized outcomes. "
                        "Single-touch diagnostics compare the two predicted risks only on paths where "
                        "exactly one side eventually hit. Give equal probabilities half credit. "
                        "This outcome-defined subset is unavailable in advance.",
        "history_rule": "Group by UTC month of origin and by the immediately preceding full grid windows. "
                        "Quiet means no single previous window in the stated lookback hit either barrier. "
                        "Count incomplete or missing lookbacks as unknown. Use only the test-period grid.",
        "assets": assets,
    }


def _display(report):
    for name in ("purpose", "bin_rule", "direction_rule", "risk_rule", "overlap_rule", "history_rule"):
        print(report[name])
    for asset, horizons in report["assets"].items():
        for h, series in horizons.items():
            print(f"\n{asset} {h}h · ±{series['threshold']:.0%} · {series['n']:,} windows")
            print("Outcome    Probability      n   Hits  Predicted   Observed   Ties")
            for name in ("direction", *SIDES):
                for b in series[name]["bins"]:
                    if b["n"]:
                        label = f"{b['lower']:.0%}–{b['upper']:.0%}"
                        print(f"{name:10} {label:11} {b['n']:6} {b['hits']:6g}"
                              f" {b['mean_probability']:10.2%} {b['observed_frequency']:10.2%} {b.get('tied', ''):>6}")
            print("Side warnings   Total  Also ≥50%     None   Pump only   Dump only    Both")
            for name, row in series["warning_groups"].items():
                y = row["outcomes"]
                print(f"{name:14} {row['n']:6} {row['also_either_warning']:10} {y['neither']:8} "
                      f"{y['pump_only']:11} {y['dump_only']:11} {y['both']:7}")
            single = series["single_touch"]
            print(f"Higher-risk side hit on {single['higher_probability_correct']:g} of "
                  f"{single['n']} windows that eventually reached exactly one level.")
            for length, prior in series["previous_hours"].items():
                q = prior["quiet"]["either"]
                print(f"After {length} quiet hours, {q['hits']} hits from {q['alerts']} joint "
                      f"warnings and {q['events']} actual moves. Unknown history for {prior['unknown']['n']}.")


if __name__ == "__main__":
    root = Path(os.environ.get("CANDLE_HOME") or Path(__file__).resolve().parents[1]).expanduser()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=root / "artifacts/tide",
                        help="Directory containing predictions.parquet and optionally evaluation.json")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = reliability(args.artifacts)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        _display(result)
