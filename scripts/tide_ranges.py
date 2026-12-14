"""Supplementary post-hoc comparison of saved Tide 80% closing ranges, offline.

Run after candle backtest. Use --json for full precision. This diagnostic only
reads the cached bars and saved predictions. It never fits or modifies a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import audit_tide as audit
else:  # Direct invocation with python scripts/tide_ranges.py
    import audit_tide as audit

LOOKBACK = 30 * 24
DRAWS, SEED, MIN_BLOCKS = 2000, 1729, 12


def _trailing(close: pd.Series, h: int) -> pd.DataFrame:
    """Gross returns ending at t−719h through t. Any missing path invalidates the window."""
    close = close.where(np.isfinite(close) & (close > 0)).asfreq("h")
    complete = close.rolling(h + 1).count() == h + 1
    gross = (close / close.shift(h)).where(complete)
    history = gross.rolling(LOOKBACK, min_periods=LOOKBACK)
    return pd.DataFrame({"lo": history.quantile(.1), "hi": history.quantile(.9)})


def _score(actual, lo, hi):
    outside = np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)
    width = hi - lo
    score = width + 10 * outside
    return {
        "coverage_80": float((outside == 0).mean()) if len(score) else None,
        "width_80": float(width.mean()) if len(score) else None,
        "winkler_80": float(score.mean()) if len(score) else None,
    }, score


def _paired(times, tide, benchmark):
    """Resample paired block totals. Recompute the ratio, including partial blocks."""
    offsets = (times - times[0]) // (LOOKBACK * audit.HOUR) if len(times) else []
    bins, group = np.unique(offsets, return_inverse=True)
    n = len(bins)
    out = {
        "skill": float(1 - tide.sum() / benchmark.sum()) if benchmark.sum() else None,
        "skill_ci95": None, "blocks": n, "resamples": 0,
    }
    if n < MIN_BLOCKS:
        return out
    base = np.bincount(group, weights=benchmark)
    if np.count_nonzero(base) < MIN_BLOCKS:
        return out
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    denom = weights @ base
    valid = denom > 0
    if valid.mean() < .95:
        return out
    skills = 1 - (weights[valid] @ np.bincount(group, weights=tide)) / denom[valid]
    lo, hi = np.quantile(skills, [.025, .975])
    out["resamples"] = len(skills)
    if not np.isclose(lo, hi, rtol=1e-12, atol=1e-15):
        out["skill_ci95"] = [float(lo), float(hi)]
    return out


def _compare(frame, close, h):
    history = _trailing(close, h).reindex(frame.index)
    valid = history.notna().all(axis=1)
    matched = frame.loc[valid]
    lo, hi = history.loc[valid].mul(matched.price, axis=0).to_numpy().T
    actual = matched.actual.to_numpy()
    tide, loss = _score(actual, matched.lo_80.to_numpy(), matched.hi_80.to_numpy())
    benchmark, base = _score(actual, lo, hi)
    return {
        "hours": h, "original_n": len(frame), "matched_n": len(matched),
        "excluded": len(frame) - len(matched), "tide": tide, "trailing_30d": benchmark,
        **_paired(matched.index, loss, base),
    }


def ranges(home: Path, artifacts: Path | None = None) -> dict:
    directory = artifacts or home / "artifacts/tide"
    report = json.loads((directory / "evaluation.json").read_text())
    audit._fields(report, model="tide_v1", symbols=audit.SYMBOLS, train_before=report["start"])
    start, end = audit._hour(report["start"]), audit._hour(report["end"])
    rows = pd.read_parquet(directory / "predictions.parquet")
    digest = hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    audit._fields(report, predictions_sha256=digest)
    btc, gross = audit._raw(home, start, end, report)
    # Binance timestamps are opens. The basket compounds synchronized, equally
    # weighted one-hour gains. Retain missing levels so no return bridges a gap.
    times = btc.index + audit.HOUR
    closes = {
        "btc": pd.Series(btc.close.to_numpy(), index=times),
        "market": pd.Series(np.r_[np.nan, gross], index=times).cumprod(),
    }
    assets = {}
    for asset, close in closes.items():
        assets[asset] = {}
        for h in (1, 4, 24):
            f = rows.loc[(rows.asset == asset) & (rows.hours == h)]
            original = report["assets"][asset][str(h)]
            # Check the original non-overlapping grid, outcomes and point scores.
            skipped = audit._group(f, original, asset, h, start, end, btc, gross)
            result = _compare(f, close, h)
            assets[asset][str(h)] = dict(result, primary_skipped=skipped)
    return {
        **{k: report[k] for k in ("model", "start", "end", "data_sha256", "predictions_sha256")},
        "purpose": "Supplementary post-hoc comparison of 80% closing-price intervals. "
                   "The original test and its forecasts are unchanged.",
        "benchmark": "Linear 10th and 90th percentiles of the last 720 overlapping same-horizon "
                     "gross close returns, with hourly endpoints through the forecast origin. "
                     "Both methods exclude origins lacking a complete benchmark history.",
        "scoring": "Coverage includes endpoint touches. Mean width and Winkler score use USDT "
                   "for BTC and points on a basket starting at 100. Winkler adds ten times "
                   "the distance outside the interval to its width. Skill is one minus the "
                   "ratio of total Tide to benchmark scores. Positive favors Tide.",
        "uncertainty": {
            "method": "Approximate paired percentile bootstrap of consecutive 30-day UTC blocks "
                      "from the first matched origin, including a partial last block. "
                      "Few blocks and dependence across blocks limit precision. "
                      "Intervals are marginal with no adjustment for multiple comparisons.",
            "block_hours": LOOKBACK, "min_blocks": MIN_BLOCKS, "seed": SEED, "confidence": .95,
        },
        "assets": assets,
    }


def _display(report):
    for line in ("purpose", "benchmark", "scoring"):
        print(report[line])
    print(report["uncertainty"]["method"])
    for asset, horizons in report["assets"].items():
        for h, item in horizons.items():
            print(f"\n{asset} {h}h · {item['matched_n']:,} matched · {item['excluded']:,} excluded "
                  f"· {item['primary_skipped']:,} skipped in primary test · {item['blocks']} blocks")
            if not item["matched_n"]:
                continue
            for key, label in (("tide", "Tide"), ("trailing_30d", "Trailing 30 days")):
                s = item[key]
                print(f"  {label:16}   coverage {s['coverage_80']:.2%}   width {s['width_80']:10.4f} "
                      f"  Winkler {s['winkler_80']:10.4f}")
            ci, skill = item["skill_ci95"], item["skill"]
            interval = f"[{ci[0]:.2%}, {ci[1]:.2%}]" if ci else "unavailable"
            print(f"  Skill {skill:.2%}   approximate 95% interval {interval}" if skill is not None
                  else "  Skill unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, help="Directory containing evaluation.json and predictions.parquet")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ.get("CANDLE_HOME") or Path(__file__).resolve().parents[1]).expanduser()
    try:
        result = ranges(root, args.artifacts)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        _display(result)
