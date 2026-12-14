"""Render a self-contained, offline inspector of a saved Tide holdout.

No network, fitting or training data are required. The checked-in evidence is
used by default. Pass --artifacts artifacts/tide to inspect a local rebuild.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.resources import files
from pathlib import Path

import pandas as pd
from jinja2 import Environment, StrictUndefined
from markupsafe import Markup

from candle.data.store import _atomic_write
from candle.tide.release import ORIGINAL
from candle.tide.replay import saved_report

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("price", "actual", "median", "lo_80", "hi_80", "lo_95", "hi_95", "prob_up",
          "prob_pump", "prob_dump", "prob_either", "pump", "dump")


def read_sample(path: Path, replay_digest: str, *, preview: bool = False) -> dict:
    """Check bundle integrity and identity without access to the original log."""
    sample = json.loads(path.read_text(encoding="utf-8"))
    digest = sample.pop("sha256")
    canonical = json.dumps(sample, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != digest:
        raise ValueError("Damaged live sample")
    if (sample["format"] != "tide-forward-sample/1" or sample["model"] != "tide_v1"
            or sample["fit_sha256"] != ORIGINAL["fit_sha256"] or replay_digest != ORIGINAL["predictions_sha256"]):
        raise ValueError("Live sample belongs to a different release")
    if sample["status"] not in {"fixed", "fixed_with_gaps"} and not (preview and sample["status"] == "preview"):
        raise ValueError("A partial live sample requires explicit --forward")
    if (len(sample["issues"]) != sample["issued"] or
            any(r["fit_sha256"] != sample["fit_sha256"] for r in sample["issues"])):
        raise ValueError("Inconsistent live sample")
    return dict(sample, sha256=digest)


def payload(directory: Path, *, forward: Path | None = None) -> dict:
    report = saved_report(directory)
    data = pd.read_parquet(directory / "predictions.parquet")
    digest = hashlib.sha256(data.to_csv(float_format="%.12g").encode()).hexdigest()
    if digest != report["predictions_sha256"] or report["model"] != "tide_v1":
        raise ValueError("Unexpected model or prediction digest")
    groups = {}
    count = 0
    for asset, scores in report["assets"].items():
        groups[asset] = {}
        for key, score in scores.items():
            subset = data.loc[(data.asset == asset) & (data.hours == int(key))]
            if (len(subset) != score["n"] or subset.index.has_duplicates
                    or not subset.index.is_monotonic_increasing or subset.index.tz is None
                    or not subset.index.equals(subset.index.floor("h"))
                    or not subset.threshold.eq(score["threshold"]).all()
                    or subset[list(FIELDS)].isna().any(axis=None)):
                raise ValueError(f"Invalid series for {asset} {key}h")
            count += len(subset)
            groups[asset][key] = [
                [int(t.timestamp()), *values]
                for t, *values in subset[list(FIELDS)].itertuples(index=True, name=None)
            ]
    if count != len(data):
        raise ValueError("Unrecognized rows")
    document = {"report": report, "fields": ["origin", *FIELDS], "data": groups, "count": count}
    latency_path = directory / "latency.json"
    if latency_path.exists():
        latency = json.loads(latency_path.read_text(encoding="utf-8"))
        if latency["predictions_sha256"] != digest:
            raise ValueError("Timing results refer to a different replay")
        for key, measures in latency["assets"]["btc"].items():
            primary = report["assets"]["btc"][key]
            for side in ("pump", "dump", "either"):
                row = measures[side]
                earlier = row["hits_in_first_minutes"]
                if (row["alerts"] != primary[side]["alerts"] or row["hits"] != primary[side]["hits"]
                        or not 0 <= earlier["1"] <= earlier["5"] <= earlier["15"] <= row["hits"]
                        or row["hits_with_5m_lead"] + earlier["5"] != row["hits"]):
                    raise ValueError("Timing results disagree with saved warnings")
        document["timing"] = latency["assets"]["btc"]
    if forward is not None or (directory / "forward-sample.json").exists():
        document["forward"] = read_sample(
            forward or directory / "forward-sample.json", digest, preview=forward is not None,
        )
    return document


def render(directory: Path, *, forward: Path | None = None) -> str:
    document = payload(directory, forward=forward)
    root = files("candle.report").joinpath("templates")
    template = Environment(autoescape=True, undefined=StrictUndefined).from_string(
        root.joinpath("tide_explorer.html.j2").read_text(encoding="utf-8")
    )
    return template.render(
        document=document,
        css=Markup(root.joinpath("tide_explorer.css").read_text(encoding="utf-8")),
        js=Markup(root.joinpath("tide_explorer.js").read_text(encoding="utf-8")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "evidence/tide-v1")
    parser.add_argument("--forward", type=Path, help="Include an explicit live check or labeled preview")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/tide-evidence.html")
    args = parser.parse_args()
    try:
        page = render(args.artifacts, forward=args.forward)
        _atomic_write(args.output, lambda tmp: tmp.write_text(page, encoding="utf-8"))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}")
