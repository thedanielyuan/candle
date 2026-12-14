"""Fitting and verification use different, physically truncated inputs.

The v1 release has a single training cutoff. A new candle changes the observed
state, never the fitted weights or the reference paths. Test outcomes do not
update the model. All returned scores can be reproduced from the saved rows.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from candle.core import utc_timestamp
from candle.data.store import _atomic_write
from candle.data.validate import iso
from .feeds import SYMBOLS
from .frame import BARRIERS, COLUMNS, HOUR, START, Panel, panels
from .law import CALL, EITHER, MODEL, WARNING, Law, design, events, fit
from .metrics import evaluate

CUTOFF = utc_timestamp("2026-01-01")
END = utc_timestamp("2026-12-13")
ASSETS = ("btc", "market")
Laws = dict[tuple[str, int], Law]


def _input(btc, basket, through):
    if set(basket) != set(SYMBOLS):
        raise ValueError("Tide requires exactly the eight specified market constituents")
    end = utc_timestamp(through)
    if end != end.floor("h"):
        raise ValueError("Tide split boundaries must fall on UTC hours")
    return {k: f.loc[(f.index >= START) & (f.index < end), list(COLUMNS)]
            for k, f in {"BTC": btc, **basket}.items()}


def fingerprint(btc, basket, through) -> str:
    """Hash just the timestamps and input values the model is allowed to read."""
    sha = hashlib.sha256()
    for symbol, raw in sorted(_input(btc, basket, through).items()):
        sha.update(symbol.encode("ascii"))
        sha.update(raw.index.as_unit("ns").asi8.astype("<i8").tobytes())
        sha.update(raw.to_numpy(dtype="<f8").tobytes())
    return sha.hexdigest()


def code_hash(*files) -> str:
    sha = hashlib.sha256()
    for name in files or ("frame", "law"):
        sha.update(Path(__file__).with_name(f"{name}.py").read_bytes())
    return sha.hexdigest()


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def saved_report(root: Path) -> dict:
    """Only reuse a complete report and prediction pair from the same save."""
    checks = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
    payload = (root / "evaluation.json").read_bytes()
    if (checks["evaluation"] != hashlib.sha256(payload).hexdigest()
            or checks["predictions"] != _digest(root / "predictions.parquet")):
        raise ValueError("Incomplete or damaged Tide evaluation cache")
    return json.loads(payload)


def learn(btc: pd.DataFrame, basket: Mapping[str, pd.DataFrame], cutoff=CUTOFF) -> Laws:
    """Only provide bars whose close is strictly earlier than the first test origin."""
    stop = utc_timestamp(cutoff)
    raw = _input(btc, basket, stop - HOUR)
    training = panels(raw.pop("BTC"), raw, through=stop - HOUR)
    with threadpool_limits(limits=1):
        return {(k, h): fit(panel, h, stop) for k, panel in training.items() for h in BARRIERS}


def _window(law: Law, panel: Panel, start, end) -> tuple[pd.DataFrame, int]:
    """Issue estimates first. Join outcomes only after the forecasts are complete."""
    h = law.hours
    grid = pd.date_range(start, end - h * HOUR, freq=h * HOUR, name="origin")
    x = design(panel, h)
    available = x.valid().reindex(grid, fill_value=False)
    origins = grid[available]
    f = law.predict(panel, x, origins)
    y = panel.paths(h)
    realized = events(y, h)
    f["actual"] = y.actual.reindex(origins)
    f[["pump", "dump"]] = realized.reindex(origins)
    f["either"] = f.pump | f.dump
    f["threshold"] = BARRIERS[h]
    for elapsed in law.checkpoints:
        early = events(panel.paths(elapsed), h)
        early["either"] = early.pump | early.dump
        for side in early:
            f[f"{side}_by_{elapsed}h"] = early[side].reindex(origins)
    # A stronger reference than a static event rate. At t, use only historical
    # paths *ending* at or before t. This reference is never a feature.
    if h <= 24:
        realized["either"] = realized.pump | realized.dump
        past = realized.where(y.actual.notna()).shift(h).rolling(30 * 24).mean()
        for side in realized:
            f[f"recent_{side}"] = past[side].reindex(origins)
    f = f.loc[f.actual.notna()].copy()
    return f, len(grid)


def _details(law: Law, frame: pd.DataFrame, scheduled: int, resamples: int) -> dict:
    s = evaluate(frame, law.hours, resamples=resamples)
    s.update({
        "scheduled": scheduled, "skipped": scheduled - len(frame), "threshold": BARRIERS[law.hours],
        "train_n": law.n, "train_start": law.first, "last_train_origin": law.last,
        "last_train_outcome": law.last_outcome,
    })
    for side in ("pump", "dump", "either"):
        checkpoints = {}
        for elapsed in law.checkpoints:
            event = f"{side}_by_{elapsed}h"
            prob, actual = frame["prob_" + event], frame[event]
            checkpoints[str(elapsed)] = {
                "events": int(actual.sum()), "rate": float(actual.mean()),
                "mean_probability": float(prob.mean()), "brier": float(((prob - actual) ** 2).mean()),
                "hits_by_then": int((frame[f"warn_{side}"] & actual).sum()),
            }
        s[side]["by_hours"] = checkpoints
        k = f"recent_{side}"
        if k not in frame:
            continue
        common = frame.loc[frame[k].notna()]
        base = (common[k] - common[side]) ** 2
        loss = (common[f"prob_{side}"] - common[side]) ** 2
        s[side]["recent_n"] = len(common)
        s[side]["recent_brier"] = float(base.mean()) if len(common) else None
        s[side]["skill_vs_recent"] = float(1 - loss.sum() / base.sum()) if base.sum() else None
    return s


@dataclass(frozen=True)
class Replay:
    report: dict
    rows: pd.DataFrame

    def save(self, root: Path) -> None:
        path = root / "predictions.parquet"
        checks = {}

        def write_rows(tmp):
            self.rows.to_parquet(tmp, index=True)
            checks["predictions"] = _digest(tmp)

        _atomic_write(path, write_rows)
        payload = (json.dumps(self.report, indent=2, allow_nan=False) + "\n").encode()
        checks["evaluation"] = hashlib.sha256(payload).hexdigest()
        _atomic_write(root / "evaluation.json", lambda tmp: tmp.write_bytes(payload))
        _atomic_write(root / "checksums.json", lambda tmp: tmp.write_text(json.dumps(checks), encoding="utf-8"))


def verify(btc: pd.DataFrame, basket: Mapping[str, pd.DataFrame], *,
           start=CUTOFF, end=END, resamples: int = 2000) -> Replay:
    """Expanding pre-split fit, then a completely fixed out-of-time evaluation."""
    start, end = utc_timestamp(start), utc_timestamp(end)
    if end - start < max(BARRIERS) * HOUR:
        raise ValueError("Tide verification needs at least 30 full days after training")
    laws = learn(btc, basket, start)
    raw = _input(btc, basket, end)
    if any(f.empty or f.index.max() < end - HOUR for f in raw.values()):
        raise ValueError(f"Incomplete test data through {iso(end)}. Run candle update.")
    panel = panels(raw.pop("BTC"), raw, through=end)
    scores = {a: {} for a in ASSETS}
    blocks = []
    with threadpool_limits(limits=1):
        for (asset, hours), model in laws.items():
            frame, scheduled = _window(model, panel[asset], start, end)
            if frame.empty:
                raise ValueError(f"No complete {asset} {hours}h test windows")
            scores[asset][str(hours)] = _details(model, frame, scheduled, resamples)
            blocks.append(frame.assign(asset=asset, hours=hours, deadline=frame.index + hours * HOUR))
    rows = pd.concat(blocks).rename_axis("origin")
    report = {
        "model": MODEL, "start": iso(start), "end": iso(end), "train_before": iso(start),
        "symbols": list(SYMBOLS), "warning_cutoff": WARNING, "either_cutoff": EITHER, "call_cutoff": CALL,
        "model_sha256": code_hash(), "evaluation_sha256": code_hash("metrics", "replay"),
        "train_sha256": fingerprint(btc, basket, start - HOUR),
        "data_sha256": fingerprint(btc, basket, end),
        "predictions_sha256": hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "assets": scores,
    }
    return Replay(report, rows)
