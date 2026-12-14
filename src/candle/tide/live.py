"""Issue the exact same distribution that was evaluated, from a completed hour."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd
from threadpoolctl import threadpool_limits

from candle.core import QUANTILE_LEVELS, utc_timestamp
from candle.data.validate import iso
from .feeds import SYMBOLS
from .frame import BARRIERS, HOUR, Panel, panels
from .law import CALL, EITHER, MODEL, WARNING, Law, design
from .replay import ASSETS, CUTOFF, END, Laws, code_hash, fingerprint, learn, saved_report, verify


def evaluation(btc, basket, root: Path, *, save=True, fresh=False) -> tuple[dict, bool]:
    """Reuse scores only on the same data, source code and evaluation dates.

    Scores belong to reporting. Neither they nor the evaluation outcomes are
    passed into learn(), design(), or the prediction code.
    """
    path = root / "evaluation.json"
    if not fresh and path.is_file() and (root / "predictions.parquet").is_file():
        try:
            report = saved_report(root)
            if (report["model"] == MODEL and report["start"] == iso(CUTOFF) and report["end"] == iso(END)
                    and report["model_sha256"] == code_hash()
                    and report["evaluation_sha256"] == code_hash("metrics", "replay")
                    and report["train_sha256"] == fingerprint(btc, basket, CUTOFF - HOUR)
                    and report["data_sha256"] == fingerprint(btc, basket, END)):
                return report, True
        except (KeyError, OSError, TypeError, ValueError):
            pass
    result = verify(btc, basket)
    if save:
        result.save(root)
    return result.report, False


def _horizon(model: Law, panel: Panel, origin: pd.Timestamp) -> tuple[dict, dict | None]:
    hours = model.hours
    state = design(panel, hours)
    idx = pd.DatetimeIndex([origin])
    row = model.predict(panel, state, idx).iloc[0].to_dict()
    price = row.pop("price")
    target = iso(origin + hours * HOUR)
    checkpoints = []
    for elapsed in model.checkpoints:
        point = {k: row.pop(f"{k}_by_{elapsed}h") for k in ("prob_pump", "prob_dump", "prob_either")}
        checkpoints.append(dict(hours=elapsed, target_time=iso(origin + elapsed * HOUR), **point))
    threshold = BARRIERS[hours]
    label = {"Up": "Higher lean", "Down": "Lower lean", "No clear signal": "No clear signal"}
    row.update(
        hours=hours, target_time=target, threshold=threshold, warning_cutoff=WARNING,
        either_cutoff=EITHER, pump_price=price * (1 + threshold), dump_price=price * (1 - threshold),
        median_move=row["median"] / price - 1, checkpoints=checkpoints, verdict=label[row["signal"]],
        backtest=None,
    )
    daily = None
    if model.asset == "btc" and hours >= 24:
        p, size = model.coordinates(state, idx)
        q = model.quantiles(p, size, QUANTILE_LEVELS)[0]
        daily = {"days": hours // 24, "log_return_quantiles": q.tolist(), "prob_up": row["prob_up"]}
    return row, daily


@dataclass(frozen=True)
class Issue:
    panels: dict[str, Panel]
    snapshots: dict[str, dict]
    daily: dict


def issue(btc: pd.DataFrame, basket: Mapping[str, pd.DataFrame], *, as_of,
          laws: Laws | None = None) -> Issue:
    """No stale or cross-exchange fallback. Never advance or roll back an individual asset."""
    origin = utc_timestamp(as_of).floor("h")
    if pd.isna(origin) or origin < CUTOFF:
        raise ValueError(f"Tide v1 issues from {iso(CUTOFF)} onward")
    for key, bars in {"BTC": btc, **basket}.items():
        if origin - HOUR not in bars.index:
            raise ValueError(f"No completed {key}/USDT candle for {iso(origin)}. Run candle update.")
    if laws is None:
        laws = learn(btc, basket)
    inputs = panels(btc, basket, through=origin)
    snapshots, daily = {}, []
    with threadpool_limits(limits=1):
        for asset in ASSETS:
            panel = inputs[asset]
            rows = []
            for h in BARRIERS:
                model = laws[asset, h]
                if model.hours != h or utc_timestamp(model.last_outcome) >= CUTOFF:
                    raise ValueError("Invalid horizon or training cutoff for Tide")
                row, distribution = _horizon(model, panel, origin)
                rows.append(row)
                if distribution:
                    daily.append(distribution)
            snapshots[asset] = {
                "model": MODEL, "origin": iso(origin), "train_before": iso(CUTOFF),
                "origin_price": float(panel.price.loc[origin]) if asset == "btc" else 100.,
                "market": "Binance BTC/USDT" if asset == "btc" else "Equal-weight ex-BTC basket",
                "symbols": ["BTC"] if asset == "btc" else list(SYMBOLS),
                "measure": "hourly high and low" if asset == "btc" else "synchronized hourly closes",
                "call_cutoff": CALL, "horizons": rows,
            }
    forecast = {
        "model": MODEL, "origin": iso(origin), "origin_price": snapshots["btc"]["origin_price"],
        "levels": QUANTILE_LEVELS.tolist(), "horizons": daily,
    }
    json.dumps([forecast, snapshots], allow_nan=False)
    return Issue(inputs, snapshots, forecast)


def history_for(row: dict) -> dict:
    """Map the new test measures to the existing Eclipse level and direction labels."""
    return {
        "hit_rate": row["direction"]["accuracy"], "n": row["n"], "n_direction": row["n"],
        "always_up": row["direction"]["always_up"], "signal": row["signal"],
        "coverage_80": row["price"]["coverage_80"], "mae": row["price"]["mae"],
        "no_change_mae": row["price"]["no_change_mae"],
        "warnings": {
            side: {
                "hit_rate": row[side]["precision"], "n": row["n"],
                **{k: row[side][k] for k in ("alerts", "hits", "false_share", "false_alarm_rate", "recall")},
            } for side in ("pump", "dump", "either")
        },
    }
