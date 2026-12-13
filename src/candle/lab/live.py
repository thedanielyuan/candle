"""Fit the locked ensemble locally at the same monthly boundary as the replay."""
from __future__ import annotations

import json
from importlib.resources import files

import pandas as pd
from threadpoolctl import threadpool_limits

from candle.core import utc_timestamp
from candle.data.validate import iso
from .contest import TEST, average, predict
from .frame import BARRIERS, STEP, design, labels, training

MODEL = "hourly_direction_v3"


def record():
    """The packaged subset of the scored test report, never a model input."""
    return json.loads(files(__package__).joinpath("record.json").read_text())


def verdict(p, bands):
    """Keep a directional headline conditional on evidence at this strength."""
    confidence = max(p, 1-p)
    band = bands[2 if confidence >= .60 else 1 if confidence >= .55 else 0]
    lower = band["accuracy"][1]
    if confidence <= .55 or band["n"] < 50 or lower is None or lower <= .50:
        return "No edge right now"
    return "Likely higher" if p > .5 else "Likely lower"


def warning_record(score):
    result = {}
    for side in ("pump", "dump"):
        result[side] = {
            "alerts": score[side+"_alerts"], "n": score["n"],
            **{key: score[side+"_"+metric][0] for key, metric in (
                ("hit_rate", "hit"), ("false_share", "false"),
                ("false_alarm_rate", "fpr"), ("recall", "recall"),
            )},
        }
    return result


def forecast(hourly, as_of):
    at = utc_timestamp(as_of).floor("h")
    if at < utc_timestamp(TEST[1]) or hourly.empty or hourly.index[-1] + STEP < at:
        return None
    month = at.replace(day=1, hour=0)
    hourly = hourly.loc[month - pd.DateOffset(years=2, days=10):at - STEP]
    if "taker_buy_volume" not in hourly or len(hourly) < 4320:
        return None
    bars, x = design(hourly, at)
    if x.empty or x.index[-1] != at or x.iloc[-1].isna().any():
        return None
    price = float(bars.close.iloc[-1])
    selection = json.loads(files(__package__).joinpath("selection.json").read_text())
    report = record()
    horizons = []
    with threadpool_limits(limits=1):
        for h, threshold in BARRIERS.items():
            fit, past = training(x, labels(bars, h), month, h)
            if len(fit) < 4320:
                return None
            choice = selection[str(h)]
            names = set(choice["direction"] + choice["risk"])
            predictions = predict(fit, past, x.iloc[-1:], h, names)
            p, move, lo, hi, pump, dump = average(predictions, choice)[0].tolist()
            score = report[str(h)]["models"]["ensemble"]
            call = verdict(p, score["bands"])
            horizons.append({
                "hours": h, "target_time": iso(at + h * STEP),
                "prob_up": p, "expected_move": move, "expected_price": price * (1+move),
                "lo_80": price * (1+lo), "hi_80": price * (1+hi),
                "verdict": call, "high_conviction": call.startswith("Likely") and max(p, 1-p) >= .60,
                "signal": {"Likely higher":"Up", "Likely lower":"Down"}.get(call, "No clear signal"),
                "baseline_up": float(past.up.mean()), "reversal_up": bool(x.iloc[-1][f"r{h}"] < 0),
                "prob_pump": pump, "prob_dump": dump, "warning_cutoff": .2, "threshold": threshold,
                "warn_pump": pump >= .2, "warn_dump": dump >= .2,
                "pump_price": price*(1+threshold), "dump_price": price*(1-threshold),
                "baseline_pump": float(past.pump.mean()), "baseline_dump": float(past.dump.mean()),
                "backtest": {"warnings": warning_record(score), "hit_rate": score["accuracy"][0],
                             "n": score["n"], "n_direction": report[str(h)]["nonflat"],
                             "coverage_80": score["coverage"][0]},
            })
    return {"model": MODEL, "origin": iso(at), "origin_price": price, "horizons": horizons}
