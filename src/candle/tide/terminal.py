"""Human-readable views for Tide. JSON callers receive the unrounded results."""
from __future__ import annotations

import pandas as pd

from candle.cli import _cells, _pct, _print_table, _say, _when


def _window(hours):
    return f"{hours}h" if hours <= 24 else f"{hours // 24}d"


def _rows(out, headers, rows):
    _print_table(out, [(s, "right" if i else "left") for i, s in enumerate(headers)], rows)


def _risk(row, side):
    p = row["prob_" + side]
    threshold = row["either_cutoff" if side == "either" else "warning_cutoff"]
    if row["warn_" + side]:
        return _pct(p) + " !"
    return "<" + _pct(threshold, 0) if _pct(p) == _pct(threshold) else _pct(p)


def results(out, report: dict):
    _say(out, f"Tide · {report['start'][:10]} to {report['end'][:10]} UTC", "bold")
    _say(out, f"Training outcomes end before {_when(report['train_before'])}. Test windows do not overlap.")
    for asset, unit in (("btc", "BTC/USDT"), ("market", "Ex-BTC basket · index points")):
        _say(out, unit, "bold")
        prices, moves = [], []
        for row in report["assets"][asset].values():
            h = _window(row["hours"])
            d, p, signal = row["direction"], row["price"], row["signal"]
            prices.append(_cells(h, row["n"], _pct(d["accuracy"]), _pct(d["always_up"]),
                                 f"{p['mae']:,.3f}", f"{p['no_change_mae']:,.3f}", _pct(p["coverage_80"]),
                                 signal["calls"], _pct(signal["precision"])))
            if row["hours"] <= 24:
                for side in ("pump", "dump", "either"):
                    s = row[side]
                    moves.append(_cells(f"{h} {side}", _pct(s["rate"]), f"{s['hits']}/{s['alerts']}",
                                        _pct(s["precision"]), _pct(s["recall"]), _pct(s["false_share"]),
                                        f"{s['brier']:.4f}", f"{s['baseline_brier']:.4f}"))
        _rows(out, ["Time", "Tests", "Right", "Always up", "MAE", "Flat MAE", "In 80%", "Calls", "Call hit"], prices)
        _rows(out, ["Move", "Rate", "Hit/alert", "Hit", "Recall", "False", "Brier", "Base"], moves)
    _say(out, "MAE is the mean absolute median error. Flat MAE assumes no price change. Lower is better.")
    _say(out, "A side warning needs 20% risk. Either needs 50%. Calls require 60% on one side at 1h or 4h.")
    _say(out, "False is the share of warnings that missed. Recall is the share of actual events caught.")


def summary(out, result: dict, now: pd.Timestamp):
    _say(out, f"Tide · BTC/USDT {result['origin_price']:,.2f} · {_when(result['origin'])}", "bold")
    if notice := result.get("release", {}).get("notice"):
        _say(out, notice, "yellow")
    for asset in ("outlook", "market_outlook"):
        snapshot = result[asset]
        horizons = snapshot["horizons"]
        if asset == "outlook":
            horizons = [*horizons, *result["horizons"][1:]]
        _say(out, snapshot["market"] + (" · starts at 100" if asset == "market_outlook" else ""), "bold")
        prices, moves, earlier = [], [], []
        for row in horizons:
            duration = _window(row["hours"])
            end = pd.Timestamp(row["target_time"])
            if end <= now:
                _say(out, f"{duration} expired at {_when(row['target_time'])}.")
                continue
            prices.append(_cells(duration, end.strftime("%d %b %H:%M"), f"{row['median']:,.2f}",
                                  f"{row['lo_80']:,.2f}–{row['hi_80']:,.2f}",
                                  _pct(row["prob_up"]), row["signal"]))
            if row["hours"] <= 24:
                odds = [_risk(row, side) for side in ("pump", "dump", "either")]
                moves.append(_cells(duration, "±" + _pct(row["threshold"], 0),
                                    f"{row['pump_price']:,.2f}", odds[0], f"{row['dump_price']:,.2f}",
                                    odds[1], odds[2]))
            for p in row["checkpoints"]:
                t = pd.Timestamp(p["target_time"])
                if t > now:
                    earlier.append(_cells(t.strftime("%d %b %H:%M"), _pct(p["prob_pump"]),
                                          _pct(p["prob_dump"]), _pct(p["prob_either"])))
        _rows(out, ["Time", "End UTC", "Median", "80% range", "P(up)", "Call"], prices)
        _rows(out, ["Time", "Move", "Upper", "Pump", "Lower", "Dump", "Either"], moves)
        if earlier:
            _rows(out, ["±2% by UTC", "Pump", "Dump", "Either"], earlier)
        for row in horizons:
            if row["signal"] == "No clear signal" or pd.Timestamp(row["target_time"]) <= now:
                continue
            calls = row["backtest"]["signal"]
            _say(out, f"{row['hours']}h · Of {calls['calls']:,} historical calls in both directions, "
                      f"{calls['hits']:,} were correct ({_pct(calls['precision'])}).")
    _say(out, "The basket resets to 100 at each origin, with equal hourly weights in " +
         ", ".join(result["market_outlook"]["symbols"]) + ".")
    _say(out, "! marks ≥20% per side or ≥50% either way. BTC uses highs and lows. The basket uses hourly closes.")
    _say(out, "Both sides can hit. Windows include time already elapsed. Calls require 60% at 1h or 4h.")
    _say(out, "Directional odds can be overconfident. Use candle backtest to see hit rates and missed moves.")
    _say(out, f"On-time issues recorded locally · {result['forward']['records']}")
    if result["forward"]["skipped_reason"] == "late":
        _say(out, "After the five-minute cutoff. This forecast is excluded from live scoring.")
    if result["forward"]["records"]:
        rows = []
        for asset, name in (("btc", "BTC"), ("market", "Basket")):
            for row in result["forward"]["assets"][asset].values():
                if not row["n"] or row["hours"] > 24:
                    continue
                risk = row.get("either", {})
                rows.append(_cells(name + " " + _window(row["hours"]), row["n"], _pct(row["accuracy"]),
                                   f"{row['mae']:,.3f}", f"{row['no_change_mae']:,.3f}",
                                   f"{risk.get('hits', 0)}/{risk.get('alerts', 0)}"))
        if rows:
            _rows(out, ["Live", "Scored", "Right", "MAE", "Flat MAE", "Either hits"], rows)
            _say(out, "The 4h and 24h live forecasts overlap. Either hits are per warning.")
    if "site" in result:
        _say(out, f"Dashboard  {result['site']}")
        _say(out, f"Report  {result['report']}")
    _say(out, "Historical estimates can be wrong. Not financial advice.", "dim")


def status(out, info, settings):
    run, snapshot = info["run"], info["live"]
    _say(out, "Tide · local BTC and basket model", "bold")
    if not (settings.raw_dir / "btc_1h.parquet").exists():
        _say(out, "No data yet. Run candle update.")
    if not (settings.raw_dir / "tide" / "binance-spot-1h.parquet").exists():
        _say(out, "Basket history missing. Run candle update.")
    _say(out, f"Tested {run['start'][:10]} to {run['end'][:10]} UTC." if run else "Run candle backtest to verify Tide.")
    if snapshot:
        _say(out, f"Forecast from {_when(snapshot['origin'])}. Issued {_when(snapshot['issued_at'])}.")
        if notice := snapshot.get("release", {}).get("notice"):
            _say(out, notice, "yellow")
        _say(out, f"Live ledger · {snapshot['forward']['records']} on-time forecast pairs.")
        _say(out, f"Dashboard  {settings.reports_dir / 'site/index.html'}")
    else:
        _say(out, "No Tide forecast yet. Run candle forecast.")
        if not (settings.artifacts_dir / "tide.jsonl").exists():
            _say(out, "Ledger: empty. Only on-time Tide forecasts enter the live record.")
