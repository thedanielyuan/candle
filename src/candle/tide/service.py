"""Tide's public workflow. The legacy model registry and blending code are never invoked."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from candle import __version__, data
from candle.config import Settings
from candle.core import utc_timestamp
from candle.data.validate import iso
from candle.market import market_snapshot, price_history
from candle.report import SCHEMA_VERSION, validate_report_data

from .feeds import SYMBOLS, load_market, update_market
from .forward import record_and_score
from .frame import SHORT, panels
from .law import MODEL
from .live import Issue, evaluation, history_for, issue
from .release import compare
from .replay import CUTOFF, END, saved_report
from .weights import fitted

log = logging.getLogger("candle.tide")


@dataclass(frozen=True)
class Results:
    report: dict
    directory: Path
    reused: bool


def _source(settings: Settings) -> None:
    if data.load_meta("btc_1h", settings).get("source") != "binance":
        raise ValueError("Tide requires Binance BTC/USDT. Refresh with candle update --full --source btc_1h.")


def _inputs(settings: Settings, as_of, *, update: bool):
    _source(settings)
    raw = data.load_all(settings)
    basket = update_market(settings.raw_dir, as_of) if update else load_market(settings.raw_dir)
    return raw, basket


def backtest(settings: Settings, options, reporter) -> Results:
    if options.start and utc_timestamp(options.start) != CUTOFF:
        raise ValueError(f"Tide v1 has a fixed test start of {iso(CUTOFF)}.")
    btc = data.load("btc_1h", settings)
    _source(settings)
    basket = load_market(settings.raw_dir)
    reporter.info(f"Verifying Tide on complete windows from {iso(CUTOFF)} to {iso(END)}.")
    directory = settings.artifacts_dir / "tide"
    report, reused = evaluation(btc, basket, directory, fresh=options.fresh)
    _, digest, _ = fitted(btc, basket, directory, cutoff=CUTOFF, fresh=options.fresh)
    if notice := compare(report, digest)["notice"]:
        reporter.warning(notice)
    return Results(report, directory, reused)


def _profile(settings: Settings, pair: Issue, evidence: dict, issued, *, basket, digest: str, record: bool) -> dict:
    # Attach historical scores only after prediction. An issued record contains
    # the estimates themselves, never the backtest or subsequent observations.
    for snapshot in pair.snapshots.values():
        snapshot["fit_sha256"] = digest
    forward = record_and_score(settings.artifacts_dir / "tide.jsonl", pair.snapshots, pair.panels,
                               issued, record=record, basket=basket)
    for asset, snapshot in pair.snapshots.items():
        for row in snapshot["horizons"]:
            row["backtest"] = history_for(evidence["assets"][asset][str(row["hours"])])
    btc = pair.snapshots["btc"]
    return {
        "model": MODEL, "fit_sha256": digest, "origin": btc["origin"], "origin_price": btc["origin_price"],
        "issued_at": iso(issued), "train_before": iso(CUTOFF), "forward": forward,
        "release": compare(evidence, digest),
        "outlook": {**btc, "horizons": [r for r in btc["horizons"] if r["hours"] in SHORT]},
        "market_outlook": pair.snapshots["market"],
        "horizons": [dict(r, days=r["hours"] // 24) for r in btc["horizons"] if r["hours"] >= 24],
        "backtest": {
            k: evidence[k] for k in ("start", "end", "train_sha256", "data_sha256",
                                     "model_sha256", "evaluation_sha256", "predictions_sha256")
        },
    }


def review(settings: Settings, now, *, diagnostics: bool) -> dict:
    raw, basket = _inputs(settings, now, update=False)
    directory = settings.artifacts_dir / "tide"
    laws, digest, _ = fitted(raw["btc_1h"], basket, directory, cutoff=CUTOFF, save=False)
    pair = issue(raw["btc_1h"], basket, as_of=now, laws=laws)
    evidence, _ = evaluation(raw["btc_1h"], basket, directory, save=False)
    result = _profile(settings, pair, evidence, now, record=False, basket=basket, digest=digest)
    result["as_of"] = iso(now)
    if diagnostics:
        result["evaluation"] = evidence
    return result


def rescore(settings: Settings, live: dict, now) -> dict:
    """Advance realized scores only. Keep the saved issue time and decision unchanged."""
    if not (settings.artifacts_dir / "tide.jsonl").exists():
        return live
    raw, basket = _inputs(settings, now, update=False)
    frame = panels(raw["btc_1h"], basket, through=now)
    bitcoin = {**live["outlook"], "horizons": live["outlook"]["horizons"] + live["horizons"][1:]}
    snapshots = {"btc": bitcoin, "market": live["market_outlook"]}
    scores = record_and_score(settings.artifacts_dir / "tide.jsonl", snapshots, frame,
                              now, record=False, basket=basket)
    for key in ("appended", "skipped_reason"):
        scores[key] = live["forward"][key]
    return {**live, "forward": scores}


def report_data(live: dict, now) -> dict:
    report = {
        "schema_version": SCHEMA_VERSION, "generated_at": iso(now), "tool_version": __version__,
        "spot": live["spot"], "forecast": live["forecast"], "history": live["history"],
    }
    validate_report_data(report)
    return report


def forecast(settings: Settings, options, *, now, reporter, spot=None):
    from candle import pipeline as host

    clock = time.perf_counter()
    start = host.utc_now() if now is None else utc_timestamp(now)
    updates = None
    if options.update:
        reporter.info("Refreshing public price and market data.")
        updates = data.update(settings=settings)
        for result in updates.values():
            if not result.ok or result.error:
                reporter.warning(f"Update of {result.name}: {result.error}")
    host.check_hourly_data(settings, now=start, update=updates)
    as_of = host.utc_now() if now is None else start
    origin = as_of.floor("h")
    raw, basket = _inputs(settings, as_of, update=options.update)
    btc = raw["btc_1h"]
    timings = {"update": time.perf_counter() - clock}
    clock = time.perf_counter()
    reporter.info(f"Forecasting BTC and the {len(SYMBOLS)}-asset basket with Tide.")
    directory = settings.artifacts_dir / "tide"
    laws, digest, _ = fitted(btc, basket, directory, cutoff=CUTOFF)
    pair = issue(btc, basket, as_of=as_of, laws=laws)
    timings["fit_predict"] = time.perf_counter() - clock
    clock = time.perf_counter()
    evidence, reused = evaluation(btc, basket, directory)
    timings["evaluation"] = time.perf_counter() - clock
    market = market_snapshot(raw, origin)
    if market is None:
        raise ValueError("Missing Bitcoin reference price")
    market["exchange"] = "Binance BTCUSDT"
    ticker = host._spot(raw, origin, market["price"], (spot or data.latest_price) if options.update else None,
                        settings, reporter)
    # A cold refresh can take time. Date the issue after fitting and verification.
    issued = host.utc_now() if now is None else start
    if issued.floor("h") != origin:
        raise ValueError("An hourly boundary passed during fitting. Retry to use the newly closed hour.")
    summary = _profile(settings, pair, evidence, issued, record=True, basket=basket, digest=digest)
    summary["spot"] = ticker
    series = pair.panels["btc"].price
    history = series[series.index.hour == origin.hour].dropna().tail(400)
    live = {
        "format": host.LIVE_FORMAT, **summary, "forecast": pair.daily, "market": market,
        "history": [{"time": iso(t), "close": float(c)} for t, c in history.items()],
        "evaluation": evidence,
    }
    news = host.get_news(settings, refresh=options.update, now=issued.to_pydatetime())
    live.update(news=news, intelligence=None)
    try:
        live["intelligence"] = host.get_intelligence(
            settings, news=news, refresh=options.update,
            now=None if now is None and options.update else issued.to_pydatetime(),
        )
    except Exception as exc:
        reporter.warning(f"Optional market context unavailable: {exc}")
        log.debug("Optional market context failed", exc_info=True)

    first = not host._live_path(settings).is_file()
    report = report_data(live, issued)
    stamped, latest, site = host._write_reports(settings, report, issued, live)
    prices = price_history(raw, origin, market["exchange"])
    host._atomic_write(settings.reports_dir / "bitcoin-prices.csv",
                       lambda tmp: prices.to_csv(tmp, date_format="%Y-%m-%dT%H:%M:%SZ"))
    host._write_json(host._live_path(settings), live)
    summary.update(report=str(stamped), site=str(site), weights=str(directory / "fit.npz"),
                   evaluation=str(directory / "evaluation.json"),
                   predictions=str(directory / "predictions.parquet"))
    return host.ForecastOutcome(live, summary, stamped, latest, reused, None, first, updates, timings)


def status(settings: Settings, now) -> dict:
    directory = settings.artifacts_dir / "tide"
    path = directory / "evaluation.json"
    run = None
    if path.is_file():
        try:
            record = saved_report(directory)
            run = {k: record[k] for k in ("model", "start", "end", "model_sha256")}
        except (KeyError, OSError, TypeError, ValueError):
            log.warning("Damaged test results. Run candle backtest --fresh.")
    path = settings.artifacts_dir / "live" / "forecast.json"
    live = None
    if path.is_file():
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("model") == MODEL:
            live = {k: item[k] for k in ("model", "issued_at", "origin", "forward")}
            if "release" in item:
                live["release"] = item["release"]
    return {"model": MODEL, "now": iso(now), "run": run, "live": live}
