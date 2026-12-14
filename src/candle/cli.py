"""The ``candle`` command line, including the independent ``mirror`` forecaster.

Tide fits locally from public spot candles. Expected problems
(no data yet, stale prices, unknown model names, ...) end with a one-line message saying what to
do and exit code 1; usage errors exit with code 2.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from time import sleep
from typing import Any, Callable, Collection, Iterator, NoReturn, Optional, Sequence

import pandas as pd
import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Column, Table
from rich.text import Text

from . import __version__, data, pipeline
from .config import Settings, get_settings
from .core import HORIZONS, utc_timestamp
from .tide.feeds import update_market
from .tide.frame import BARRIERS
from .tide.law import MODEL as TIDE, WARNING as TRIGGER

app = typer.Typer(
    name="candle",
    help=(
        "Tide forecasts Bitcoin and an eight-asset crypto basket using public market data. "
        "Run `candle dashboard --open` for prices, risks and test scores. Not financial advice."
    ),
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

_HANDLER_NAME = "candle-cli"
_NOT_ADVICE = (
    "Not financial advice. The ranges describe uncertainty; they are not a prediction of direction "
    "and not a recommendation to do anything."
)


# --------------------------------------------------------------------------------------
# output plumbing
# --------------------------------------------------------------------------------------


class _StderrHandler(logging.StreamHandler):
    """A log handler that writes to whatever ``sys.stderr`` is when a record arrives."""

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def _configure_logging(verbose: bool) -> None:
    logger = logging.getLogger("candle")
    handler = next((h for h in logger.handlers if h.get_name() == _HANDLER_NAME), None)
    if handler is None:
        handler = _StderrHandler()
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    handler.setLevel(logging.INFO if verbose else logging.WARNING)
    logger.setLevel(logging.INFO if verbose else logging.NOTSET)


def _console(stderr: bool = False) -> Console:
    """A console on stdout (or stderr); wide enough for the tables when not a terminal."""
    console = Console(stderr=stderr)
    if not console.is_terminal:
        console = Console(stderr=stderr, width=140)
    elif console.is_dumb_terminal and os.environ.get("COLUMNS", "").isdigit():
        # Rich defaults to 80 in a dumb terminal even when the shell gives a narrower width.
        console = Console(stderr=stderr, width=max(1, int(os.environ["COLUMNS"])), height=25)
    return console


def _say(console: Console, message: str, style: str | None = None) -> None:
    """Print plain text (no markup, no wrapping: messages contain brackets and long paths)."""
    console.print(Text(message, style=style or ""), soft_wrap=True)


def _fail(message: str) -> NoReturn:
    _say(_console(stderr=True), f"error: {message}", "bold red")
    raise typer.Exit(1)


@contextmanager
def _expected_errors() -> Iterator[None]:
    """Turn the pipeline's expected failures into a one-line message and exit code 1."""
    try:
        yield
    except pipeline.PipelineError as exc:
        _fail(str(exc))
    except data.DataMissing as exc:
        _fail(f"no data yet: run `candle update` ({exc})")


class _CliReporter(pipeline.Reporter):
    """Prints the pipeline's messages and shows a progress bar during the long steps."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self._progress: Progress | None = None
        self._task: Any = None

    def info(self, message: str) -> None:
        _say(self.console, message)

    def warning(self, message: str) -> None:
        _say(self.console, f"warning: {message}", "yellow")

    def start(self, label: str) -> None:
        _say(self.console, label, "dim")
        self._progress = Progress(  # in a narrow terminal the text wraps instead of being cut
            TextColumn("{task.description}", table_column=Column(overflow="fold")),
            BarColumn(),
            MofNCompleteColumn(table_column=Column(overflow="fold")),
            TimeElapsedColumn(table_column=Column(overflow="fold")),
            console=self.console,
            transient=True,
        )
        self._progress.start()
        self._task = None

    def progress(self, done: int, total: int, model: str) -> None:
        if self._progress is None:
            return
        if self._task is None:
            self._task = self._progress.add_task("blocks", total=total)
        self._progress.update(self._task, completed=done, total=total, description=f"blocks (last: {model})")

    def stop(self) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None


def _settings() -> Settings:
    return get_settings()


# --------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------


def _usd(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"${x:,.0f}"


def _pct(x: float | None, digits: int = 1, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{100 * x:+.{digits}f}%" if signed else f"{100 * x:.{digits}f}%"


def _p(x: float | None) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _when(iso: str | None) -> str:
    if not iso:
        return "-"
    return pd.Timestamp(iso).strftime("%Y-%m-%d %H:%M UTC")


def _days(h: int) -> str:
    return "1 day" if h == 1 else f"{h} days"


def _cells(*values: Any) -> list[Text]:
    return [v if isinstance(v, Text) else Text("" if v is None else str(v)) for v in values]


def _float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


#: Width a table is measured at to find the room it needs (more than any table here takes).
_UNLIMITED = 10_000
#: Room a free-text column (an error message) gets before a table is split to make more.
_TEXT_MIN = 20


def _print_table(
    out: Console,
    columns: Sequence[tuple[str, str]],
    rows: Sequence[Sequence[Text]],
    *,
    title: str | None = None,
    keys: int = 1,
    with_previous: Collection[str] = (),
    text: Collection[str] = (),
) -> None:
    """Print a table without ever cutting a value short, whatever the console's width.

    ``columns`` are (header, justify) pairs.  Values (dates, prices, percentages, names) are never
    broken or cut; only the free-text columns named in ``text`` wrap, and they fold a word too long
    for them instead of cutting it.  A table too wide for the console is printed as several
    narrower ones, as pandas prints a wide frame: each repeats the first ``keys`` columns, keeps a
    column named in ``with_previous`` next to the one before it, and leaves out empty columns.
    """

    def build(which: list[int], *, title: str | None = None, whole: bool = True, measure: bool = False) -> Table:
        table = Table(title=title, title_justify="left")
        for i in which:
            header, justify = columns[i]
            free = header in text
            table.add_column(
                header, justify=justify, overflow="fold", no_wrap=whole and not free,  # type: ignore[arg-type]
                max_width=_TEXT_MIN if measure and free else None,
            )  # fmt: skip
        for row in rows:
            table.add_row(*(row[i] for i in which))
        return table

    def fits(which: list[int]) -> bool:
        table = build(which, measure=True)
        return out.measure(table, options=out.options.update_width(_UNLIMITED)).maximum <= out.width

    every = list(range(len(columns)))
    if fits(every):
        out.print(build(every, title=title))
        return
    groups: list[list[int]] = []
    for i in every[keys:]:
        if not any(row[i].plain.strip() for row in rows):
            continue
        if groups and columns[i][0] in with_previous:
            groups[-1].append(i)
        else:
            groups.append([i])
    head = every[:keys]
    parts: list[list[int]] = []
    for group in groups:
        if parts and fits(head + parts[-1] + group):
            parts[-1] += group
        else:
            parts.append(group)
    if title:
        out.print(Text(title, style="table.title"))
    for part in parts:
        out.print(build(head + part, whole=fits(head + part)))


def _print_status(out: Console, settings: Settings) -> None:
    status = data.status(settings, now=pipeline.utc_now())
    rows = []
    for name, r in status.iterrows():
        state = Text(str(r["state"]), style={"ok": "green", "stale": "yellow", "missing": "red"}.get(str(r["state"]), ""))
        age = _float(r["age_hours"])
        error = r["last_error"] if isinstance(r["last_error"], str) else ""
        rows.append(
            _cells(
                name,
                "yes" if r["required"] else "",
                "-" if pd.isna(r["rows"]) else f"{int(r['rows']):,}",
                "-" if pd.isna(r["last"]) else pd.Timestamp(r["last"]).strftime("%Y-%m-%d %H:%M"),
                "-" if age is None else f"{age:.1f} h",
                state,
                error[:90],
            )
        )
    columns = (("source", "left"), ("required", "left"), ("rows", "right"), ("newest", "left"), ("age", "right"),
               ("state", "left"), ("last error", "left"))  # fmt: skip
    _print_table(out, columns, rows, title="Data cache", text={"last error"})


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"candle {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Log what each step is doing (on stderr)."),
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    """candle: Bitcoin price forecasts as calibrated ranges. Not financial advice."""
    _configure_logging(verbose)


@app.command()
def update(
    full: bool = typer.Option(
        False, "--full", help="Rebuild the tables from the start of their history instead of fetching only new rows."
    ),
    source: Optional[list[str]] = typer.Option(
        None, "--source", "-s", help="Update only this source (repeatable). Default: all of them."
    ),
) -> None:
    """Download new data from the free public sources and show the state of the cache."""
    settings = _settings()
    names = list(source) if source else None
    unknown = [n for n in names or [] if n not in data.SOURCES and n != "tide"]
    if unknown:
        raise typer.BadParameter(
            f"unknown source(s) {', '.join(unknown)}; choose from {', '.join(data.SOURCES)}, tide", param_hint="--source"
        )
    out = _console()
    _say(out, f"Updating {', '.join(names) if names else 'every source'} ({'full rebuild' if full else 'new rows only'}) ...")
    sources = [n for n in names if n != "tide"] if names else None
    results = data.update(sources, full=full, settings=settings) if sources != [] else {}

    rows = []
    for r in results.values():
        if not r.ok:
            result = Text("FAILED", style="bold red")
        elif r.error:
            result = Text("ok, with warning", style="yellow")
        else:
            result = Text("ok", style="green")
        rows.append(
            _cells(
                r.name, result, f"{r.rows_added:,}", f"{r.rows_total:,}",
                "-" if r.last is None else pd.Timestamp(r.last).strftime("%Y-%m-%d %H:%M"), f"{r.seconds:.1f}",
            )  # fmt: skip
        )
    columns = (("source", "left"), ("result", "left"), ("rows added", "right"), ("rows", "right"),
               ("newest", "left"), ("seconds", "right"))  # fmt: skip
    _print_table(out, columns, rows, title="Update")
    for r in results.values():
        if r.error:
            _say(out, f"{r.name} {'warning' if r.ok else 'failed'}: {r.error}", "yellow" if r.ok else "red")
    _print_status(out, settings)

    failed = [r for r in results.values() if not r.ok]
    hourly = results.get("btc_1h")
    if hourly is not None and not hourly.ok and not full:
        _say(
            out,
            "The hourly price table (btc_1h) could not be updated from its exchange. If that exchange stays "
            "unreachable, run `candle update --full --source btc_1h`: it rebuilds the table from the start, "
            "from Bitstamp if Binance cannot be reached (incremental updates never mix two exchanges).",
            "yellow",
        )
    required_failed = [r.name for r in failed if data.SOURCES[r.name].required]
    if failed:
        _say(out, f"{len(failed)} source(s) failed: {', '.join(r.name for r in failed)}.", "yellow")
    if required_failed:
        raise typer.Exit(1)
    if not names or "tide" in names:
        try:
            basket = update_market(settings.raw_dir, pipeline.utc_now(), full=full)
        except data.SourceError as exc:
            _fail(str(exc))
        _say(out, f"Tide · {len(basket)} basket histories refreshed.")


@app.command()
def backtest(
    start: Optional[str] = typer.Option(
        None, help="Tide v1 uses a fixed first test origin of 2026-01-01."
    ),
    models: Optional[str] = typer.Option(
        None, hidden=True, help="Tide v1 is the sole supported model."
    ),
    jobs: int = typer.Option(-1, "--jobs", "-j", hidden=True),
    fresh: bool = typer.Option(False, "--fresh", help="Fit again and regenerate every test forecast."),
    no_tsfm: bool = typer.Option(False, "--no-tsfm", hidden=True),
    as_json: bool = typer.Option(False, "--json", help="Print unrounded test scores and uncertainty intervals."),
) -> None:
    """Verify Tide against unseen Bitcoin and basket outcomes using the local cache."""
    settings = _settings()
    if start is not None:
        try:
            pd.Timestamp(start)
        except ValueError:
            _fail(f"invalid --start {start!r}. Tide v1 starts on 2026-01-01.")
    chosen = tuple(m.strip() for m in models.split(",") if m.strip()) if models else None
    out = _console()
    options = pipeline.BacktestOptions(start=start, models=chosen, n_jobs=jobs, fresh=fresh, tsfm=not no_tsfm)
    with _expected_errors():
        outcome = pipeline.run_backtest(settings, options, reporter=_CliReporter(_console(stderr=True) if as_json else out))
    if isinstance(outcome, pipeline.tide.Results):
        from .tide.terminal import results
        if as_json:
            typer.echo(json.dumps(outcome.report, indent=2, allow_nan=False))
        else:
            results(out, outcome.report)
            _say(out, f"Scores and forecasts  {outcome.directory}")
        return
    _print_backtest(out, outcome)


@app.command()
def forecast(
    no_update: bool = typer.Option(False, "--no-update", help="Use the cached data as it is (no download)."),
    as_json: bool = typer.Option(False, "--json", help="Print the forecast as JSON and nothing else."),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report when done."),
    jobs: int = typer.Option(-1, "--jobs", "-j", hidden=True),
    no_tsfm: bool = typer.Option(False, "--no-tsfm", hidden=True),
) -> None:
    """Issue Tide price ranges, directions and sharp-move risks for Bitcoin and the basket."""
    settings = _settings()
    out = _console()
    reporter = _CliReporter(_console(stderr=True) if as_json else out)
    options = pipeline.ForecastOptions(update=not no_update, n_jobs=jobs, tsfm=not no_tsfm)
    with _expected_errors():
        outcome = pipeline.run_forecast(settings, options, reporter=reporter)
    if as_json:
        typer.echo(json.dumps(outcome.summary, indent=2))
    else:
        _print_forecast(out, outcome.summary)
    if open_report:
        typer.launch(outcome.summary["report"])


@app.command()
def dashboard(
    watch: bool = typer.Option(False, "--watch", help="Refresh forecasts hourly and check market context and news every 10 minutes."),
    open_site: bool = typer.Option(False, "--open", help="Open the local dashboard in your browser."),
    no_update: bool = typer.Option(False, "--no-update", help="Use cached data and headlines for this forecast."),
    no_tsfm: bool = typer.Option(False, "--no-tsfm", hidden=True),
    jobs: int = typer.Option(-1, "--jobs", "-j", hidden=True),
    as_json: bool = typer.Option(False, "--json", help="Include the hourly outlook, live scores, comparisons, market and news in the forecast JSON."),
) -> None:
    """Forecast BTC prices, estimate pump and dump probabilities and show recent headlines."""
    if watch and (as_json or no_update):
        raise typer.BadParameter("cannot be combined with --json or --no-update", param_hint="--watch")
    settings = _settings()
    out = _console()
    reporter = _CliReporter(_console(stderr=True) if as_json else out)
    options = pipeline.ForecastOptions(update=not no_update, n_jobs=jobs, tsfm=not no_tsfm)

    def issue(launch: bool) -> pipeline.ForecastOutcome:
        outcome = pipeline.run_forecast(settings, options, reporter=reporter)
        if as_json:
            keys = ("outlook", "shadow", "direction", "intraday", "market", "news", "intelligence", "intelligence_evaluation")
            extra = {key: outcome.live[key] for key in keys if key in outcome.live}
            typer.echo(json.dumps({**outcome.summary, **extra}, indent=2, allow_nan=False))
        else:
            _print_dashboard(out, outcome)
        if launch:
            uri = Path(outcome.summary["site"]).resolve().as_uri()
            # Typer strips file:// and treats the watch query as part of the filename.
            target = uri + ("?watch=1" if watch else "")
            if not webbrowser.open(target):
                reporter.warning(f"Open the dashboard in a browser at {target}")
        return outcome

    if not watch:
        with _expected_errors():
            issue(open_site)
        return
    _say(out, "Watching hourly BTC closes and checking market context and news every 10 minutes. Press Ctrl+C to stop.")
    try:
        _watch_dashboard(settings, out, issue, open_site)
    except KeyboardInterrupt:
        _say(out, "Stopped watching Bitcoin.")


def _watch_dashboard(
    settings: Settings, out: Console, issue: Callable[[bool], pipeline.ForecastOutcome], open_site: bool,
) -> None:
    """Schedule from the actual bar close so job duration does not shift the forecast window."""
    forecast_due = pipeline.utc_now()
    news_due = None
    retry = pd.Timedelta(minutes=2)
    while True:
        now = pipeline.utc_now()
        deadline = min(forecast_due, news_due) if news_due is not None else forecast_due
        if deadline > now:
            sleep((deadline - now).total_seconds())
            continue
        forecast = now >= forecast_due
        try:
            if forecast:
                outcome = issue(open_site)
                open_site = False
                forecast_due = pd.Timestamp(outcome.summary["origin"]) + pd.Timedelta(hours=1, seconds=30)
                if forecast_due <= pipeline.utc_now():
                    _say(out, "Waiting for a newer candle. Retrying in 2 minutes.", "yellow")
                    forecast_due = pipeline.utc_now() + retry
            else:
                _print_headlines(out, pipeline.refresh_headlines(settings))
            news_due = pipeline.utc_now() + pd.Timedelta(minutes=10)
        except (pipeline.PipelineError, data.DataMissing, data.SourceError, OSError) as exc:
            _say(out, f"Refresh failed ({exc}). Retrying in 2 minutes.", "yellow")
            if forecast:
                forecast_due = pipeline.utc_now() + retry
            else:
                news_due = pipeline.utc_now() + retry


@app.command()
def intelligence(
    refresh: bool = typer.Option(False, "--refresh", help="Check public feeds and record a new observation."),
    evaluate: bool = typer.Option(False, "--evaluate", help="Group live Tide scores by readings available at each close."),
    as_json: bool = typer.Option(False, "--json", help="Show source timestamps, indicators and optional test results."),
) -> None:
    """Inspect market signals. Reads local data only unless --refresh is set."""
    with _expected_errors():
        result = pipeline.intelligence_review(_settings(), refresh=refresh, evaluate=evaluate)
    if as_json:
        typer.echo(json.dumps(result, allow_nan=False, indent=2))
        return
    out = _console()
    _print_intelligence(out, result["intelligence"])
    if evaluate:
        scores = result["evaluation"]
        n = scores["observations"]
        _say(out, f"Research log · {n:,} observation{'s' if n != 1 else ''}. No automatic model changes.", "bold")
        _say(out, scores["comparison"])
        rows = []
        for name, item in scores["signals"].items():
            windows = []
            for h in item["horizons"]:
                delta = h["delta_brier"]
                windows.append(f"{delta:+.6f} ({h['n']:,})" if delta is not None else "Pending")
            rows.append(_cells(name.replace("_", " "), f"{item['eligible_hours']:,}", *windows))
        _print_table(out, (("Input", "left"), ("Hours available", "right"), ("1h (n)", "right"),
                           ("4h (n)", "right"), ("24h (n)", "right")), rows)
        _say(out, scores["eligibility"])


def _print_intelligence(out: Console, snapshot: dict | None) -> None:
    if not snapshot:
        _say(out, "No market snapshot yet. Run candle intelligence --refresh to collect one.", "yellow")
        return
    _say(out, f"Market context · checked {_when(snapshot['observed_at'])} · research only", "bold")
    rows = [_cells(r["label"], r["display"], r["status"], _when(r["as_of"]) if key != "etf_flows"
                   else (r["as_of"] or "-")[:10])
            for key, r in snapshot["signals"].items()]
    _print_table(out, (("Observation", "left"), ("Reading", "left"), ("Status", "left"),
                       ("Source time or session", "left")), rows, text=("Reading",))
    for r in snapshot["signals"].values():
        _say(out, f"{r['source'] or r['label']} · {r['note']}", "dim")
    for entry in snapshot["signals"]["economic_calendar"].get("events", []):
        _say(out, f"  {_when(entry['time'])} · {entry['label']}")


@app.command()
def hourly(
    as_json: bool = typer.Option(False, "--json", help="Print Tide forecasts and live scores as JSON."),
    diagnostics: bool = typer.Option(False, "--diagnostics", help="Include detailed out-of-time Tide scores."),
) -> None:
    """Evaluate hourly forecasts from the local cache without issuing or recording one."""
    settings = _settings()
    with _expected_errors():
        result = pipeline.hourly_review(settings, diagnostics=diagnostics)
    if as_json:
        typer.echo(json.dumps(result, indent=2, allow_nan=False))
        return
    out = _console()
    _say(out, "Read-only review of cached bars. No new forecast was recorded.", "dim")
    if result.get("model") == TIDE:
        from .tide.terminal import results, summary
        summary(out, result, pipeline.utc_now())
        if diagnostics:
            results(out, result["evaluation"])
        return
    _print_hourly(out, result, detail=True)
    diagnostic = result.get("diagnostics")
    if diagnostic:
        _say(out, "Direction v2 · change in Brier score when each input group is removed", "bold")
        _say(out, "Positive values favor keeping the input. All versions use the same test hours.")
        rows = []
        for h in diagnostic["horizons"]:
            for g in h["groups"]:
                rows.append(_cells(f"{h['hours']}h", h["n"], g["group"].replace("_", " "),
                                   f"{h['brier']:.6f}", f"{g['brier_without']:.6f}", f"{g['delta_brier']:+.6f}"))
        _print_table(out, (("Window", "left"), ("Scored", "right"), ("Removed", "left"),
                           ("Full", "right"), ("Without", "right"), ("Change", "right")), rows)


@app.command()
def mirror(
    no_update: bool = typer.Option(False, "--no-update", help="Use cached hourly data only."),
    as_of: Optional[str] = typer.Option(None, "--as-of", help="Replay a past close offline, in UTC."),
    backtest: Optional[str] = typer.Option(None, "--backtest", help="Also score past windows starting at this UTC date."),
    as_json: bool = typer.Option(False, "--json", help="Print only the results as JSON."),
) -> None:
    """Predict BTC/USDT closes with Mirror alone, from 1 hour to 30 days."""
    from .data.validate import iso
    from .mirror import forecast as mirror_forecast

    settings = _settings()
    try:
        cutoff = utc_timestamp(as_of) if as_of is not None else None
        start = utc_timestamp(backtest) if backtest is not None else None
    except (TypeError, ValueError, OverflowError) as exc:
        raise typer.BadParameter("Use a UTC date or ISO timestamp for --as-of and --backtest.") from exc
    if cutoff is not None and (pd.isna(cutoff) or cutoff > pipeline.utc_now()):
        raise typer.BadParameter("--as-of must be a valid time in the past.")
    with _expected_errors():
        if cutoff is None and not no_update:
            update = data.update("btc_1h", settings=settings)["btc_1h"]
            if not update.ok:
                _fail(f"Could not refresh btc_1h ({update.error}). Try --no-update if the cache is current.")
        bars = data.load("btc_1h", settings)
        if data.load_meta("btc_1h", settings).get("source") != "binance":
            _fail("Mirror requires Binance BTC/USDT bars with buyer-initiated volume.")
        try:
            result = mirror_forecast(bars, as_of=cutoff or pipeline.utc_now(), backtest_from=start)
        except ValueError as exc:
            _fail(str(exc))
    result["replay"] = cutoff is not None
    result["generated_at"] = iso(pipeline.utc_now())
    if as_json:
        typer.echo(json.dumps(result, indent=2, allow_nan=False))
        return
    out = _console()
    mode = "Historical replay" if result["replay"] else "Experimental forecast"
    _say(out, f"{mode} · {result['model']} · {result['market']}", "bold")
    _say(out, f"Starting close {result['origin_price']:,.2f} USDT · {_when(result['origin'])}")
    rows = []
    scores = []
    for row in result["horizons"]:
        h = row["hours"]
        window = f"{h}h" if h <= 24 else f"{h // 24}d"
        rows.append(_cells(window, _when(row["target_time"]), f"{row['median']:,.2f}",
                           f"{row['lo_80']:,.2f} – {row['hi_80']:,.2f}", _pct(row["prob_up"])))
        if b := row.get("backtest"):
            bounds = b.get("mae_skill_95")
            interval = " to ".join(_pct(v, 2, signed=True) for v in bounds) if bounds else "—"
            scores.append(_cells(window, b["n"], b["skipped"], _pct(b.get("mae"), 4),
                                 _pct(b.get("unchanged_mae"), 4), _pct(b.get("mae_skill"), 2, signed=True),
                                 interval, _pct(b.get("coverage_80")),
                                 _pct(b.get("hit_rate")), _pct(b.get("always_up"))))
    _print_table(out, (("Window", "left"), ("Closes", "left"), ("Median USDT", "right"),
                       ("80% closing range", "right"), ("P(higher)", "right")), rows)
    if scores:
        _say(out, f"Walk-forward test · non-overlapping windows from {_when(result['backtest_from'])}", "bold")
        _print_table(out, (("Window", "left"), ("Scored", "right"), ("Skipped", "right"),
                           ("Mirror MAE", "right"), ("Unchanged MAE", "right"), ("Gain", "right"),
                           ("95% gain interval", "right"), ("In range", "right"),
                           ("Direction", "right"), ("Always up", "right")), scores)
        _say(out, "MAE is mean absolute error as a percentage of the starting close. Direction excludes flat closes.")
        _say(out, "Positive gain means smaller errors than an unchanged price. Intervals resample whole weeks.")
    _say(out, "The ranges apply only at the deadlines. Historical results can differ from future performance.", "dim")


@app.command()
def report(
    open_report: bool = typer.Option(False, "--open", help="Open the report when done."),
) -> None:
    """Re-render the latest report from the saved artifacts (no model is run)."""
    settings = _settings()
    with _expected_errors():
        path = pipeline.render_latest_report(settings)
    _say(_console(), f"Report written: {path}")
    _say(_console(), f"Public page written: {pipeline.site_path(settings)}")
    if open_report:
        typer.launch(str(path))


@app.command()
def status() -> None:
    """Show how fresh the data is and which results exist."""
    settings = _settings()
    out = _console()
    _print_status(out, settings)
    info = pipeline.artifact_status(settings)
    if info.get("model") == TIDE:
        from .tide.terminal import status as tide_status
        tide_status(out, info, settings)
        return
    lines: list[str] = []
    hourly_missing = not (settings.raw_dir / "btc_1h.parquet").exists()
    if hourly_missing:
        lines.append("Data: no data yet: run `candle update` to download it.")
    run = info["run"]
    if run is None:
        lines.append("Backtest: none yet: run `candle backtest` (or `candle forecast`, which runs it first).")
    else:
        lines.append(
            f"Backtest: run {run['run_id']} made {_when(run['created_at'])}, origins {run['start'][:10]} to "
            f"{run['last_origin'][:10]}, {len(run['models'])} models, {run['failures']} failed block(s); "
            f"block cache {info['cache_bytes'] / 1e6:.0f} MB."
        )
    live = info["live"]
    lines.append(
        "Live forecast: none yet: run `candle forecast`."
        if live is None
        else f"Live forecast: issued {_when(live['issued_at'])} from the {_when(live['origin'])} close."
    )
    ledger = info["ledger"]
    if ledger is None:
        lines.append("Ledger: empty (each `candle forecast` adds one entry per hourly origin).")
    else:
        n = ledger["records"]
        matured = ", ".join(f"{_days(h)} {m}" for h, m in sorted(ledger["matured"].items())) or "n/a"
        lines.append(
            f"Ledger: {n} forecast{'s' if n != 1 else ''} since {_when(ledger['first'])}; matured: {matured}"
            + (f"; {ledger['corrupt_lines']} unreadable line(s) skipped" if ledger["corrupt_lines"] else "")
            + "."
        )
    report_info = info["report"]
    lines.append(
        "Report: none yet."
        if report_info is None
        else f"Report: {report_info['path']} (written {_when(report_info['written_at'])})."
    )
    for line in lines:
        _say(out, line)


# --------------------------------------------------------------------------------------
# printing results
# --------------------------------------------------------------------------------------


def _print_backtest(out: Console, outcome: pipeline.BacktestOutcome) -> None:
    run = outcome.saved
    meta = run.meta
    timings = outcome.walk.timings if outcome.walk is not None else None
    if timings is not None:
        computed, cached, failed = (int(timings[c].sum()) for c in ("computed", "cached", "failed"))
        _say(
            out,
            f"Walk-forward: {len(timings)} models, {computed} blocks computed, {cached} from cache, "
            f"{failed} failed, in {outcome.walk.wall_seconds:.0f} s.",
        )
    if outcome.walk is not None and outcome.walk.failures:
        _print_table(
            out,
            [(col, "left") for col in ("model", "block start", "phase", "error")],
            [_cells(f.model, f"{f.block_start:%Y-%m-%d}", f.phase, f"{f.exc_type}: {f.message}"[:120])
             for f in outcome.walk.failures],  # fmt: skip
            title="Failed blocks (these origins have no forecast from that model)",
            keys=2,
            text={"error"},
        )

    window = meta["window"]
    _say(
        out,
        f"Backtest {run.run_id}: forecasts from {window['start'][:10]} to {window['end'][:10]} scored "
        f"(daily origins at 00:00 UTC); members {', '.join(meta['config']['members'])}.",
    )
    board = pipeline.leaderboard_table(run)
    for h in HORIZONS:
        rows = board[board["horizon"] == h]
        if rows.empty:
            continue
        cells = []
        for _, r in rows.iterrows():
            style = "bold" if r["model"] == "final" else ""
            versus = []
            for b in pipeline.BENCHMARKS:
                if r["model"] == b:
                    versus += ["-", "-"]
                else:
                    versus += [_pct(_float(r[f"skill_vs_{b}"]), 2, signed=True), _p(_float(r[f"p_vs_{b}"]))]
            cells.append(
                _cells(
                    Text(str(r["model"]), style=style), r["role"], f"{100 * r['crps']:.3f}", *versus,
                    _pct(_float(r["coverage_80"])), _pct(_float(r["coverage_95"])),
                    _pct(_float(r["hit_rate"])), _pct(_float(r["always_up_hit_rate"])),
                    _p(_float(r["hit_vs_up_pvalue"])),
                )  # fmt: skip
            )
        _print_table(
            out,
            (
                ("model", "left"), ("role", "left"), ("CRPS", "right"), ("vs rw_ewma", "right"), ("p", "right"),
                ("vs rw_hist", "right"), ("p ", "right"), ("80% held", "right"), ("95% held", "right"),
                ("hit rate", "right"), ("always up", "right"), ("p vs up", "right"),
            ),  # fmt: skip
            cells,
            title=f"{_days(h)} ahead: every model on the {int(rows['n'].iloc[0]):,} origins all of them share",
            with_previous={"p", "p ", "95% held", "always up", "p vs up"},
        )
    _say(
        out,
        "CRPS: mean continuous ranked probability score of the log return, x100 (lower is better). "
        "'vs' columns: CRPS skill against a benchmark (positive = better) with its Diebold-Mariano p-value. "
        "'held': share of outcomes inside the 80% / 95% ranges. 'hit rate': how often the median's sign "
        "matched the outcome's; 'always up': the score of always saying up, with the p-value of the difference.",
        "dim",
    )
    _say(out, "")
    _say(out, "Conclusion", "bold")
    for line in pipeline.conclusions(run):
        _say(out, f"  {line}")
    chronos = pipeline.chronos_after_cutoff(run)
    if chronos:
        _say(out, "Chronos after its training cutoff (origins from 2025-01-16; still optimistic: its settings were "
                  "chosen on this history):")  # fmt: skip
        for r in chronos:
            _say(
                out,
                f"  {_days(r['days'])}: n={r['n']}, CRPS skill {_pct(r['crps_skill_vs_rw_ewma'], 2, True)} vs rw_ewma "
                f"(p {_p(r['p_value_vs_rw_ewma'])}), {_pct(r['crps_skill_vs_rw_hist'], 2, True)} vs rw_hist "
                f"(p {_p(r['p_value_vs_rw_hist'])})",
            )
    steps = ", ".join(f"{k} {v:.0f} s" for k, v in meta["timings"].items())
    _say(out, f"Steps: {steps}. Saved under {run.path}.", "dim")


def _print_headlines(out: Console, news: dict[str, Any]) -> None:
    if not news["items"]:
        _say(out, "No recent Bitcoin headlines available.", "yellow")
        return
    state = " (stale)" if news["stale"] else ""
    _say(out, f"Bitcoin headlines{state} · fetched {_when(news['fetched_at'])}", "yellow" if state else "bold")
    for article in news["items"][:3]:
        _say(out, f"  {_when(article['published_at'])} · {article['source']} · {article['title']}")


def _print_outlook(out: Console, outlook: dict) -> None:
    """Use the model's verdict as issued, including when the odds alone look strong."""
    now = pipeline.utc_now()
    out.print(Text(f"Experimental hourly outlook · {outlook['model']}", style="bold"))
    _say(out, f"BTC/USDT close {_usd(outlook['origin_price'])} · {_when(outlook['origin'])}")
    for h in outlook["horizons"]:
        hours = h["hours"]
        if pd.Timestamp(h["target_time"]) <= now:
            _say(out, f"{hours:2}h  Expired · ended {_when(h['target_time'])}", "dim")
            continue
        out.print(Text(
            f"{hours:2}h  {h['verdict']} · P(higher) {_pct(h['prob_up'])} · "
            f"expected {_usd(h['expected_price'])} ({_pct(h['expected_move'], 2, signed=True)})",
            style="bold",
        ))
        level = _pct(h.get("threshold", BARRIERS[hours]), 0)
        cutoff = h.get("warning_cutoff", TRIGGER)
        touches = []
        for sign, side in (("+", "pump"), ("−", "dump")):
            p = h[f"prob_{side}"]
            warning = h.get(f"warn_{side}", cutoff is not None and p >= cutoff)
            touches.append(f"{sign}{level} {_pct(p)}" + (" warning" if warning else ""))
        out.print(Text(f"     80% range {_usd(h['lo_80'])}–{_usd(h['hi_80'])} · touch " + " / ".join(touches)))


def _print_hourly(out: Console, result: dict, *, detail: bool = False) -> None:
    outlook, direction, shadow = result.get("outlook"), result.get("direction"), result.get("shadow")
    if outlook:
        _print_outlook(out, outlook)
        _print_shadow(out, shadow, detail=detail)
        if not direction:
            return
        _say(out, "Direction v2 · comparison only", "bold")
    if not direction:
        _say(out, "Hourly direction unavailable. The model needs complete prices and buyer-initiated volume.", "yellow")
    else:
        now = pipeline.utc_now()
        _say(out, f"Experimental hourly direction · {direction['regime']} · {_when(direction['origin'])}", "bold")
        rows = []
        historical = []
        for h in direction["horizons"]:
            label = f"{h['hours']}h"
            expired = pd.Timestamp(h["target_time"]) <= now
            rows.append(_cells(
                label, _when(h["target_time"]), _pct(h["prob_up"]), _pct(1 - h["prob_up"]),
                "Expired" if expired else h["signal"], f"{_usd(h['lo_80'])} – {_usd(h['hi_80'])}",
            ))
            b = h["backtest"]
            if b:
                historical.append(_cells(
                    label, b["n_direction"], _pct(b["hit_rate"], 2), _pct(b["reversal_hit_rate"], 2),
                    _pct(b["always_up_hit_rate"], 2), _pct(b["coverage_80"]), f"{b['brier']:.5f}",
                    f"{b['baseline_brier']:.5f}", b["signal_n"], _pct(b["signal_hit_rate"]),
                ))
        _print_table(out, (
            ("Window", "left"), ("Ends", "left"), ("Higher", "right"), ("At or below", "right"),
            ("Signal", "left"), ("80% closing range", "right"),
        ), rows)
        _say(out, "The signal needs at least 60% on one side. The market label describes recent prices.")
        if detail and historical:
            _say(out, "Walk-forward results · non-overlapping windows since 2021", "bold")
            _print_table(out, (
                ("Window", "left"), ("Nonflat", "right"), ("Hits", "right"), ("Reversal", "right"),
                ("Always up", "right"), ("In range", "right"), ("Brier", "right"),
                ("Base Brier", "right"), ("Signals", "right"), ("Signal hits", "right"),
            ), historical)
            _say(out, "Lower Brier scores mean smaller probability errors. The baseline uses the training up rate.")
    if not outlook:
        _print_shadow(out, shadow, detail=detail)


def _print_shadow(out: Console, shadow: dict | None, *, detail: bool) -> None:
    if shadow is None:
        _say(out, "Live hourly scores unavailable.", "yellow")
        return
    if shadow.get("skipped_reason"):
        _say(out, f"Live hourly tracking · {shadow['skipped_reason']}", "dim")
    counts = ", ".join(f"{h['hours']}h {h['n']}" for h in shadow["horizons"])
    model = f" · {shadow['model']}" if shadow.get("model") else ""
    out.print(Text(f"Live hourly track record{model} · {shadow['records']} recorded"))
    _say(out, f"Scored by window · {counts or 'pending'}")
    if detail and any(h["n"] for h in shadow["horizons"]):
        _print_table(out, (
            ("Window", "left"), ("Scored", "right"), ("Hits", "right"), ("Reversal", "right"),
            ("Always up", "right"), ("In range", "right"), ("Brier", "right"), ("Base Brier", "right"),
        ), [_cells(
            f"{h['hours']}h", h["n"], _pct(h["hit_rate"]), _pct(h["reversal_hit_rate"]),
            _pct(h["always_up_hit_rate"]), _pct(h["coverage_80"]),
            f"{h['brier']:.5f}", f"{h['baseline_brier']:.5f}",
        ) for h in shadow["horizons"] if h["n"]])


def _print_dashboard(out: Console, outcome: pipeline.ForecastOutcome) -> None:
    spot = outcome.summary["spot"]
    _say(out, f"Bitcoin {_usd(spot['price'])} at {_when(spot['time'])} ({spot['source']})", "bold")
    if outcome.summary.get("model") == TIDE:
        from .tide.terminal import summary
        summary(out, outcome.summary, pipeline.utc_now())
        _print_headlines(out, outcome.live["news"])
        return
    outlook = outcome.live.get("outlook")
    if outlook or "direction" in outcome.live:
        _print_hourly(out, outcome.live)
    intraday = outcome.live.get("intraday")
    if intraday is None:
        if not outlook:
            _say(out, "Insufficient complete hourly bars for intraday estimates.", "yellow")
    else:
        if outlook:
            _say(out, "Intraday v2 · comparison only", "bold")
        now = pipeline.utc_now()
        _say(out, f"Estimates from the {_when(intraday['origin'])} close of {_usd(intraday['origin_price'])}.")
        rows = []
        for h in intraday["horizons"]:
            expired = pd.Timestamp(h["target_time"]) <= now
            rows.append(_cells(
                f"{h['hours']}h" + (" expired" if expired else ""),
                _when(h["target_time"]), f"±{_pct(h['threshold'], 0)}",
                f"{_usd(h['pump_price'])} ({_pct(h['prob_pump'])})",
                f"{_usd(h['dump_price'])} ({_pct(h['prob_dump'])})",
                _usd(h["median"]), f"{_usd(h['lo_80'])} – {_usd(h['hi_80'])}",
            ))
        _print_table(out, (
            ("Window", "left"), ("Ends", "left"), ("Move", "right"),
            ("Pump (chance)", "right"), ("Dump (chance)", "right"),
            ("Median", "right"), ("80% closing range", "right"),
        ), rows)
        _say(out, "Each chance covers a touch at any point in the full window. Both levels can be hit.")
    if outcome.live.get("intelligence"):
        _print_intelligence(out, outcome.live["intelligence"])
    _print_headlines(out, outcome.live["news"])
    _say(out, f"Dashboard  {outcome.summary['site']}")
    _say(out, "Historical estimates cannot tell you exactly when or which way BTC will move. Not financial advice.", "dim")


def _print_forecast(out: Console, s: dict[str, Any]) -> None:
    if s.get("model") == TIDE:
        from .tide.terminal import summary
        summary(out, s, pipeline.utc_now())
        return
    spot = s["spot"]
    _say(out, f"Bitcoin: {_usd(spot['price'])} at {_when(spot['time'])} ({spot['source']})", "bold")
    _say(
        out,
        f"Forecast issued {_when(s['issued_at'])} from the hourly close at {_when(s['origin'])} "
        f"({_usd(s['origin_price'])}); model: final (calibrated ensemble).",
    )
    rows = []
    for r in s["horizons"]:
        if r["median"] is None:
            rows.append(_cells(_days(r["days"]), _when(r["target_time"]), "no forecast", "", "", "", ""))
            continue
        rows.append(
            _cells(
                _days(r["days"]), _when(r["target_time"]), _usd(r["median"]),
                f"{_usd(r['lo_80'])} - {_usd(r['hi_80'])}", f"{_usd(r['lo_95'])} - {_usd(r['hi_95'])}",
                _pct(r["prob_up"], 0), _pct(r["always_up_rate"], 0),
            )  # fmt: skip
        )
    columns = (("horizon", "left"), ("by", "left"), ("median", "right"), ("80% range", "right"),
               ("95% range", "right"), ("P(higher)", "right"), ("always up", "right"))  # fmt: skip
    _print_table(out, columns, rows, with_previous={"95% range", "always up"})
    _say(
        out,
        "P(higher): the forecast's chance of a close above the starting price. Always up: how often the "
        "price did close higher over that horizon in the backtest. The tool has shown no ability to call "
        "direction beyond that base rate.",
        "dim",
    )
    _say(out, "")
    _say(out, "Track record of live forecasts (ledger):", "bold")
    issued = s["ledger"]["records"]
    matured_any = False
    for r in s["track_record"]:
        if r["matured"]:
            matured_any = True
            _say(
                out,
                f"  {_days(r['days'])}: {r['matured']} matured; 80% range held {_pct(r['coverage_80'], 0)}; "
                f"direction right {_pct(r['hit_rate'], 0)} (always up: {_pct(r['always_up_rate'], 0)}).",
            )
    if not matured_any:
        due = next((r["next_due"] for r in s["track_record"] if r["next_due"]), None)
        _say(
            out,
            f"  {issued} forecast{'s' if issued != 1 else ''} issued, none matured yet"
            + (f"; the first result is due {_when(due)}." if due else "."),
        )
    if not s["ledger"]["appended"]:
        _say(out, "  A forecast for this origin was already issued and is in the ledger; this run was not added again.")
    _say(out, pipeline.backtest_line(s["backtest"]))
    for f in s["failures"]:
        _say(out, f"warning: {f['model']} failed today ({f['phase']}: {f['message']}) and is left out.", "yellow")
    _say(out, f"Report: {s['report']}")
    _say(out, f"Public page: {s['site']}")
    _say(out, _NOT_ADVICE, "dim")
