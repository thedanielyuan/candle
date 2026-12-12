"""Turn validated report data into the view model the template lays out.

Everything the reader sees is decided here: formatted numbers, sentences, tables, charts
and warnings.  The template only arranges it.  Input is the output of
:func:`candle.report.schema.normalize` (datetimes, ``None`` for missing values).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from markupsafe import Markup

from . import fmt
from .charts import (
    BANDS,
    HISTORY_DAYS,
    SHORT_VARIANTS,
    VARIANTS,
    FanChart,
    MemberRow,
    MembersPanel,
    RecentRow,
    RecentStrip,
    ReliabilityPanel,
    RollingChart,
    Series,
    build_cone,
)
from .glossary import ROLE_GROUPS, ROLE_LABELS, benchmark_sentence, label_lines, model_sentence, role_label
from .schema import REQUIRED_LEVELS, ROLES
from .takeaways import (
    always_up_verdict,
    base_rate_sentence,
    coverage_at,
    direction_verdict,
    horizon_name,
    live_sentence,
    trust_takeaways,
    volatility_sentence,
)

#: Forecast origins older than this (relative to generated_at) trigger a warning.
STALE_FORECAST = timedelta(hours=36)
#: Categorical colour slots available to multi-series charts, in fixed order.
N_SLOTS = 8

_DAY = timedelta(days=1)


# --------------------------------------------------------------------------------------
# View-model building blocks
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeRef:
    """A moment shown as UTC text.  When ``local`` is set (times of day, not bare dates) the
    page script adds the viewer's local time next to it."""

    iso: str
    text: str
    local: bool


def time_ref(t: datetime, style: str = "when") -> TimeRef:
    text = {"when": fmt.when, "day": fmt.day, "date": fmt.date}[style](t)
    return TimeRef(fmt.iso(t), text, style == "when")


@dataclass(frozen=True)
class Cell:
    """A table cell.  A missing value shows as a dash followed by ``note`` (the reason)."""

    text: str
    numeric: bool = False
    note: str | None = None
    header: bool = False
    css: str = ""
    sub: str | None = None  # a second, smaller line
    meter: float | None = None  # a 0..1 share drawn as a small bar beside the text


def cell(text: str, *, numeric: bool = True, missing: str = "not reported", **kw) -> Cell:
    """A cell for a formatted value; a dash gets the ``missing`` reason attached."""
    if text == fmt.DASH:
        return Cell(text, numeric=numeric, note=missing, **kw)
    return Cell(text, numeric=numeric, **kw)


@dataclass
class Table:
    """A real HTML table: caption, column headers, rows (header cells become row headers)."""

    caption: str
    headers: list[Cell]
    rows: list[list[Cell]]
    css: str = ""
    row_css: list[str] = field(default_factory=list)


@dataclass
class Figure:
    """A chart: its drawings, hover payload, title, caption, legend and table view."""

    id: str
    label: str
    title: str
    caption: str
    drawings: list[Markup]
    hover: dict
    tables: list[Table] = field(default_factory=list)
    legend: list[tuple[str, str]] = field(default_factory=list)  # (swatch css class, text)


@dataclass(frozen=True)
class Alert:
    """A prominent warning shown at the top of the page."""

    title: str
    text: str


# --------------------------------------------------------------------------------------
# Headline and fan chart
# --------------------------------------------------------------------------------------


def _level_index(levels: list[float], level: float) -> int:
    return next(i for i, x in enumerate(levels) if abs(x - level) < 1e-9)


def forecast_knots(forecast: dict) -> dict[int, dict[float, float]]:
    """Per available horizon, the log-return quantiles at the levels the report draws."""
    idx = {lv: _level_index(forecast["levels"], lv) for lv in REQUIRED_LEVELS}
    return {
        h["days"]: {lv: h["log_return_quantiles"][i] for lv, i in idx.items()}
        for h in forecast["horizons"]
        if h["log_return_quantiles"] is not None
    }


def _headline(forecast: dict, knots: dict[int, dict[float, float]], backtest: dict | None) -> list[dict]:
    p0 = forecast["origin_price"]
    base_rates = {h["days"]: h["direction"]["always_up_hit_rate"] for h in (backtest or {}).get("horizons", [])}
    cards = []
    for h in sorted(forecast["horizons"], key=lambda r: r["days"]):
        days = h["days"]
        target = forecast["origin"] + days * _DAY
        card = {"name": f"Next {horizon_name(days)}", "target": time_ref(target), "available": days in knots,
                "note": h["note"]}
        if days in knots:
            price = {lv: p0 * math.exp(q) for lv, q in knots[days].items()}
            card.update(
                median=fmt.usd(price[0.5], sig=3),
                lo80=fmt.usd(price[0.1], sig=3),
                hi80=fmt.usd(price[0.9], sig=3),
                r50=f"{fmt.usd(price[0.25], sig=3)} – {fmt.usd(price[0.75], sig=3)}",
                r95=f"{fmt.usd(price[0.025], sig=3)} – {fmt.usd(price[0.975], sig=3)}",
                prob_up=fmt.prob(h["prob_up"]) if h["prob_up"] is not None else None,
                change=fmt.signed_pct(math.exp(knots[days][0.5]) - 1.0),
                base_rate=base_rate_sentence(days, h["prob_up"], base_rates.get(days)),
            )
        cards.append(card)
    return cards


def _days_phrase(days: list[int]) -> str:
    """``[1, 7, 30]`` -> ``"1, 7 and 30-day"``."""
    names = [str(d) for d in days]
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return joined + "-day"


@dataclass(frozen=True)
class DailyPrice:
    """How the page names a once-a-day price series, from the time of day of its timestamps.

    Closes of daily bars ending at 00:00 UTC are "daily closes"; a series taken at another hour
    (the live forecast's hour, say 03:00) is "the price at 03:00 UTC each day".
    """

    legend: str  # "Daily close, 00:00 UTC" / "Price at 03:00 UTC each day"
    plural: str  # "daily closes at 00:00 UTC" / "prices at 03:00 UTC each day"
    column: str  # "Close" / "Price"
    point: str  # "daily close" / "price at 03:00 UTC"


def time_of_day(times: list[datetime]) -> str | None:
    """``"HH:MM UTC"`` when every time has the same time of day, else None."""
    clocks = {(t.hour, t.minute) for t in times}
    if len(clocks) != 1:
        return None
    (hour, minute), = clocks
    return f"{hour:02d}:{minute:02d} UTC"


def daily_price(times: list[datetime]) -> DailyPrice:
    clock = time_of_day(times)
    if clock is None:
        return DailyPrice("Price once a day", "prices once a day", "Price", "price")
    if clock == "00:00 UTC":
        return DailyPrice(f"Daily close, {clock}", f"daily closes at {clock}", "Close", "daily close")
    return DailyPrice(f"Price at {clock} each day", f"prices at {clock} each day", "Price", f"price at {clock}")


def _fan(data: dict, knots: dict[int, dict[float, float]]) -> Figure:
    forecast = data["forecast"]
    origin, p0 = forecast["origin"], forecast["origin_price"]
    cone = build_cone(p0, knots)
    words = daily_price([r["time"] for r in data["history"]] or [origin])
    chart = FanChart([(r["time"], r["close"]) for r in data["history"]], origin, p0, cone, words.point)
    shown = chart.history
    if shown:
        lo = min(shown, key=lambda r: r[1])
        hi = max(shown, key=lambda r: r[1])
        past = (f"{words.plural[0].upper()}{words.plural[1:]} from {fmt.date(shown[0][0])} to "
                f"{fmt.date(shown[-1][0])} ranged from {fmt.usd(lo[1])} to {fmt.usd(hi[1])}.")
    else:
        past = "No price history was supplied."
    if cone:
        end = cone.last_day
        p = cone.prices
        future = (f" The forecast to {fmt.date(origin + end * _DAY)} has a median of {fmt.usd(p[0.5][end], sig=3)} "
                  f"and an 80% range of {fmt.usd(p[0.1][end], sig=3)} to {fmt.usd(p[0.9][end], sig=3)}.")
    else:
        future = " There is no forecast to draw."
    label = "Fan chart of the Bitcoin price in US dollars. " + past + future

    knot_days = sorted(knots)
    if len(knot_days) > 1:
        interpolation = f"between the {_days_phrase(knot_days)} forecasts"
    elif knot_days:
        interpolation = f"from today's price to the {_days_phrase(knot_days)} forecast"
    else:
        interpolation = ""
    forecast_rows = []
    if cone:
        for d in cone.days[1:]:
            p = cone.prices
            forecast_rows.append(
                [Cell(fmt.count(d), numeric=True, header=True), Cell(fmt.day(origin + d * _DAY), numeric=False),
                 cell(fmt.usd(p[0.5][d], sig=3))]
                + [cell(f"{fmt.usd(p[lo][d], sig=3)} – {fmt.usd(p[hi][d], sig=3)}") for _, lo, hi in reversed(BANDS)]
            )
    tables = [
        Table(
            f"Forecast by day (interpolated {interpolation})",
            [Cell("Day", numeric=True), Cell("Date"), Cell("Median", numeric=True),
             *[Cell(f"{int(c * 100)}% range", numeric=True) for c, _, _ in reversed(BANDS)]],
            forecast_rows,
        ),
        Table(
            f"{words.legend if words.column == 'Price' else words.plural[0].upper() + words.plural[1:]}, "
            f"last {HISTORY_DAYS} days",
            [Cell("Date"), Cell(words.column, numeric=True)],
            [[Cell(fmt.date(t), header=True), cell(fmt.usd(c))] for t, c in reversed(shown)],
        ),
    ]
    return Figure(
        id="fan",
        label=label,
        title="Price and forecast, US dollars",
        caption=(f"The last {HISTORY_DAYS} days of {words.plural} and the forecast"
                 f"{' for the next ' + horizon_name(cone.last_day) if cone else ''}. The bands hold the price with "
                 "50%, 80% and 95% probability (darkest = 50%); the line through them is the median."
                 + (f" The bands are interpolated smoothly {interpolation}." if interpolation else "")),
        drawings=[chart.svg(lay, label, css) for css, lay in VARIANTS],
        hover=chart.hover(),
        tables=tables,
        legend=[("sw-close", words.legend), ("sw-median", "Median forecast"), ("sw-band50", "50% range"),
                ("sw-band80", "80% range"), ("sw-band95", "95% range")],
    )


# --------------------------------------------------------------------------------------
# Trust section
# --------------------------------------------------------------------------------------


def _hit_cell(d: dict) -> Cell:
    """Hit rate with its 95% interval underneath."""
    if d["hit_rate"] is None:
        return Cell(fmt.DASH, numeric=True, note="no direction call")
    sub = None
    if d["ci_low"] is not None and d["ci_high"] is not None:
        sub = f"{fmt.pct(d['ci_low'])} to {fmt.pct(d['ci_high'])}"
    return Cell(fmt.pct(d["hit_rate"]), numeric=True, sub=sub or "no interval reported")


def _p_cell(value: str, p: float | None, *, missing: str = "not reported") -> Cell:
    """A value with its p-value underneath."""
    if value == fmt.DASH:
        return Cell(value, numeric=True, note=missing)
    return Cell(value, numeric=True, sub=fmt.p_value(p) if p is not None else None)


_VERDICT_WORDS = {
    "better": "better",
    "worse": "worse",
    "coin_flip": "no different",
    "same": "no different",
    "unknown": "cannot tell",
}


def _scorecard(bt: dict) -> Table:
    hs = sorted(bt["horizons"], key=lambda h: h["days"])
    nominals = sorted({row["nominal"] for h in hs for row in h["coverage"]})
    rows: list[list[Cell]] = [[Cell("Forecasts scored", header=True)] + [cell(f"{fmt.count(h['n'])} days") for h in hs]]
    for nominal in nominals:
        rows.append([Cell(f"{fmt.pct(nominal, 0)} range contained the outcome", header=True)]
                    + [cell(fmt.pct(coverage_at(h, nominal)), missing="not measured") for h in hs])
    rows.append([Cell("Direction called right (and its 95% interval)", header=True)]
                + [_hit_cell(h["direction"]) for h in hs])
    rows.append([Cell("…compared with a coin flip (50%)", header=True)]
                + [_p_cell(_VERDICT_WORDS[direction_verdict(h["direction"])], h["direction"]["p_value"]) for h in hs])
    if any(h["direction"]["p_value_vs_always_up"] is not None for h in hs):
        rows.append([Cell("…compared with always saying “up”", header=True)]
                    + [_p_cell(_VERDICT_WORDS[always_up_verdict(h["direction"])], h["direction"]["p_value_vs_always_up"],
                               missing="not tested") for h in hs])
    rows.append([Cell("Always saying “up” would have been right", header=True)]
                + [cell(fmt.pct(h["direction"]["always_up_hit_rate"])) for h in hs])
    second = bt["second_benchmark"]
    rows.append([Cell(f"Score against {bt['benchmark']} (CRPS skill)", header=True)]
                + [_p_cell(fmt.signed_pct(h["accuracy"]["crps_skill"]), h["accuracy"]["crps_skill_p_value"]) for h in hs])
    if second is not None:
        rows.append([Cell(f"Score against {second} (CRPS skill)", header=True)]
                    + [_p_cell(fmt.signed_pct(h["accuracy"]["second_crps_skill"]),
                               h["accuracy"]["second_crps_skill_p_value"]) for h in hs])
    rows.append([Cell("Typical miss of the median", header=True)]
                + [_p_cell(fmt.pct(h["accuracy"]["median_mae"], 2), h["accuracy"]["median_mae_p_value"]) for h in hs])
    rows.append([Cell("Typical miss of “no change”", header=True)]
                + [cell(fmt.pct(h["accuracy"]["no_change_mae"], 2)) for h in hs])
    over = "each naive benchmark" if second is not None else bt["benchmark"]
    tested = (" The p-value under the median's miss tests it against the miss of “no change”."
              if any(h["accuracy"]["median_mae_p_value"] is not None for h in hs) else "")
    return Table(
        "Backtest of the final forecast by horizon. Misses are mean absolute log returns; CRPS skill is the "
        f"improvement in the overall probabilistic score over {over}.{tested}",
        [Cell("Measure")] + [Cell(horizon_name(h["days"]), numeric=True) for h in hs],
        rows,
        css="scorecard",
    )


def _significance_text(skill: float | None, p: float | None) -> str | None:
    """``"no · p = 0.33"`` / ``"yes, better · p < 0.001"``; None when untested."""
    if p is None:
        return None
    if p >= 0.05:
        return f"no · {fmt.p_value(p)}"
    direction = "" if skill is None else (", better" if skill > 0 else ", worse")
    return f"yes{direction} · {fmt.p_value(p)}"


def _significance(row: dict, benchmark: str) -> Cell:
    if row["model"] == benchmark:
        return Cell(fmt.DASH, note="the reference")
    text = _significance_text(row["crps_skill"], row["p_value"])
    return Cell(fmt.DASH, note="not tested") if text is None else Cell(text)


def _skill_cell(row: dict, benchmark: str, skill: float | None, p: float | None) -> Cell:
    """Skill against ``benchmark`` with whether it differs from zero underneath."""
    if row["model"] == benchmark:
        return Cell(fmt.DASH, note="the reference")
    if skill is None:
        return Cell(fmt.DASH, numeric=True, note="not reported")
    return Cell(fmt.signed_pct(skill), numeric=True, sub=_significance_text(skill, p) or "not tested")


def _leaderboard(h: dict, bt: dict) -> Table:
    rows = sorted(h["leaderboard"], key=lambda r: (r["crps"] is None, r["crps"] if r["crps"] is not None else 0.0, r["model"]))
    second = bt["second_benchmark"]
    if second is not None:
        return _leaderboard_two(h, bt, rows, second)
    body = [
        [
            Cell(r["model"], header=True),
            Cell(ROLE_LABELS[r["role"]]),
            cell(fmt.count(r["n"])),
            cell(fmt.pct(r["crps"], 3)),
            cell(fmt.signed_pct(r["crps_skill"])) if r["model"] != bt["benchmark"] else Cell(fmt.DASH, note="the reference"),
            cell(fmt.pct(r["coverage_80"])),
            cell(fmt.pct(r["hit_rate"]), missing="no direction call"),
            _significance(r, bt["benchmark"]),
        ]
        for r in rows
    ]
    return Table(
        f"{horizon_name(h['days'])}: all models, best overall score (lowest CRPS) first",
        [Cell("Model"), Cell("Role"), Cell("Scored days", numeric=True), Cell("CRPS", numeric=True),
         Cell(f"Skill vs {bt['benchmark']}", numeric=True), Cell("80% range held", numeric=True),
         Cell("Direction right", numeric=True), Cell(f"Different from {bt['benchmark']}?", numeric=True)],
        body,
        css="leaderboard",
        row_css=["is-final" if r["role"] == "final" else "is-benchmark" if r["role"] == "benchmark" else "" for r in rows],
    )


def _leaderboard_two(h: dict, bt: dict, rows: list[dict], second: str) -> Table:
    """The leaderboard with a skill column per benchmark, each with its test underneath."""
    first = bt["benchmark"]
    body = [
        [
            Cell(r["model"], header=True),
            Cell(ROLE_LABELS[r["role"]]),
            cell(fmt.count(r["n"])),
            cell(fmt.pct(r["crps"], 3)),
            _skill_cell(r, first, r["crps_skill"], r["p_value"]),
            _skill_cell(r, second, r["second_crps_skill"], r["second_p_value"]),
            cell(fmt.pct(r["coverage_80"])),
            cell(fmt.pct(r["hit_rate"]), missing="no direction call"),
        ]
        for r in rows
    ]
    return Table(
        f"{horizon_name(h['days'])}: all models, best overall score (lowest CRPS) first",
        [Cell("Model"), Cell("Role"), Cell("Scored days", numeric=True), Cell("CRPS", numeric=True),
         Cell(f"Skill vs {first}", numeric=True), Cell(f"Skill vs {second}", numeric=True),
         Cell("80% range held", numeric=True), Cell("Direction right", numeric=True)],
        body,
        css="leaderboard",
        row_css=["is-final" if r["role"] == "final" else "is-benchmark" if r["role"] == "benchmark" else "" for r in rows],
    )


def _leaderboard_lede(bt: dict) -> str:
    if bt["second_benchmark"] is not None:
        return (f"Skill is the improvement over each naive benchmark ({bt['benchmark']} and {bt['second_benchmark']}); "
                "under each skill, whether that difference is statistically distinguishable from zero, with its p-value.")
    return (f"Skill is the improvement over {bt['benchmark']}; the last column says whether that difference is "
            "statistically distinguishable from zero.")


def _reliability(bt: dict) -> tuple[list[Figure], Table]:
    hs = sorted(bt["horizons"], key=lambda h: h["days"])
    figures = []
    for h in hs:
        pts = [(r["level"], r["observed"]) for r in h["reliability"]]
        known = [(lv, o) for lv, o in pts if o is not None]
        if known:
            worst = max(known, key=lambda p: abs(p[1] - p[0]))
            label = (f"Reliability at {horizon_name(h['days'])}: observed against promised quantile frequencies over "
                     f"{fmt.count(h['n'])} days. Largest gap at the {fmt.pct(worst[0], 1)} quantile, where "
                     f"{fmt.pct(worst[1])} of outcomes fell below it.")
        else:
            label = f"Reliability at {horizon_name(h['days'])}: not measured."
        panel = ReliabilityPanel(pts)
        figures.append(Figure(
            id=f"rel-{h['days']}",
            label=label,
            title=f"{horizon_name(h['days'])} · {fmt.count(h['n'])} days",
            caption="",
            drawings=[panel.svg(label)],
            hover=panel.hover(),
        ))
    levels = sorted({r["level"] for h in hs for r in h["reliability"]})
    lookup = {h["days"]: {r["level"]: r["observed"] for r in h["reliability"]} for h in hs}
    table = Table(
        "Share of outcomes at or below each forecast quantile (perfect calibration: equal to the quantile)",
        [Cell("Quantile", numeric=True)] + [Cell(horizon_name(h["days"]), numeric=True) for h in hs],
        [[Cell(fmt.pct(lv, 1), numeric=True, header=True)]
         + [cell(fmt.pct(lookup[h["days"]].get(lv)), missing="not measured") for h in hs] for lv in levels],
    )
    return figures, table


#: Most points per line on the rolling-calibration chart.  A trailing-window share moves
#: slowly, so thinning a daily series to about weekly loses nothing visible and keeps the
#: page small (ten years of daily points on three lines would otherwise add ~1 MB).
MAX_ROLLING_POINTS = 600


def _thin(points: list[tuple[datetime, float | None]], limit: int) -> list[tuple[datetime, float | None]]:
    """Every k-th point, counted back from the newest, so at most about ``limit`` remain.

    Missing values are always kept, so gaps in the line stay gaps.
    """
    if len(points) <= limit:
        return points
    step = math.ceil(len(points) / limit)
    last = len(points) - 1
    return [p for i, p in enumerate(points) if (last - i) % step == 0 or p[1] is None]


def _rolling(bt: dict, slots: dict[int, str]) -> Figure | None:
    hs = [h for h in sorted(bt["horizons"], key=lambda h: h["days"]) if h["rolling_coverage"]]
    if not hs:
        return None
    nominal = bt["rolling_nominal"]
    series = [Series(horizon_name(h["days"]), slots[h["days"]], [(r["time"], r["observed"]) for r in h["rolling_coverage"]])
              for h in hs]
    chart = RollingChart([Series(s.label, s.css, _thin(s.points, MAX_ROLLING_POINTS)) for s in series], nominal)
    window = f"{bt['rolling_window_days']}-day"
    label = (f"Line chart of rolling calibration: the share of outcomes inside the {fmt.pct(nominal, 0)} range over "
             f"trailing {window} windows, one line per horizon, against the promised {fmt.pct(nominal, 0)}.")
    ranges = []
    for s in series:
        vals = [v for _, v in s.points if v is not None]
        if vals:
            ranges.append(f"{s.label} between {fmt.pct(min(vals))} and {fmt.pct(max(vals))}")
    if ranges:
        label += " Ranges: " + "; ".join(ranges) + "."
    table = Table(
        f"Share of outcomes inside the {fmt.pct(nominal, 0)} range, trailing {window} window, last value of each month",
        [Cell("Month")] + [Cell(s.label, numeric=True) for s in series],
        [[Cell(month, header=True)] + [cell(fmt.pct(v), missing="no value") for v in values]
         for month, values in _monthly_last(series)],
    )
    return Figure(
        id="rolling",
        label=label,
        title=f"Share of outcomes inside the {fmt.pct(nominal, 0)} range, trailing window",
        caption=(f"How often the {fmt.pct(nominal, 0)} range held over the trailing {window} window, through time. "
                 f"Long stretches below the {fmt.pct(nominal, 0)} line mean the ranges were too narrow then."
                 + _few_periods(bt["rolling_window_days"], max(h["days"] for h in hs))),
        drawings=[chart.svg(lay, label, css) for css, lay in SHORT_VARIANTS],
        hover=chart.hover(),
        tables=[table],
        legend=[(f"sw-line {s.css}", s.label) for s in series] + [("sw-promise", f"promised {fmt.pct(nominal, 0)}")],
    )


_NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _few_periods(window_days: int, days: int) -> str:
    """Why the longest horizon's rolling line is noisy: a window holds few separate periods."""
    if days <= 1:
        return ""
    n = round(window_days / days)
    count = _NUMBER_WORDS[n] if n < len(_NUMBER_WORDS) else fmt.count(n)
    periods = "period" if n == 1 else "periods"
    return (f" A {window_days}-day window holds only about {count} separate {days}-day {periods}, so the "
            f"{days}-day line swings widely by chance.")


def _monthly_last(series: list[Series]) -> list[tuple[str, list[float | None]]]:
    """For each calendar month, every series' last value in that month (oldest month first)."""
    months: dict[tuple[int, int], list[float | None]] = {}
    for i, s in enumerate(series):
        for t, v in s.points:
            months.setdefault((t.year, t.month), [None] * len(series))[i] = v
    return [(f"{fmt.MONTHS[m - 1]} {y}", values) for (y, m), values in sorted(months.items())]


#: One-day forecasts shown in the recent strip; older ones supplied are left out.
RECENT_DAYS = 120


def _recent(bt: dict) -> tuple[Figure | None, str]:
    rows = [RecentRow(r["target_time"], r["lo_80"], r["median"], r["hi_80"], r["realized"])
            for r in bt["recent"][-RECENT_DAYS:]]
    if not rows:
        return None, "No recent one-day forecasts were supplied."
    inside = sum(r.inside for r in rows)
    above = sum(r.realized > r.hi for r in rows)
    below = sum(r.realized < r.lo for r in rows)
    clock = time_of_day([r.target_time for r in rows])
    at = f" at {clock}" if clock else ""
    intro = f"These are the backtest's forecasts of daily closes{at}. "
    summary = (f"Of the last {fmt.count(len(rows))} one-day forecasts, {fmt.count(inside)} "
               f"({fmt.pct(inside / len(rows), 0)}) closed inside the 80% range; {fmt.count(above)} closed above it "
               f"and {fmt.count(below)} below it. About 80% inside is what an honest 80% range delivers.")
    chart = RecentStrip(rows)
    label = "Strip chart of recent one-day forecasts. " + summary
    table = Table(
        "Recent one-day forecasts and outcomes",
        [Cell("Matured"), Cell("80% range", numeric=True), Cell("Median", numeric=True), Cell("Close", numeric=True),
         Cell("Result")],
        [[Cell(fmt.when(r.target_time), header=True), cell(f"{fmt.usd(r.lo)} – {fmt.usd(r.hi)}"), cell(fmt.usd(r.median)),
          cell(fmt.usd(r.realized)), Cell("inside" if r.inside else ("outside, above" if r.realized > r.hi else "outside, below"))]
         for r in reversed(rows)],
    )
    figure = Figure(
        id="recent",
        label=label,
        title="One-day 80% ranges and the close that followed",
        caption=f"Each bar is the 80% range forecast for the next day's close{at}; the dot is the close that followed.",
        drawings=[chart.svg(lay, label, css) for css, lay in SHORT_VARIANTS],
        hover=chart.hover(),
        tables=[table],
        legend=[("sw-range80", "80% range forecast a day earlier"), ("sw-inside", "close inside the range"),
                ("sw-outside", "close outside the range")],
    )
    return figure, intro + summary


def _model_groups(data: dict) -> list[dict]:
    """Every model named on the page, grouped by role, with a plain description of each."""
    roles: dict[str, str] = {}
    bt, drivers = data["backtest"], data["drivers"]
    named = [(r["model"], r["role"]) for h in (bt["horizons"] if bt else []) for r in h["leaderboard"]]
    named += [(m["model"], m["role"]) for b in (drivers["members"] if drivers else []) for m in b["members"]]
    if named:
        named.append((data["forecast"]["model"], "final"))
    for name, role in named:  # a model listed under several roles is grouped by the first in ROLES
        if name not in roles or ROLES.index(role) < ROLES.index(roles[name]):
            roles[name] = role
    return [
        {"title": ROLE_GROUPS[role],
         "models": [{"name": n, "text": model_sentence(n)} for n in sorted(n for n, r in roles.items() if r == role)]}
        for role in ROLES
        if role in roles.values()
    ]


def _trust(bt: dict | None, forecast: dict, slots: dict[int, str]) -> dict | None:
    if bt is None:
        return None
    reliability, reliability_table = _reliability(bt)
    recent, recent_summary = _recent(bt)
    final_names = {r["model"] for h in bt["horizons"] for r in h["leaderboard"] if r["role"] == "final"}
    return {
        "benchmark": bt["benchmark"],
        "benchmark_sentence": benchmark_sentence(bt["benchmark"], bt["second_benchmark"]),
        "leaderboard_lede": _leaderboard_lede(bt),
        "start": time_ref(bt["start"], "date"),
        "end": time_ref(bt["end"], "date"),
        "takeaways": trust_takeaways(bt, {h["days"]: h["prob_up"] for h in forecast["horizons"]}),
        "scorecard": _scorecard(bt) if bt["horizons"] else None,
        "reliability": reliability,
        "reliability_table": reliability_table,
        "leaderboards": [_leaderboard(h, bt) for h in sorted(bt["horizons"], key=lambda h: h["days"]) if h["leaderboard"]],
        "single_model": all(len(h["leaderboard"]) <= 1 for h in bt["horizons"]),
        "final_missing": bt["model"] not in final_names and any(h["leaderboard"] for h in bt["horizons"]),
        "rolling": _rolling(bt, slots),
        "recent": recent,
        "recent_count": fmt.count(len(bt["recent"])),
        "recent_summary": recent_summary,
    }


# --------------------------------------------------------------------------------------
# Behind today's forecast
# --------------------------------------------------------------------------------------


def _members(drivers: dict, forecast: dict, knots: dict[int, dict[float, float]]) -> tuple[list[Figure], Table | None]:
    blocks = {b["days"]: b["members"] for b in drivers["members"]}
    days_all = sorted(set(blocks) | set(knots))
    if not blocks:
        return [], None
    figures, table_rows, row_css = [], [], []
    p0 = forecast["origin_price"]

    def simple(q: float | None) -> float | None:
        return None if q is None else math.exp(q) - 1.0

    for days in days_all:
        rows: list[MemberRow] = []
        if days in knots:
            k = knots[days]
            rows.append(MemberRow(forecast["model"], label_lines(role_label("final")), simple(k[0.5]), simple(k[0.1]),
                                  simple(k[0.9]), True))
        members = sorted(blocks.get(days, []),
                         key=lambda m: (ROLES.index(m["role"]), -(m["weight"] or 0.0), m["model"]))
        for m in members:
            rows.append(MemberRow(m["model"], label_lines(role_label(m["role"], m["weight"])), simple(m["median"]),
                                  simple(m["lo_80"]), simple(m["hi_80"]), False))
        if not rows:
            continue
        panel = MembersPanel(rows)
        meds = [r.median for r in rows if r.median is not None and not r.final]
        spread = (f" Member medians range from {fmt.signed_pct(min(meds))} to {fmt.signed_pct(max(meds))}."
                  if meds else "")
        label = (f"Dot and range chart for {horizon_name(days)}: each model's median change and 80% range, "
                 f"{len(rows)} rows.{spread}")
        figures.append(Figure(id=f"mem-{days}", label=label, title=horizon_name(days), caption="",
                              drawings=[panel.svg(label)], hover=panel.hover()))
        for r in rows:
            table_rows.append([
                Cell(horizon_name(days), header=True),
                Cell(r.label),
                Cell(r.role),
                cell(f"{fmt.usd(p0 * (1.0 + r.median), sig=3)} ({fmt.signed_pct(r.median)})" if r.median is not None
                     else fmt.DASH, missing="no forecast"),
                cell(f"{fmt.usd(p0 * (1.0 + r.lo), sig=3)} – {fmt.usd(p0 * (1.0 + r.hi), sig=3)}"
                     if r.lo is not None and r.hi is not None else fmt.DASH, missing="no forecast"),
            ])
            row_css.append("is-final" if r.final else "")
    table = Table(
        "Each model's forecast from today's starting price",
        [Cell("Horizon"), Cell("Model"), Cell("Role"), Cell("Median", numeric=True), Cell("80% range", numeric=True)],
        table_rows,
        row_css=row_css,
    )
    return figures, table


def _indicator_value(ind: dict) -> str:
    v, kind = ind["value"], ind["kind"]
    if v is None:
        return fmt.DASH
    if kind == "usd":
        return fmt.usd(v)
    if kind in ("percent", "signed_percent"):
        decimals = 2 if 0 < abs(v) < 0.01 else 1
        return fmt.signed_pct(v, decimals) if kind == "signed_percent" else fmt.pct(v, decimals)
    return fmt.number(v, 0 if float(v).is_integer() else 2)


def _drivers(drivers: dict | None, forecast: dict, knots: dict[int, dict[float, float]]) -> dict | None:
    if drivers is None:
        return None
    vol = drivers["volatility"]
    vol_view = None
    if vol is not None:
        vol_view = {
            "daily": fmt.pct(vol["daily"]),
            "percentile": vol["percentile"],
            "percentile_text": fmt.pct(vol["percentile"], 0),
            "sentence": volatility_sentence(vol["daily"], vol["percentile"], vol["history_start"]),
        }
    figures, members_table = _members(drivers, forecast, knots)
    indicators = Table(
        "Key indicators today",
        [Cell("Indicator"), Cell("Today", numeric=True), Cell("Percentile in its history", numeric=True),
         Cell("What it means")],
        [
            [
                Cell(ind["name"], header=True),
                cell(_indicator_value(ind), missing="no data"),
                Cell(fmt.pct(ind["percentile"], 0) if ind["percentile"] is not None else fmt.DASH, numeric=True,
                     note=None if ind["percentile"] is not None else "no history",
                     meter=ind["percentile"],
                     sub=f"since {fmt.date(ind['since'])}" if ind["since"] and ind["percentile"] is not None else None),
                Cell(ind["meaning"]),
            ]
            for ind in drivers["indicators"]
        ],
        css="indicators",
    )
    return {
        "volatility": vol_view,
        "members": figures,
        "members_table": members_table,
        "indicators": indicators if drivers["indicators"] else None,
    }


# --------------------------------------------------------------------------------------
# Live record and data freshness
# --------------------------------------------------------------------------------------


#: Newest issued forecasts listed in the live-record table (the summary counts all of them).
LIVE_TABLE_ROWS = 90


def _live(rows: list[dict], generated_at: datetime) -> dict:
    matured = [r for r in rows if r["realized"] is not None]
    newest = sorted(rows, key=lambda r: (r["issued_at"], r["days"]), reverse=True)[:LIVE_TABLE_ROWS]
    table_rows, row_css = [], []
    for r in newest:
        target = r["origin"] + r["days"] * _DAY
        if r["realized"] is not None:
            inside = r["lo_80"] <= r["realized"] <= r["hi_80"]
            change = r["realized"] / r["origin_price"] - 1.0
            outcome = Cell(f"{fmt.usd(r['realized'])} ({fmt.signed_pct(change)})", numeric=True)
            result = Cell("inside the range" if inside else "outside the range", css="nowrap " + ("ok" if inside else "miss"))
            row_css.append("")
        elif target > generated_at:
            outcome = Cell(fmt.DASH, numeric=True, note="not yet")
            result = Cell("pending", css="pending")
            row_css.append("is-pending")
        else:
            outcome = Cell(fmt.DASH, numeric=True, note="no close recorded")
            result = Cell("awaiting data", css="pending")
            row_css.append("is-pending")
        table_rows.append([
            Cell(f"{fmt.day(r['issued_at'])}, {r['issued_at']:%H:%M}", header=True, css="nowrap"),
            Cell(horizon_name(r["days"]), css="nowrap"),
            Cell(f"{fmt.day(target)}, {target:%H:%M}", css="nowrap"),
            cell(fmt.usd(r["origin_price"])),
            cell(fmt.usd(r["median"], sig=3)),
            cell(f"{fmt.usd(r['lo_80'], sig=3)} – {fmt.usd(r['hi_80'], sig=3)}"),
            cell(fmt.prob(r["prob_up"])),
            outcome,
            result,
        ])
    caption = ("Forecasts issued by this tool, newest first" if len(rows) <= LIVE_TABLE_ROWS
               else f"The newest {fmt.count(LIVE_TABLE_ROWS)} of {fmt.count(len(rows))} forecasts issued by this tool")
    table = Table(
        caption,
        [Cell("Issued (UTC)"), Cell("Horizon"), Cell("Target (UTC)"), Cell("Start price", numeric=True),
         Cell("Median", numeric=True), Cell("80% range", numeric=True), Cell("Chance higher", numeric=True),
         Cell("Outcome", numeric=True), Cell("Result")],
        table_rows,
        css="live",
        row_css=row_css,
    )
    return {"empty": not rows, "summary": live_sentence(matured, len(rows) - len(matured)), "table": table}


def _sources(rows: list[dict], generated_at: datetime) -> tuple[list[dict], list[Alert]]:
    view, alerts = [], []
    for s in rows:
        if s["last_time"] is None:
            state, age = "missing", None
        else:
            hours = (generated_at - s["last_time"]).total_seconds() / 3600.0
            age = fmt.age(max(hours, 0.0))
            state = "stale" if hours > s["max_age_hours"] else "fresh"
        view.append({
            "name": s["name"],
            "last": time_ref(s["last_time"]) if s["last_time"] else None,
            "age": age,
            "state": state,
            "required": s["required"],
            "limit": fmt.age(s["max_age_hours"]),
            "note": s["note"],
        })
        if s["required"] and state != "fresh":
            what = (f"No data was received from {s['name']}." if state == "missing"
                    else f"The newest data from {s['name']} is {age} older than this report; it should be at most "
                         f"{fmt.age(s['max_age_hours'])} old.")
            alerts.append(Alert(
                f"Required data is {state}: {s['name']}",
                f"{what} The forecast depends on it, so treat today's numbers with extra caution."
                + (f" Note: {s['note']}" if s["note"] else ""),
            ))
    return view, alerts


# --------------------------------------------------------------------------------------
# Whole page
# --------------------------------------------------------------------------------------


def _horizon_slots(data: dict) -> dict[int, str]:
    """Categorical colour slot per horizon, by horizon order, so a horizon keeps its colour."""
    days = sorted({h["days"] for h in data["forecast"]["horizons"]}
                  | {h["days"] for h in (data["backtest"] or {}).get("horizons", [])})
    return {d: f"s{min(i + 1, N_SLOTS)}" for i, d in enumerate(days)}


def build_view(data: dict) -> dict:
    """The complete view model for the template, from normalised report data."""
    forecast = data["forecast"]
    generated = data["generated_at"]
    knots = forecast_knots(forecast)
    slots = _horizon_slots(data)
    sources, alerts = _sources(data["sources"], generated)
    if generated - forecast["origin"] > STALE_FORECAST:
        alerts.insert(0, Alert(
            "This forecast is old",
            f"It starts from the price at {fmt.when(forecast['origin'])}, "
            f"{fmt.age((generated - forecast['origin']).total_seconds() / 3600.0)} before this report was generated.",
        ))
    if not knots:
        alerts.insert(0, Alert("No forecast", "The model produced no forecast for any horizon."))
    trust = _trust(data["backtest"], forecast, slots)
    figures = [_fan(data, knots)]
    if trust:
        figures += trust["reliability"]
        figures += [f for f in (trust["rolling"], trust["recent"]) if f]
    drivers = _drivers(data["drivers"], forecast, knots)
    if drivers:
        figures += drivers["members"]
    spot = data["spot"]
    return {
        "title": f"Bitcoin price forecast, {fmt.date(forecast['origin'])}",
        "notice": data["notice"],
        "generated": time_ref(generated),
        "tool_version": data["tool_version"],
        "alerts": alerts,
        "spot": {
            "price": fmt.usd(spot["price"]),
            "time": time_ref(spot["time"]),
            "source": spot["source"],
        },
        "origin": time_ref(forecast["origin"]),
        "origin_price": fmt.usd(forecast["origin_price"]),
        "headline": _headline(forecast, knots, data["backtest"]),
        "fan": figures[0],
        "trust": trust,
        "drivers": drivers,
        "live": _live(data["live"], generated),
        "sources": sources,
        "hover": {f.id: f.hover for f in figures},
        "members_list": sorted({m["model"] for b in (data["drivers"] or {}).get("members", []) for m in b["members"]
                                if m["role"] == "member"}),
        "model_groups": _model_groups(data),
    }


__all__ = ["Alert", "Cell", "Figure", "Table", "TimeRef", "build_view"]
