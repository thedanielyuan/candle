"""Hand-built inline SVG charts for the report.

Each chart is a small class: the constructor fixes the data domain, :meth:`svg` draws it for
one layout (full-width charts are drawn at three widths and CSS shows the one that fits, so
text stays legible from phone to desktop), and :meth:`hover` returns the read-out payload
the page's script uses for the crosshair and tooltip.  Hover positions are fractions of the
plot area, so one payload serves every drawing.  Colours are never written here: marks carry classes that the stylesheet maps to
light- and dark-mode palettes.

The forecast cone is built by :func:`build_cone` from quantiles at a few horizons.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from markupsafe import Markup

from . import fmt
from .svg import Linear, area_path, epoch_days, group, line_path, nice_domain, num, spread_labels, tag, time_ticks

#: Central intervals drawn as bands: (coverage, lower level, upper level), widest first.
BANDS: tuple[tuple[float, float, float], ...] = ((0.95, 0.025, 0.975), (0.80, 0.1, 0.9), (0.50, 0.25, 0.75))
#: Days of daily closes shown before the forecast origin.
HISTORY_DAYS = 180

_DAY = timedelta(days=1)
#: Placeholder time domain for a chart with no data (keeps the drawing well defined).
_EMPTY_SPAN = (datetime(2000, 1, 1, tzinfo=timezone.utc), datetime(2000, 1, 2, tzinfo=timezone.utc))
_CHAR_W = 7.0  # approximate width of one 12px tabular digit, for sizing margins


@dataclass(frozen=True)
class Layout:
    """Pixel geometry of one drawing of a chart."""

    width: int
    height: int
    left: int
    right: int
    top: int
    bottom: int
    x_ticks: int = 6
    end_labels: bool = True

    @property
    def x0(self) -> float:
        return float(self.left)

    @property
    def x1(self) -> float:
        return float(self.width - self.right)

    @property
    def y0(self) -> float:
        return float(self.top)

    @property
    def y1(self) -> float:
        return float(self.height - self.bottom)


WIDE = Layout(width=880, height=360, left=64, right=100, top=26, bottom=30, x_ticks=9, end_labels=True)
MEDIUM = Layout(width=560, height=330, left=60, right=86, top=26, bottom=30, x_ticks=6, end_labels=True)
NARROW = Layout(width=340, height=290, left=52, right=12, top=26, bottom=30, x_ticks=4, end_labels=False)
WIDE_SHORT = Layout(width=880, height=260, left=56, right=20, top=16, bottom=30, x_ticks=10, end_labels=False)
MEDIUM_SHORT = Layout(width=560, height=240, left=52, right=16, top=16, bottom=30, x_ticks=6, end_labels=False)
NARROW_SHORT = Layout(width=340, height=220, left=48, right=12, top=16, bottom=30, x_ticks=4, end_labels=False)

#: The drawings of a full-width chart: (css class, layout).  The stylesheet shows the
#: one that fits the screen, so text stays near its design size from phone to desktop.
VARIANTS: tuple[tuple[str, Layout], ...] = (("v-wide", WIDE), ("v-medium", MEDIUM), ("v-narrow", NARROW))
SHORT_VARIANTS: tuple[tuple[str, Layout], ...] = (
    ("v-wide", WIDE_SHORT), ("v-medium", MEDIUM_SHORT), ("v-narrow", NARROW_SHORT),
)


@dataclass
class HoverPoint:
    """One snap position of the crosshair and what the tooltip says there."""

    f: float  # position along the hover axis, 0..1 of the plot
    title: str
    rows: list[tuple[str, ...]]  # (value, label[, key css class]); the value is shown strong
    dots: list[tuple[float, str]] = field(default_factory=list)  # (position 0..1 on the other axis, css class)

    def as_json(self) -> dict:
        return {
            "f": round(self.f, 5),
            "title": self.title,
            "rows": [list(r) for r in self.rows],
            "dots": [[round(p, 5), c] for p, c in self.dots],
        }


def hover_payload(points: list[HoverPoint], axis: str = "x") -> dict:
    """The JSON the page script reads: snap positions in order along ``axis``."""
    return {"axis": axis, "points": [p.as_json() for p in points]}


def _svg(layout_w: int, layout_h: int, plot: tuple[float, float, float, float], label: str, variant: str,
         body: Markup, n_dots: int) -> Markup:
    """The outer ``<svg>``: accessible name, plot box for the script, and the hover layer."""
    x0, y0, x1, y1 = plot
    hover = group(
        tag("line", {"class": "xhair", "x1": x0, "x2": x0, "y1": y0, "y2": y1}),
        *[tag("circle", {"class": "hdot", "r": 4, "cx": x0, "cy": y0}) for _ in range(n_dots)],
        class_="hover-layer",
        aria_hidden="true",
    )
    return tag(
        "svg",
        {
            "class": f"chart-svg {variant}",
            "viewBox": f"0 0 {layout_w} {layout_h}",
            "role": "img",
            "aria-label": label,
            "tabindex": "0",
            "data-plot": f"{num(x0)} {num(y0)} {num(x1)} {num(y1)}",
        },
        body,
        hover,
    )


def _y_axis(scale: Linear, ticks: list[float], labels: list[str], x0: float, x1: float) -> Markup:
    lines = [tag("line", {"class": "grid", "x1": x0, "x2": x1, "y1": scale(t), "y2": scale(t)}) for t in ticks]
    texts = [
        tag("text", {"class": "tick", "x": x0 - 8, "y": scale(t), "dy": "0.32em", "text-anchor": "end"}, label)
        for t, label in zip(ticks, labels)
    ]
    return group(*lines, *texts, class_="y-axis")


def _time_axis(scale: Linear, t0: datetime, t1: datetime, y: float, max_ticks: int) -> Markup:
    parts = [tag("line", {"class": "baseline", "x1": scale.r0, "x2": scale.r1, "y1": y, "y2": y})]
    for t, label in time_ticks(t0, t1, max_ticks):
        x = scale(epoch_days(t))
        parts.append(tag("line", {"class": "tickmark", "x1": x, "x2": x, "y1": y, "y2": y + 4}))
        parts.append(tag("text", {"class": "tick", "x": x, "y": y + 18, "text-anchor": "middle"}, label))
    return group(*parts, class_="x-axis")


def _margin_for(labels: list[str], minimum: int) -> int:
    return max(minimum, int(14 + _CHAR_W * max((len(s) for s in labels), default=0)))


# --------------------------------------------------------------------------------------
# The forecast cone
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cone:
    """Price quantiles along the forecast path, one value per whole day from the origin."""

    days: list[int]
    prices: dict[float, list[float]]  # quantile level -> price at each day

    @property
    def last_day(self) -> int:
        return self.days[-1]


def build_cone(origin_price: float, knots: dict[int, dict[float, float]]) -> Cone | None:
    """Interpolate the cone between horizons smoothly in time.

    ``knots`` maps a horizon in days to ``{level: log-return quantile}`` for the levels in
    :data:`BANDS` and the median.  Between horizons ``h0 < d < h1`` the standardized
    quantile ``q / sqrt(d)`` is interpolated linearly in ``log(d)``; before the first
    horizon it is held at the first horizon's value.  The cone therefore widens like the
    square root of time (as a random walk does), passes exactly through every given
    quantile, and its bands cannot cross because each day is a convex combination of
    sorted quantile vectors.  Returns ``None`` when there are no knots.
    """
    if not knots:
        return None
    hs = sorted(knots)
    levels = sorted(knots[hs[0]])
    g = {h: np.array([knots[h][lv] for lv in levels]) / math.sqrt(h) for h in hs}
    days = list(range(0, hs[-1] + 1))
    rows = []
    for d in days:
        if d == 0:
            rows.append(np.zeros(len(levels)))
            continue
        if d <= hs[0]:
            gd = g[hs[0]]
        else:
            k = next(i for i, h in enumerate(hs) if h >= d)
            h0, h1 = hs[k - 1], hs[k]
            w = (math.log(d) - math.log(h0)) / (math.log(h1) - math.log(h0))
            gd = (1.0 - w) * g[h0] + w * g[h1]
        rows.append(gd * math.sqrt(d))
    q = np.vstack(rows)
    prices = origin_price * np.exp(q)
    return Cone(days=days, prices={lv: prices[:, i].tolist() for i, lv in enumerate(levels)})


# --------------------------------------------------------------------------------------
# Fan chart: recent closes and the forecast cone
# --------------------------------------------------------------------------------------


class FanChart:
    """About 180 days of daily prices followed by the forecast cone (median, 50/80/95% bands).

    ``price_label`` names the history points in the hover rows ("daily close" by default);
    ``history_days`` is how many days of history before the origin are kept (180 by default);
    ``money`` formats forecast prices in the end label and hover rows (three significant figures by
    default).
    """

    def __init__(self, history: list[tuple[datetime, float]], origin: datetime, origin_price: float,
                 cone: Cone | None, price_label: str = "daily close", history_days: int = HISTORY_DAYS,
                 money: Callable[[float], str] | None = None) -> None:
        start = origin - history_days * _DAY
        self.price_label = price_label
        self.money = money or (lambda x: fmt.usd(x, sig=3))
        self.history = [(t, c) for t, c in history if t >= start]
        self.origin = origin
        self.origin_price = origin_price
        self.cone = cone
        self.t0 = self.history[0][0] if self.history else start
        self.t1 = origin + (cone.last_day if cone else 30) * _DAY
        values = [c for _, c in self.history] + [origin_price]
        if cone:
            values += cone.prices[0.025] + cone.prices[0.975]
        self.y_lo, self.y_hi, self.y_ticks = nice_domain(min(values), max(values), 5)
        self.y_labels = fmt.usd_axis(self.y_ticks)

    def _scales(self, lay: Layout) -> tuple[Linear, Linear]:
        left = _margin_for(self.y_labels, lay.left)
        x = Linear(epoch_days(self.t0), epoch_days(self.t1), left, lay.x1)
        y = Linear(self.y_lo, self.y_hi, lay.y1, lay.y0)
        return x, y

    def svg(self, lay: Layout, label: str, variant: str) -> Markup:
        x, y = self._scales(lay)
        ox = x(epoch_days(self.origin))
        parts = [_y_axis(y, self.y_ticks, self.y_labels, x.r0, x.r1)]
        parts.append(tag("line", {"class": "now", "x1": ox, "x2": ox, "y1": lay.y0 - 14, "y2": lay.y1}))
        parts.append(tag("text", {"class": "note", "x": ox - 6, "y": lay.y0 - 6, "text-anchor": "end"}, "past"))
        parts.append(tag("text", {"class": "note", "x": ox + 6, "y": lay.y0 - 6}, "forecast"))
        if self.cone:
            xs = [x(epoch_days(self.origin + d * _DAY)) for d in self.cone.days]
            for coverage, lo, hi in BANDS:
                d = area_path(xs, [y(p) for p in self.cone.prices[hi]], [y(p) for p in self.cone.prices[lo]])
                parts.append(tag("path", {"class": f"band band{int(coverage * 100)}", "d": d}))
            median = [(px, y(p)) for px, p in zip(xs, self.cone.prices[0.5])]
            parts.append(tag("path", {"class": "line median", "d": line_path(median)}))
            if lay.end_labels:
                parts.append(self._end_labels(xs[-1], y, lay))
        else:
            parts.append(tag("text", {"class": "note", "x": (ox + x.r1) / 2, "y": (lay.y0 + lay.y1) / 2,
                                      "text-anchor": "middle"}, "no forecast"))
        if self.history:
            pts = [(x(epoch_days(t)), y(c)) for t, c in self.history]
            parts.append(tag("path", {"class": "line close", "d": line_path(pts)}))
        parts.append(tag("circle", {"class": "dot origin", "r": 4, "cx": ox, "cy": y(self.origin_price)}))
        parts.append(_time_axis(x, self.t0, self.t1, lay.y1, lay.x_ticks))
        plot = (x.r0, lay.y0, x.r1, lay.y1)
        return _svg(lay.width, lay.height, plot, label, variant, Markup("").join(parts), n_dots=1)

    def _end_labels(self, x_end: float, y: Linear, lay: Layout) -> Markup:
        cone = self.cone
        assert cone is not None
        items = [(y(cone.prices[0.5][-1]), self.money(cone.prices[0.5][-1]), "label strong")]
        for coverage, _, hi in BANDS:
            items.append((y(cone.prices[hi][-1]), f"{int(coverage * 100)}%", "label"))
        placed = spread_labels([it[0] for it in items], 14.0, lay.y0 + 4, lay.y1 - 4)
        return group(
            *[
                tag("text", {"class": cls, "x": x_end + 8, "y": py, "dy": "0.32em"}, text)
                for (_, text, cls), py in zip(items, placed)
            ]
        )

    def hover(self) -> dict:
        x = Linear(epoch_days(self.t0), epoch_days(self.t1), 0.0, 1.0)
        y = Linear(self.y_lo, self.y_hi, 0.0, 1.0)
        points = []
        for t, c in self.history:
            rows = [(fmt.usd(c), self.price_label)]
            if t == self.origin:
                rows.append(("start", "of the forecast"))
            points.append(HoverPoint(x(epoch_days(t)), fmt.day(t) + f" {t.year}", rows, [(y(c), "hdot-close")]))
        if self.cone:
            for d in self.cone.days[1:]:
                t = self.origin + d * _DAY
                p = self.cone.prices
                rows = [(self.money(p[0.5][d]), "median forecast")]
                for coverage, lo, hi in reversed(BANDS):
                    rows.append((f"{self.money(p[lo][d])} – {self.money(p[hi][d])}", f"{int(coverage * 100)}% range"))
                title = f"{fmt.day(t)} {t.year} · {d} day{'s' if d > 1 else ''} ahead"
                points.append(HoverPoint(x(epoch_days(t)), title, rows, [(y(p[0.5][d]), "hdot-median")]))
        return hover_payload(points)


# --------------------------------------------------------------------------------------
# Rolling calibration: trailing-window coverage over time, one line per horizon
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Series:
    """One line of a multi-series time chart."""

    label: str
    css: str  # class carrying the series colour, e.g. "s1"
    points: list[tuple[datetime, float | None]]


class RollingChart:
    """Trailing-window coverage of the central interval for each horizon, with the promise line."""

    def __init__(self, series: list[Series], nominal: float) -> None:
        self.series = [s for s in series if any(v is not None for _, v in s.points)]
        self.nominal = nominal
        times = [t for s in self.series for t, _ in s.points]
        values = [v for s in self.series for _, v in s.points if v is not None] + [nominal]
        self.t0, self.t1 = (min(times), max(times)) if times else _EMPTY_SPAN
        lo = min(min(values), nominal - 0.1)
        hi = max(max(values), min(nominal + 0.1, 1.0))
        self.y_lo, self.y_hi, self.y_ticks = nice_domain(max(lo, 0.0), min(hi, 1.0), 4)

    def svg(self, lay: Layout, label: str, variant: str) -> Markup:
        labels = [fmt.pct(t, 0) for t in self.y_ticks]
        x = Linear(epoch_days(self.t0), epoch_days(self.t1), _margin_for(labels, lay.left), lay.x1)
        y = Linear(self.y_lo, self.y_hi, lay.y1, lay.y0)
        parts = [_y_axis(y, self.y_ticks, labels, x.r0, x.r1)]
        ny = y(self.nominal)
        parts.append(tag("line", {"class": "promise", "x1": x.r0, "x2": x.r1, "y1": ny, "y2": ny}))
        for s in self.series:
            pts = [(x(epoch_days(t)), None if v is None else y(v)) for t, v in s.points]
            parts.append(tag("path", {"class": f"line series {s.css}", "d": line_path(pts)}))
        if self.series:
            parts.append(_time_axis(x, self.t0, self.t1, lay.y1, lay.x_ticks))
        plot = (x.r0, lay.y0, x.r1, lay.y1)
        return _svg(lay.width, lay.height, plot, label, variant, Markup("").join(parts), n_dots=len(self.series))

    def hover(self) -> dict:
        if not self.series:
            return hover_payload([])
        x = Linear(epoch_days(self.t0), epoch_days(self.t1), 0.0, 1.0)
        y = Linear(self.y_lo, self.y_hi, 0.0, 1.0)
        grid = max(self.series, key=lambda s: len(s.points))
        lookup = [({t: v for t, v in s.points}, sorted(t for t, _ in s.points)) for s in self.series]
        points = []
        for t, _ in grid.points:
            rows, dots = [], []
            for s, (values, times) in zip(self.series, lookup):
                near = _nearest(times, t, max_gap=timedelta(days=4))
                v = values[near] if near is not None else None
                rows.append((fmt.pct(v), s.label, s.css))
                if v is not None:
                    dots.append((y(v), f"hdot-{s.css}"))
            points.append(HoverPoint(x(epoch_days(t)), f"window ending {fmt.date(t)}", rows, dots))
        return hover_payload(points)


def _nearest(times: list[datetime], t: datetime, max_gap: timedelta) -> datetime | None:
    """The element of sorted ``times`` closest to ``t``, if within ``max_gap``."""
    if not times:
        return None
    i = int(np.searchsorted(np.array([epoch_days(s) for s in times]), epoch_days(t)))
    candidates = [times[j] for j in (i - 1, i) if 0 <= j < len(times)]
    best = min(candidates, key=lambda s: abs(s - t))
    return best if abs(best - t) <= max_gap else None


# --------------------------------------------------------------------------------------
# Recent strip: the last ~120 one-day forecasts against what happened
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RecentRow:
    target_time: datetime
    lo: float
    median: float
    hi: float
    realized: float

    @property
    def inside(self) -> bool:
        return self.lo <= self.realized <= self.hi


class RecentStrip:
    """Each day's 80% range as a floating bar, the realized close as a dot (hollow when outside)."""

    def __init__(self, rows: list[RecentRow]) -> None:
        self.rows = rows
        values = [v for r in rows for v in (r.lo, r.hi, r.realized)] or [1.0]
        self.y_lo, self.y_hi, self.y_ticks = nice_domain(min(values), max(values), 4, max_intervals=7)
        self.y_labels = fmt.usd_axis(self.y_ticks)
        if rows:
            self.t0 = rows[0].target_time - 0.5 * _DAY
            self.t1 = rows[-1].target_time + 0.5 * _DAY
        else:
            self.t0, self.t1 = _EMPTY_SPAN

    def svg(self, lay: Layout, label: str, variant: str) -> Markup:
        x = Linear(epoch_days(self.t0), epoch_days(self.t1), _margin_for(self.y_labels, lay.left), lay.x1)
        y = Linear(self.y_lo, self.y_hi, lay.y1, lay.y0)
        slot = (x.r1 - x.r0) / max(len(self.rows), 1)
        bar_w = max(1.5, min(6.0, slot * 0.6))
        dot_r = max(2.0, min(3.5, slot * 0.45))
        parts = [_y_axis(y, self.y_ticks, self.y_labels, x.r0, x.r1)]
        bars, inside, outside = [], [], []
        for r in self.rows:
            cx = x(epoch_days(r.target_time))
            top, bottom = y(r.hi), y(r.lo)
            bars.append(tag("rect", {"class": "range80", "x": cx - bar_w / 2, "y": top, "width": bar_w,
                                     "height": max(bottom - top, 1.0), "rx": min(bar_w / 2, 2.0)}))
            if r.inside:
                inside.append(tag("circle", {"class": "dot inside", "r": dot_r, "cx": cx, "cy": y(r.realized)}))
            else:
                outside.append(tag("circle", {"class": "dot outside", "r": dot_r + 1.0, "cx": cx, "cy": y(r.realized)}))
        parts += [group(*bars), group(*inside), group(*outside)]
        if self.rows:
            parts.append(_time_axis(x, self.t0, self.t1, lay.y1, lay.x_ticks))
        plot = (x.r0, lay.y0, x.r1, lay.y1)
        return _svg(lay.width, lay.height, plot, label, variant, Markup("").join(parts), n_dots=1)

    def hover(self) -> dict:
        x = Linear(epoch_days(self.t0), epoch_days(self.t1), 0.0, 1.0)
        y = Linear(self.y_lo, self.y_hi, 0.0, 1.0)
        points = [
            HoverPoint(
                x(epoch_days(r.target_time)),
                fmt.when(r.target_time),
                [
                    (fmt.usd(r.realized), "close"),
                    (f"{fmt.usd(r.lo)} – {fmt.usd(r.hi)}", "80% range forecast a day earlier"),
                    ("inside" if r.inside else "outside", "the range"),
                ],
                [(y(r.realized), "hdot-close")],
            )
            for r in self.rows
        ]
        return hover_payload(points)


# --------------------------------------------------------------------------------------
# Reliability panel: promised against observed quantile frequencies, one horizon
# --------------------------------------------------------------------------------------

RELIABILITY = Layout(width=280, height=264, left=46, right=14, top=26, bottom=40, end_labels=False)


class ReliabilityPanel:
    """Observed share of outcomes below each forecast quantile against the promised share."""

    def __init__(self, points: list[tuple[float, float | None]]) -> None:
        self.points = sorted(points)

    def svg(self, label: str) -> Markup:
        lay = RELIABILITY
        x = Linear(0.0, 1.0, lay.x0, lay.x1)
        y = Linear(0.0, 1.0, lay.y1, lay.y0)
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
        parts = [_y_axis(y, ticks, [fmt.pct(t, 0) for t in ticks], x.r0, x.r1)]
        parts.append(tag("line", {"class": "baseline", "x1": x.r0, "x2": x.r1, "y1": lay.y1, "y2": lay.y1}))
        for t in ticks[1:]:  # the 0% corner is already labelled by the y axis
            parts.append(tag("text", {"class": "tick", "x": x(t), "y": lay.y1 + 16, "text-anchor": "middle"}, fmt.pct(t, 0)))
        parts.append(tag("text", {"class": "note", "x": (x.r0 + x.r1) / 2, "y": lay.y1 + 33, "text-anchor": "middle"},
                         "promised share below the forecast line"))
        parts.append(tag("text", {"class": "note", "x": 4, "y": 12}, "actual share below it"))
        parts.append(tag("line", {"class": "promise", "x1": x(0), "y1": y(0), "x2": x(1), "y2": y(1)}))
        pts = [(x(lv), None if obs is None else y(obs)) for lv, obs in self.points]
        parts.append(tag("path", {"class": "line accent", "d": line_path(pts)}))
        parts += [tag("circle", {"class": "dot accent", "r": 4, "cx": px, "cy": py}) for px, py in pts if py is not None]
        plot = (x.r0, lay.y0, x.r1, lay.y1)
        return _svg(lay.width, lay.height, plot, label, "v-single", Markup("").join(parts), n_dots=1)

    def hover(self) -> dict:
        points = []
        for lv, obs in self.points:
            rows = [(fmt.pct(obs), "of outcomes fell below it"), (fmt.pct(lv, 1 if lv * 100 % 1 else 0), "promised")]
            dots = [] if obs is None else [(obs, "hdot-accent")]
            points.append(HoverPoint(lv, f"{fmt.pct(lv, 1 if lv * 100 % 1 else 0)} forecast quantile", rows, dots))
        return hover_payload(points)


# --------------------------------------------------------------------------------------
# Member models: each model's median and 80% range at one horizon
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MemberRow:
    label: str  # model name
    sub: tuple[str, ...]  # one or two lines under the name: ("ensemble member,", "weight 30%")
    median: float | None  # simple return, 0.012 = +1.2%
    lo: float | None
    hi: float | None
    final: bool

    @property
    def role(self) -> str:
        """The role text on one line, for tables and tooltips."""
        return " ".join(self.sub)


class MembersPanel:
    """Dot-and-range rows: where each model puts the median and the 80% range."""

    ROW_H = 30  # a row with one line under the name
    ROW_H2 = 46  # a row with two

    def __init__(self, rows: list[MemberRow]) -> None:
        self.rows = rows
        values = [v for r in rows for v in (r.lo, r.hi, r.median) if v is not None] + [0.0]
        self.lo, self.hi, self.ticks = nice_domain(min(values), max(values), 3, max_intervals=4)
        heights = [self.ROW_H2 if len(r.sub) > 1 else self.ROW_H for r in rows]
        self.plot_height = sum(heights)
        #: Each row's centre, measured from the top of the plot.
        self.centres = [sum(heights[:i]) + h / 2.0 for i, h in enumerate(heights)]

    def layout(self) -> Layout:
        return Layout(width=340, height=12 + self.plot_height + 30, left=146, right=16, top=12,
                      bottom=30, end_labels=False)

    def svg(self, label: str) -> Markup:
        lay = self.layout()
        x = Linear(self.lo, self.hi, lay.x0, lay.x1)
        parts = []
        for t in self.ticks:
            parts.append(tag("line", {"class": "zero" if t == 0 else "grid", "x1": x(t), "x2": x(t),
                                      "y1": lay.y0, "y2": lay.y1}))
            parts.append(tag("text", {"class": "tick", "x": x(t), "y": lay.y1 + 18, "text-anchor": "middle"},
                             fmt.signed_pct(t, 0 if all(float(v * 100).is_integer() for v in self.ticks) else 1)))
        for r, centre in zip(self.rows, self.centres):
            cy = lay.y0 + centre
            cls = "final" if r.final else "member"
            name = r.label if len(r.label) <= 19 else r.label[:18] + "\u2026"
            top = cy - 3 - 6.5 * (len(r.sub) - 1)
            parts.append(tag("text", {"class": f"rowlabel {cls}", "x": 8, "y": top}, name))
            for k, line in enumerate(r.sub):
                parts.append(tag("text", {"class": "rowsub", "x": 8, "y": top + 14 + 13 * k}, line))
            if r.lo is not None and r.hi is not None:
                parts.append(tag("line", {"class": f"range {cls}", "x1": x(r.lo), "x2": x(r.hi), "y1": cy, "y2": cy}))
            if r.median is not None:
                parts.append(tag("circle", {"class": f"dot {cls}", "r": 4.5, "cx": x(r.median), "cy": cy}))
            else:
                parts.append(tag("text", {"class": "note", "x": x(0) + 6, "y": cy + 4}, "no forecast"))
        plot = (lay.x0, lay.y0, lay.x1, lay.y1)
        return _svg(lay.width, lay.height, plot, label, "v-single", Markup("").join(parts), n_dots=0)

    def hover(self) -> dict:
        span = max(self.plot_height, 1)
        points = []
        for r, centre in zip(self.rows, self.centres):
            rows = [(fmt.signed_pct(r.median), "median change"),
                    (f"{fmt.signed_pct(r.lo)} to {fmt.signed_pct(r.hi)}", "80% range")]
            points.append(HoverPoint(centre / span, f"{r.label} · {r.role}", rows))
        return hover_payload(points, axis="y")
