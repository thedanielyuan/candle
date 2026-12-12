"""Small, dependency-free helpers for building inline SVG as escaped markup.

Coordinates are written with at most one decimal so output is compact and deterministic.
Every attribute value and text node goes through :func:`markupsafe.escape`; the only way
to put raw markup into a document is to pass a :class:`~markupsafe.Markup` child.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable, Sequence

from markupsafe import Markup, escape

from .fmt import MONTHS


def num(x: float) -> str:
    """A coordinate: one decimal at most, no trailing ``.0``, never ``-0``."""
    text = f"{round(float(x), 1):.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return "0" if text == "-0" else text


def tag(name: str, attrs: dict[str, object] | None = None, *children: object) -> Markup:
    """``<name attr="...">children</name>``; attributes with value ``None`` are left out.

    Attribute order follows the dict, so output is deterministic.  Children that are not
    :class:`Markup` are escaped as text.  Elements without children self-close.
    """
    parts = [name]
    for key, value in (attrs or {}).items():
        if value is None:
            continue
        if isinstance(value, float):
            value = num(value)
        parts.append(f'{key}="{escape(str(value))}"')
    head = " ".join(parts)
    if not children:
        return Markup(f"<{head}/>")
    body = "".join(str(c) if isinstance(c, Markup) else str(escape(str(c))) for c in children)
    return Markup(f"<{head}>{body}</{name}>")


def group(*children: Markup, **attrs: object) -> Markup:
    """A ``<g>`` with the given (already-escaped) children; ``class_`` sets ``class``."""
    return tag("g", {k.rstrip("_").replace("_", "-"): v for k, v in attrs.items()}, Markup("").join(children))


class Linear:
    """A linear map from a data domain onto a pixel range."""

    def __init__(self, d0: float, d1: float, r0: float, r1: float) -> None:
        if d1 == d0:
            d0, d1 = d0 - 0.5, d1 + 0.5
        self.d0, self.d1, self.r0, self.r1 = float(d0), float(d1), float(r0), float(r1)

    def __call__(self, x: float) -> float:
        return self.r0 + (float(x) - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0)

    def fraction(self, x: float) -> float:
        """Position of ``x`` along the domain, 0 at ``d0`` and 1 at ``d1``."""
        return (float(x) - self.d0) / (self.d1 - self.d0)


def nice_step(span: float, target: int) -> float:
    """A round step (1, 2, 2.5 or 5 times a power of ten) giving about ``target`` intervals."""
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / max(target, 1)
    power = 10 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= m * power * (1 + 1e-9):
            return m * power
    return 10.0 * power


def nice_domain(lo: float, hi: float, target: int = 5, max_intervals: int | None = None) -> tuple[float, float, list[float]]:
    """Extend ``[lo, hi]`` to round tick values; returns (lo, hi, ticks).

    Every round step (1, 2, 2.5 or 5 times a power of ten) giving between ``target - 1`` and
    ``max_intervals`` (default ``target + 3``) intervals is tried, and the one that wastes
    the least space beyond the data wins (ties: fewer ticks), so the axis hugs the data.
    """
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        pad = abs(lo) * 0.05 or 1.0
        lo, hi = lo - pad, hi + pad
    max_intervals = target + 3 if max_intervals is None else max_intervals
    best: tuple[float, int, float, float] | None = None
    for k in range(max(target - 1, 1), max_intervals + 1):
        step = nice_step(hi - lo, k)
        start = math.floor(lo / step + 1e-9) * step
        stop = math.ceil(hi / step - 1e-9) * step
        count = int(round((stop - start) / step))
        if count > max_intervals:
            continue
        key = (round((stop - start) / (hi - lo), 9), count, start, step)
        if best is None or key[:2] < best[:2]:
            best = key
    if best is None:  # even the coarsest step is too fine: fall back to one round step
        step = nice_step(hi - lo, max(max_intervals, 1))
        start = math.floor(lo / step + 1e-9) * step
        count = max(1, int(math.ceil((hi - start) / step - 1e-9)))
    else:
        _, count, start, step = best
    ticks = [round(start + i * step, 12) for i in range(count + 1)]
    return ticks[0], ticks[-1], ticks


def epoch_days(t: datetime) -> float:
    """``t`` as fractional days since the Unix epoch (a linear time coordinate)."""
    return t.timestamp() / 86400.0


def time_ticks(t0: datetime, t1: datetime, max_ticks: int) -> list[tuple[datetime, str]]:
    """Calendar ticks within ``[t0, t1]`` with labels, at most ``max_ticks`` of them.

    Spans up to two years get month starts every 1, 2, 3 or 6 months (labelled ``Oct``;
    January and the first tick also carry the year), longer spans get year starts every
    1, 2, 5 or 10 years (labelled ``2027``).
    """
    max_ticks = max(max_ticks, 2)
    months_span = (t1.year - t0.year) * 12 + (t1.month - t0.month)
    if months_span <= 24:
        every = next((e for e in (1, 2, 3, 6) if months_span / e < max_ticks), 12)
        ticks = []
        y, m = t0.year, t0.month
        while True:
            t = datetime(y, m, 1, tzinfo=timezone.utc)
            if t > t1:
                break
            if t >= t0 and (m - 1) % every == 0:
                ticks.append(t)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return [
            (t, f"{MONTHS[t.month - 1]} {t.year}" if i == 0 or t.month == 1 else MONTHS[t.month - 1])
            for i, t in enumerate(ticks)
        ]
    years_span = t1.year - t0.year + 1
    every = next((e for e in (1, 2, 5, 10, 20, 50) if years_span / e < max_ticks), 100)
    ticks = [datetime(y, 1, 1, tzinfo=timezone.utc) for y in range(t0.year, t1.year + 1) if y % every == 0]
    return [(t, str(t.year)) for t in ticks if t0 <= t <= t1]


def line_path(points: Iterable[tuple[float, float]]) -> str:
    """An SVG path through the points; ``None`` y values break the line into segments."""
    parts: list[str] = []
    pen_down = False
    for x, y in points:
        if y is None:
            pen_down = False
            continue
        parts.append(f"{'L' if pen_down else 'M'}{num(x)},{num(y)}")
        pen_down = True
    return "".join(parts)


def area_path(xs: Sequence[float], upper: Sequence[float], lower: Sequence[float]) -> str:
    """A closed band between two lines sharing the same x positions."""
    top = [f"{num(x)},{num(y)}" for x, y in zip(xs, upper)]
    bottom = [f"{num(x)},{num(y)}" for x, y in zip(reversed(xs), reversed(lower))]
    return "M" + "L".join(top + bottom) + "Z"


def spread_labels(ys: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    """Move label positions apart (as little as possible) so neighbours are ``min_gap`` apart.

    Order is preserved; positions are kept within ``[lo, hi]`` where the space allows.
    """
    if not ys:
        return []
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [ys[i] for i in order]
    for _ in range(len(placed) * 4):
        moved = False
        for i in range(1, len(placed)):
            gap = placed[i] - placed[i - 1]
            if gap < min_gap - 1e-6:
                push = (min_gap - gap) / 2.0
                placed[i - 1] -= push
                placed[i] += push
                moved = True
        if placed[0] < lo:
            shift = lo - placed[0]
            placed = [p + shift for p in placed]
        if placed[-1] > hi:
            shift = placed[-1] - hi
            placed = [p - shift for p in placed]
        if not moved:
            break
    out = [0.0] * len(ys)
    for rank, i in enumerate(order):
        out[i] = placed[rank]
    return out
