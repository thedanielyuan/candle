"""Number and time formatting for people: ``$47,312``, ``+3.4%``, ``52%``, ``Fri 18 Dec, 01:00 UTC``.

Every function accepts ``None`` or NaN and returns :data:`DASH` for it, so a missing value
can never render as ``nan`` or ``None``.  Rounding is half away from zero (as people expect),
not Python's round-half-to-even, and output never depends on the locale.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Sequence

#: Shown in place of any missing or undefined number.
DASH = "—"
#: Typographic minus sign used for negative numbers.
MINUS = "−"


def is_missing(x: float | int | None) -> bool:
    """True for ``None`` and NaN."""
    return x is None or (isinstance(x, float) and math.isnan(x))


def _fixed(x: float, decimals: int, grouping: bool = True) -> str:
    """``x`` with exactly ``decimals`` decimals, rounded half away from zero, no sign."""
    q = Decimal(1).scaleb(-decimals)
    d = Decimal(repr(abs(float(x)))).quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:,.{decimals}f}" if grouping else f"{d:.{decimals}f}"


def _round_sig(x: float, sig: int) -> tuple[float, int]:
    """``x`` rounded to ``sig`` significant figures, and the decimals that precision needs."""
    if x == 0:
        return 0.0, 0
    exponent = math.floor(math.log10(abs(x)))
    decimals = sig - 1 - exponent
    q = Decimal(1).scaleb(-decimals)
    rounded = float(Decimal(repr(abs(x))).quantize(q, rounding=ROUND_HALF_UP))
    return math.copysign(rounded, x), max(decimals, 0)


def usd(x: float | None, *, sig: int | None = None) -> str:
    """A US-dollar amount: ``$47,312``, ``$999.50``, ``$0.01235``.

    Amounts of $1,000 or more show whole dollars, amounts from $1 show cents, smaller
    amounts four significant figures.  With ``sig`` the amount is first rounded to that
    many significant figures (``usd(47312, sig=3) == "$47,300"``), which is how forecasts
    are quoted: more digits would claim a precision the forecast does not have.
    """
    if is_missing(x):
        return DASH
    x = float(x)
    sign = MINUS if x < 0 else ""
    if sig is not None:
        x, decimals = _round_sig(x, sig)
        if abs(x) >= 1:
            decimals = 0 if abs(x) >= 1000 or decimals == 0 else min(decimals, 2)
        return f"{sign}${_fixed(x, decimals)}"
    ax = abs(x)
    if ax >= 1000 or ax == 0:
        return f"{sign}${_fixed(ax, 0)}"
    if ax >= 1:
        return f"{sign}${_fixed(ax, 2)}"
    rounded, decimals = _round_sig(ax, 4)
    return f"{sign}${_fixed(rounded, decimals)}"


def _decimals_for(step: float) -> int:
    """Fewest decimals (up to 8) that represent multiples of ``step`` exactly."""
    for d in range(9):
        scaled = step * 10**d
        if abs(scaled - round(scaled)) < 1e-6 * max(1.0, scaled):
            return d
    return 8


def usd_axis(ticks: Sequence[float]) -> list[str]:
    """Labels for a USD axis, one style for the whole axis.

    Compact (``$90K``, ``$1.5M``) once the axis reaches $10,000, in full below that, with
    just enough decimals to tell neighbouring ticks apart.
    """
    if not ticks:
        return []
    top = max(abs(t) for t in ticks)
    step = min((abs(b - a) for a, b in zip(ticks, ticks[1:]) if b != a), default=top or 1.0)
    if top >= 10_000:
        unit, suffix = (1e9, "B") if top >= 1e9 else (1e6, "M") if top >= 1e6 else (1e3, "K")
        decimals = _decimals_for(step / unit)
        labels = []
        for t in ticks:
            text = _fixed(t / unit, decimals)
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            labels.append(f"{MINUS if t < 0 else ''}${text}{suffix}")
        return labels
    if step >= 1 and all(float(t).is_integer() for t in ticks):
        decimals = 0
    else:
        decimals = max(2, _decimals_for(step))
    return [f"{MINUS if t < 0 else ''}${_fixed(t, decimals)}" for t in ticks]


def pct(x: float | None, decimals: int = 1) -> str:
    """A share as a percentage: ``0.792 -> "79.2%"``."""
    if is_missing(x):
        return DASH
    text = _fixed(100.0 * x, decimals)
    return f"{MINUS if x < 0 and float(text.replace(',', '')) != 0 else ''}{text}%"


def signed_pct(x: float | None, decimals: int = 1) -> str:
    """A change as a signed percentage: ``+3.4%``, ``−2.1%``; zero after rounding is ``0.0%``."""
    if is_missing(x):
        return DASH
    text = _fixed(100.0 * x, decimals)
    if float(text.replace(",", "")) == 0:
        return f"{text}%"
    return f"{'+' if x > 0 else MINUS}{text}%"


def prob(x: float | None) -> str:
    """A probability as a whole percentage, never claiming certainty it does not have.

    ``0.523 -> "52%"``; values that round to 0% or 100% but are not exactly 0 or 1 show as
    ``<1%`` and ``>99%``.
    """
    if is_missing(x):
        return DASH
    text = _fixed(100.0 * x, 0)
    if text == "0" and x > 0:
        return "<1%"
    if text == "100" and x < 1:
        return ">99%"
    return f"{text}%"


def count(n: int | None) -> str:
    """An integer with thousands separators: ``3,912``."""
    if is_missing(n):
        return DASH
    return f"{int(n):,}"


def number(x: float | None, decimals: int = 2) -> str:
    """A plain number with thousands separators and a typographic minus."""
    if is_missing(x):
        return DASH
    text = _fixed(x, decimals)
    return f"{MINUS if x < 0 and float(text.replace(',', '')) != 0 else ''}{text}"


def p_value(p: float | None) -> str:
    """A p-value for people: ``p = 0.03``, ``p < 0.001``."""
    if is_missing(p):
        return DASH
    if p < 0.001:
        return "p < 0.001"
    return f"p = {_fixed(p, 3 if p < 0.01 else 2)}"


# Fixed English names: strftime's %a/%b follow the process locale and would break determinism.
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _utc(t: datetime) -> datetime:
    return t.astimezone(timezone.utc)


def when(t: datetime) -> str:
    """Day, date and UTC time: ``Fri 18 Dec, 01:00 UTC``."""
    t = _utc(t)
    return f"{day(t)}, {t.hour:02d}:{t.minute:02d} UTC"


def day(t: datetime) -> str:
    """Weekday and date: ``Fri 18 Dec``."""
    t = _utc(t)
    return f"{_WEEKDAYS[t.weekday()]} {t.day} {MONTHS[t.month - 1]}"


def date(t: datetime) -> str:
    """Date with year: ``18 Dec 2026``."""
    t = _utc(t)
    return f"{t.day} {MONTHS[t.month - 1]} {t.year}"


def iso(t: datetime) -> str:
    """Canonical ISO-8601 UTC with a ``Z`` suffix, as used in ``<time datetime>``."""
    return _utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def age(hours: float) -> str:
    """A duration for people: ``12 min``, ``3 h``, ``1 d 2 h``, ``9 d``."""
    if hours < 1:
        return f"{int(round(hours * 60))} min"
    if hours < 24:
        return f"{int(hours)} h"
    days, rest = divmod(int(hours), 24)
    return f"{days} d {rest} h" if days < 7 and rest else f"{days} d"
