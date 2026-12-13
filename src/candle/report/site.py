"""The public page's view model: the Bitcoin price, where it is likely to be, and how far to trust that.

A second, simpler page beside the detailed report, written for anyone in crypto rather than for
analysts.  It is built from the same normalised report data (the output of
:func:`candle.report.schema.normalize`).  What depends on the visitor's clock or on the network (the
live price, how old the forecast is by now) is left to the page script, so the same data always
renders the same bytes.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

from . import fmt
from .charts import VARIANTS, FanChart, build_cone
from .takeaways import beats_always_up, coverage_at
from .view import daily_price, forecast_knots, time_ref

#: Public BTC/USD trade streams, connected concurrently by the visitor's browser.
PRICE_STREAM = "wss://ws-feed.exchange.coinbase.com"
PRICE_STANDBYS = {"Kraken": "wss://ws.kraken.com/v2", "Bitstamp": "wss://ws.bitstamp.net"}
#: Snapshot backups in order of preference when the stream is unavailable.
PRICE_FEEDS: tuple[tuple[str, str], ...] = (
    ("Coinbase", "https://api.exchange.coinbase.com/products/BTC-USD/stats"),
    ("Kraken", "https://api.kraken.com/0/public/Ticker?pair=XBTUSD"),
    ("CoinGecko", "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd&include_24hr_change=true"),
)
#: Days of price history drawn before the forecast.
SITE_HISTORY_DAYS = 90
#: A forecast older than this gets a banner (the visitor's clock decides).
STALE_HOURS = 36
#: Minimum seconds between backup snapshot requests. Stream updates have no polling interval.
POLL_SECONDS = 30
#: Whole-backtest hit rates of the 8-in-10 ranges inside this band read as "8 in 10".
HOLD_BAND = (0.77, 0.83)
#: A recent hit rate of the 8-in-10 ranges below this is called out as a shortfall.
RECENT_WARN = 0.75
#: Chances of ending higher inside this band are "close to a coin flip".
COIN_FLIP_BAND = (0.40, 0.60)
#: The page's sections, in order: (anchor id, tab text).
TABS = (("price", "Price"), ("forecast", "Forecast"), ("track-record", "Track record"), ("about", "About"))

_DAY = timedelta(days=1)
#: The "8 in 10" range is the central 80% interval.
_RANGE = 0.8
_LO, _HI = 0.1, 0.9
_NUMBER_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
#: The chart read-out in the page's words: the most likely price and the 8-in-10 range only.
_HOVER_LABELS = {"median forecast": "most likely", "80% range": "8 in 10 chance"}
_HOVER_DROPPED = {"50% range", "95% range"}


def horizon_label(days: int) -> str:
    """``Tomorrow``, ``In a week``, ``In a month``; any other horizon ``In 14 days``."""
    return {1: "Tomorrow", 7: "In a week", 30: "In a month"}.get(days, f"In {days} days")


def round_usd(x: float) -> str:
    """A forecast price to the nearest $100 (halves up): more digits would claim a precision it lacks."""
    if fmt.is_missing(x):
        return fmt.DASH
    hundreds = (Decimal(repr(float(x))) / 100).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return fmt.usd(float(hundreds) * 100)


def _whole(x: float) -> int:
    """A share as a whole percentage, halves up: ``0.785 -> 79``."""
    return int(Decimal(repr(100.0 * x)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _span(days: int) -> str:
    """``one-day``, ``one-week``, ``one-month``; any other horizon ``14-day``."""
    return {1: "one-day", 7: "one-week", 30: "one-month"}.get(days, f"{days}-day")


def _window(days: int) -> str:
    """A trailing window in words: ``six months`` for 180 days, ``month`` for 30, else ``365 days``."""
    months, rest = divmod(days, 30)
    if rest == 0 and 1 <= months <= len(_NUMBER_WORDS):
        return "month" if months == 1 else f"{_NUMBER_WORDS[months - 1]} months"
    return f"{fmt.count(days)} days"


def _join(items: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------------------
# Price section: the chart
# --------------------------------------------------------------------------------------


def _plain_hover(payload: dict) -> dict:
    for point in payload["points"]:
        point["rows"] = [[row[0], _HOVER_LABELS.get(row[1], row[1]), *row[2:]]
                         for row in point["rows"] if row[1] not in _HOVER_DROPPED]
    return payload


def _chart(data: dict, knots: dict[int, dict[float, float]]) -> dict:
    forecast = data["forecast"]
    origin, p0 = forecast["origin"], forecast["origin_price"]
    cone = build_cone(p0, knots)
    words = daily_price([r["time"] for r in data["history"]] or [origin])
    chart = FanChart([(r["time"], r["close"]) for r in data["history"]], origin, p0, cone, words.point,
                     history_days=SITE_HISTORY_DAYS, money=round_usd)
    parts = ["Chart of the Bitcoin price in US dollars."]
    if chart.history:
        closes = [c for _, c in chart.history]
        parts.append(f"From {fmt.date(chart.history[0][0])} to {fmt.date(chart.history[-1][0])} it moved between "
                     f"{fmt.usd(min(closes))} and {fmt.usd(max(closes))}.")
    if cone:
        end, p = cone.last_day, cone.prices
        projection = [[p[_LO][day], p[0.5][day], p[_HI][day]] for day in cone.days]
        parts.append(f"By {fmt.date(origin + end * _DAY)} it is most likely near {round_usd(p[0.5][end])}, with an "
                     f"8 in 10 chance of being between {round_usd(p[_LO][end])} and {round_usd(p[_HI][end])}.")
        ahead = "day" if end == 1 else f"{end} days"
        key = (f"Line: the price. Shading: where it is likely to be over the next {ahead} "
               "(brighter is more likely).")
    else:
        projection = []
        parts.append("There is no forecast to draw.")
        key = "Line: the price. There is no forecast to draw."
    label = " ".join(parts)
    return {
        "id": "fan",
        "label": label,
        "key": key,
        "projection": projection,
        "drawings": [chart.svg(lay, label, css) for css, lay in VARIANTS],
        "hover": _plain_hover(chart.hover()),
    }


# --------------------------------------------------------------------------------------
# Forecast section: one card per horizon
# --------------------------------------------------------------------------------------


def _outlook(prob_up: float | None, start: str) -> tuple[str | None, str, str | None]:
    """Name the lean before rounding and quote the odds on the same side of the starting price."""
    if prob_up is None:
        return None, "Direction unavailable", None
    if prob_up == 0.5:
        return "flat", "Even odds", f"50% chance of closing above {start}"
    lo, hi = COIN_FLIP_BAND
    if prob_up > 0.5:
        direction, side = "up", "above"
        label = "Slight upward lean" if prob_up <= hi else "Upward lean"
        chance = prob_up
    else:
        # ForecastSet.prob_up is P(return > 0), so its complement includes an unchanged close.
        direction, side = "down", "at or below"
        label = "Slight downward lean" if prob_up >= lo else "Downward lean"
        chance = 1 - prob_up
    odds = fmt.prob(chance)
    if odds == "50%":
        odds = "Just over 50%"
    return direction, label, f"{odds} chance of closing {side} {start}"


def _cards(forecast: dict, knots: dict[int, dict[float, float]]) -> list[dict]:
    p0 = forecast["origin_price"]
    prices = {d: {lv: p0 * math.exp(q) for lv, q in k.items()} for d, k in knots.items()}
    # One scale for every card, so the ranges visibly widen with time.
    lo = min([p[0.025] for p in prices.values()] + [p0])
    hi = max([p[0.975] for p in prices.values()] + [p0])
    pad = 0.04 * (hi - lo) if hi > lo else max(abs(p0) * 0.05, 1.0)
    lo, hi = lo - pad, hi + pad

    def at(x: float) -> float:
        return round(100.0 * (x - lo) / (hi - lo), 2)

    cards = []
    start = fmt.usd(p0)
    for h in sorted(forecast["horizons"], key=lambda r: r["days"]):
        days = h["days"]
        available = days in prices
        direction, outlook, odds = _outlook(h["prob_up"], start) if available else (None, "No forecast", None)
        card = {"days": days, "name": horizon_label(days), "date": time_ref(forecast["origin"] + days * _DAY, "day"),
                "direction": direction, "outlook": outlook, "odds_text": odds,
                "available": available, "note": h["note"], "start": start}
        if available:
            p = prices[days]
            low, high = round_usd(p[_LO]), round_usd(p[_HI])
            card.update(
                low=low, median=round_usd(p[0.5]), high=high,
                range=f"{low} – {high}",
                prob_up=None if h["prob_up"] is None else fmt.prob(h["prob_up"]),
                bar={"lo95": at(p[0.025]), "w95": round(at(p[0.975]) - at(p[0.025]), 2),
                     "lo80": at(p[_LO]), "w80": round(at(p[_HI]) - at(p[_LO]), 2),
                     "start": at(p0), "median": at(p[0.5])},
            )
        cards.append(card)
    return cards


def _direction_note(forecast: dict, knots: dict[int, dict[float, float]]) -> str:
    chances = [h["prob_up"] for h in forecast["horizons"] if h["days"] in knots and h["prob_up"] is not None]
    lo, hi = COIN_FLIP_BAND
    if chances and all(lo <= c <= hi for c in chances):
        return "The chance of ending higher is close to a coin flip: nobody can reliably call Bitcoin's direction."
    return "Read the chance of ending higher with care: nobody can reliably call Bitcoin's direction."


# --------------------------------------------------------------------------------------
# Track record section
# --------------------------------------------------------------------------------------


def _held(backtest: dict, horizons: list[dict]) -> dict | None:
    """How often the 8-in-10 ranges held over the whole backtest."""
    covered = [(h["days"], coverage_at(h, _RANGE)) for h in horizons]
    covered = [(d, c) for d, c in covered if c is not None]
    if not covered:
        return None
    n_days = (backtest["end"] - backtest["start"]).days + 1
    over = f"Over about {fmt.count(round(n_days, -2))} days" if n_days >= 1000 else f"Over {fmt.count(n_days)} days"
    whole = [_whole(c) for _, c in covered]
    lo, hi = min(whole), max(whole)
    if all(HOLD_BAND[0] <= c <= HOLD_BAND[1] for _, c in covered):
        held = f"{lo}–{hi}%" if lo != hi else f"{lo}%"
        return {"big": "8 in 10", "label": "ranges held, as promised",
                "text": f"{over}, the 8-in-10 ranges held {held} of the time."}
    each = _join([f"{_span(d)} ranges held {w}%" for (d, _), w in zip(covered, whole)])
    return {"big": f"{lo}%–{hi}%" if lo != hi else f"{lo}%", "label": "how often the 8-in-10 ranges held",
            "text": f"{over}, {each} of the time. The promise is 8 in 10."}


def _recent(backtest: dict, horizons: list[dict]) -> dict | None:
    """The weakest latest trailing-window hit rate of the 8-in-10 ranges, across horizons."""
    if abs(backtest["rolling_nominal"] - _RANGE) > 1e-9:
        return None
    latest = []
    for h in horizons:
        values = [r["observed"] for r in h["rolling_coverage"] if r["observed"] is not None]
        if values:
            latest.append((h["days"], values[-1]))
    if not latest:
        return None
    days, worst = min(latest, key=lambda r: r[1])
    window = _window(backtest["rolling_window_days"])
    tile = {"big": f"{_whole(worst)}%", "label": f"{_span(days)} ranges held in the last {window}"}
    if worst < RECENT_WARN:
        others = [f"{_span(d)} ranges held {_whole(v)}%" for d, v in latest if d != days]
        tile["text"] = ("Short of 80%: prices swung harder than expected."
                        + (f" Over the same {window}, {_join(others)}." if others else ""))
    else:
        tile["text"] = "The lowest recent figure, and no big shortfall: the ranges held about as usual lately."
    return tile


def _direction(horizons: list[dict]) -> dict | None:
    """The shortest horizon's direction calls next to always guessing "up"."""
    if not horizons or horizons[0]["direction"]["hit_rate"] is None:
        return None
    h = horizons[0]
    d = h["direction"]
    up = d["always_up_hit_rate"]
    if beats_always_up(d):
        text = f'Always guessing "up" scored {fmt.prob(up)}; candle did better, by more than luck would explain.'
    elif up is not None:
        text = f'Always guessing "up" scored {fmt.prob(up)}. Trust the range, not the arrow.'
    else:
        text = "Trust the range, not the arrow."
    label = "right on tomorrow's direction" if h["days"] == 1 else f"right on the {_span(h['days'])} direction"
    return {"big": fmt.prob(d["hit_rate"]), "label": label, "text": text}


def _live_line(rows: list[dict], generated: datetime) -> str:
    """The live record in one line: forecasts issued, then how their ranges did or when the first is due."""
    if not rows:
        return "None yet. It starts with the first forecast."
    issued = sorted({r["issued_at"] for r in rows})
    head = f"{fmt.count(len(issued))} forecast{'s' if len(issued) != 1 else ''} since {fmt.date(issued[0])}."
    matured = [r for r in rows if r["realized"] is not None]
    if not matured:
        due = min(r["origin"] + r["days"] * _DAY for r in rows)
        if due > generated:
            return f"{head} The first one is due {fmt.when(due)}."
        return f"{head} The first one is waiting for its closing price."
    inside = sum(1 for r in matured if r["lo_80"] <= r["realized"] <= r["hi_80"])
    text = (f"{head} {fmt.count(inside)} of {fmt.count(len(matured))} checked ranges held "
            f"({fmt.pct(inside / len(matured), 0)}).")
    return text + (" Too few to judge yet." if len(matured) < 30 else "")


def _track(data: dict) -> dict:
    backtest = data["backtest"]
    live = _live_line(data["live"], data["generated_at"])
    if backtest is None:
        return {"tested": False, "since": "", "stats": [], "live": live}
    horizons = sorted(backtest["horizons"], key=lambda h: h["days"])
    stats = [s for s in (_held(backtest, horizons), _recent(backtest, horizons), _direction(horizons)) if s]
    return {"tested": True, "since": str(backtest["start"].year), "stats": stats, "live": live}


# --------------------------------------------------------------------------------------
# The whole page
# --------------------------------------------------------------------------------------


def build_site_view(data: dict) -> dict:
    """The public page's view model, from normalised report data."""
    forecast, spot = data["forecast"], data["spot"]
    knots = forecast_knots(forecast)
    names = [name for name, _ in PRICE_FEEDS]
    return {
        "title": "Bitcoin price and forecast · candle",
        "description": ("The Bitcoin price, and where it is likely to be tomorrow, in a week and in a month, "
                        "with an honest track record. Not financial advice."),
        "notice": data["notice"],
        "tabs": TABS,
        "price": {
            "text": fmt.usd(spot["price"]),
            "time": time_ref(spot["time"]),
            "source": spot["source"],
            "origin": time_ref(forecast["origin"]),
            "origin_price": fmt.usd(forecast["origin_price"]),
        },
        "chart": _chart(data, knots),
        "cards": _cards(forecast, knots),
        "direction_note": _direction_note(forecast, knots),
        "track": _track(data),
        "about": {"feeds": _join(names),
                  "forecast_time": time_ref(forecast["origin"])},
        "config": {
            "origin": fmt.iso(forecast["origin"]),
            "originPrice": forecast["origin_price"],
            "spotPrice": spot["price"],
            "spotTime": fmt.iso(spot["time"]),
            "staleHours": STALE_HOURS,
            "stream": PRICE_STREAM,
            "standbys": PRICE_STANDBYS.copy(),
            "pollSeconds": POLL_SECONDS,
            "feeds": [list(feed) for feed in PRICE_FEEDS],
        },
    }


__all__ = ["PRICE_FEEDS", "PRICE_STREAM", "PRICE_STANDBYS", "TABS", "build_site_view", "horizon_label", "round_usd"]
