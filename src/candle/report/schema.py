"""The report's input: one JSON-serialisable mapping, documented field by field.

The pipeline fills a :class:`ReportData` (a plain ``dict`` of dicts, lists, numbers, strings
and ``None``) and hands it to :func:`candle.report.render_report`.  Field reference, with
units (every ``time`` is an ISO-8601 string in UTC, ``"2026-12-11T00:00:00Z"`` or
``"...+00:00"``; every price is in US dollars; ``?`` marks a value that may be ``None`` --
NaN is accepted there too and means the same; keys marked *optional* may be left out)::

    schema_version        int     must equal SCHEMA_VERSION
    generated_at          time    when this report's data was assembled; ages are measured
                                  from here, never from the viewer's clock
    tool_version          str     candle version that produced the forecast
    notice                str?    optional; shown in a banner at the top (e.g. "sample data")

    spot                          the latest observed price (the headline number)
      price               USD     > 0
      time                time    when that price was observed
      source              str     where it came from, e.g. "Binance BTCUSDT, last hourly close"

    forecast                      today's forecast of the final model
      origin              time    close time of the last daily bar = where the forecast starts
      origin_price        USD     close at ``origin``; "higher" means higher than this
      model               str     name of the final model, e.g. "ensemble"
      levels              [float] quantile levels, strictly increasing in (0, 1); must include
                                  REQUIRED_LEVELS (the full core.QUANTILE_LEVELS grid is fine)
      horizons            [obj]   one per horizon, unique ``days``
        days              int     horizon in days (1, 7, 30); target time = origin + days
        log_return_quantiles [float]?  quantiles of ln(price[origin+days] / origin_price),
                                  aligned with ``levels``, finite and non-decreasing;
                                  None when the model has no forecast for this horizon
        prob_up           prob?   P(price at target > origin_price), e.g. ForecastSet.prob_up
        note              str?    optional; why the forecast is missing, if it is

    history               [obj]   the price once a day at the forecast origin's time of day: the
                                  closes of daily bars ending at that hour (00:00 UTC for a
                                  midnight origin; the live forecast's hour otherwise), strictly
                                  increasing in time, none after forecast.origin; supply at least
                                  180 days (more is trimmed).  The page labels them by the hour of
                                  their timestamps
      time                time    bar close time
      close               USD     > 0

    backtest              obj?    optional; the walk-forward evaluation
      model               str     the final model's name in the leaderboards
      benchmark           str     the naive benchmark skill is measured against, e.g. "rw_ewma"
      second_benchmark    str?    optional; a second naive benchmark skill is also measured
                                  against, e.g. "rw_hist" (must differ from ``benchmark``); the
                                  ``second_*`` fields below need it
      start, end          time    first and last scored forecast origin
      rolling_window_days int     window of ``rolling_coverage``
      rolling_nominal     prob    nominal coverage of the interval in ``rolling_coverage`` (0.8)
      horizons            [obj]   one per horizon, unique ``days``
        days              int
        n                 int     number of scored (matured) forecasts of the final model
        coverage          [obj]   central-interval coverage of the final model
          nominal         prob    e.g. 0.5, 0.8, 0.9, 0.95
          observed        prob?   share of outcomes inside that interval
        reliability       [obj]   the final model's reliability curve
          level           prob    quantile level tau
          observed        prob?   share of outcomes at or below the tau-quantile
        direction                 direction calls of the final model; a call is "up" when
                                  prob_up > 0.5, a hit when the realized return has that sign
          hit_rate        prob?   share of hits
          ci_low, ci_high prob?   95% interval for hit_rate; must allow for overlapping
                                  multi-day outcomes (block bootstrap or similar)
          p_value         prob?   test of hit_rate against 50% (a coin flip)
          always_up_hit_rate prob? share of outcomes that were up (hit rate of always "up")
          p_value_vs_always_up prob? test of hit_rate against always_up_hit_rate
        accuracy                  log-return units (0.0152 = 1.52%)
          crps            float?  mean CRPS of the final model, >= 0
          benchmark_crps  float?  mean CRPS of ``benchmark`` on the same origins, >= 0
          crps_skill      float?  1 - crps / benchmark_crps (0.008 = 0.8% better)
          crps_skill_p_value prob? Diebold-Mariano test of the CRPS difference
          second_benchmark_crps float? optional; mean CRPS of ``second_benchmark`` on the same
                                  origins, >= 0
          second_crps_skill float? optional; 1 - crps / second_benchmark_crps
          second_crps_skill_p_value prob? optional; Diebold-Mariano test of that difference
          median_mae      float?  mean |outcome - median forecast|, >= 0
          no_change_mae   float?  mean |outcome| (error of forecasting no change), >= 0
          median_mae_p_value prob? optional; Diebold-Mariano test of |outcome - median| against
                                  |outcome| on the origins of the two misses above; the median is
                                  called more (or less) accurate than no change only below 0.05
        leaderboard       [obj]   every scored model at this horizon
          model           str
          role            str     one of ROLES: "final" (at most one per horizon: the forecast
                                  shown at the top), "ensemble" (an intermediate ensemble),
                                  "member" (feeds the ensemble), "challenger" (scored and
                                  shown, never in the ensemble) or "benchmark" (naive)
          n               int?    scored forecasts
          crps            float?  mean CRPS (log-return units), >= 0
          crps_skill      float?  against backtest.benchmark
          coverage_80     prob?   share of outcomes inside the central 80% interval
          hit_rate        prob?   direction hit rate
          p_value         prob?   Diebold-Mariano test of CRPS against backtest.benchmark
          second_crps_skill float? optional; against backtest.second_benchmark
          second_p_value  prob?   optional; Diebold-Mariano test against backtest.second_benchmark
        rolling_coverage  [obj]   trailing-window coverage, strictly increasing in time
          time            time    end of the window
          observed        prob?
      recent              [obj]   the most recent ~120 matured one-day forecasts of the final
                                  model, strictly increasing in target_time (only the newest
                                  120 are drawn)
        target_time       time    when the forecast matured (origin + 1 day)
        lo_80, median, hi_80  USD central 80% interval and median, lo_80 <= median <= hi_80
        realized          USD     the close at target_time

    drivers               obj?    optional; what is behind today's forecast
      volatility          obj?
        daily             float?  forecast daily volatility (0.028 = 2.8% per day), >= 0
        percentile        prob?   share of history with lower volatility
        history_start     time?   start of the history the percentile is taken over
      members             [obj]   one per horizon, unique ``days``
        days              int
        members           [obj]   today's forecast of every other model worth showing, log
                                  returns (the final forecast's own row comes from
                                  ``forecast``, so it is not listed here)
          model           str
          role            str     one of ROLES except "final"
          weight          prob?   ensemble weight at this horizon; only a "member" has one
          median, lo_80, hi_80  float?  median and central 80% interval of the log return
      indicators          [obj]
        name              str     e.g. "Momentum, 30 days"
        value             float?  in the unit given by ``kind``
        kind              str     "percent" (0.12 -> 12.0%), "signed_percent" (+12.0%),
                                  "usd", or "number"
        percentile        prob?   share of the indicator's own history below ``value``
        since             time?   optional; start of that history
        meaning           str     one line in plain words

    live                  [obj]   optional; forecasts previously issued by this tool (all count
                                  in the summary; the table lists the newest 90)
      issued_at           time    when it was issued
      origin              time    where it started (target time = origin + days)
      days                int
      origin_price        USD
      median, lo_80, hi_80 USD    lo_80 <= median <= hi_80
      prob_up             prob?
      realized            USD?    close at the target time; None until it has matured

    sources               [obj]   optional; freshness of every input source
      name                str
      last_time           time?   newest data point; None when the source has no data
      max_age_hours       float   older than this (at generated_at) counts as stale, > 0
      required            bool    True when the forecast cannot be trusted without it
      note                str?    optional; e.g. the last fetch error

:func:`validate_report_data` checks all of this and raises :class:`ReportDataError` naming
the offending field (``forecast.horizons[1].prob_up``).  The TypedDicts below say the same
in Python types; the comment block above is the reference.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Literal, NotRequired, TypedDict

#: Version of this schema; bump on any incompatible change.
SCHEMA_VERSION = 1

#: Quantile levels the report needs: the median and the 50%, 80% and 95% central intervals.
REQUIRED_LEVELS: tuple[float, ...] = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)

#: How an indicator's ``value`` is formatted.
INDICATOR_KINDS: tuple[str, ...] = ("percent", "signed_percent", "usd", "number")

#: The part a model plays, in display order: the forecast shown at the top, intermediate
#: ensembles, ensemble members, challengers (scored but never in the ensemble), benchmarks.
ROLES: tuple[str, ...] = ("final", "ensemble", "member", "challenger", "benchmark")
Role = Literal["final", "ensemble", "member", "challenger", "benchmark"]

_LEVEL_TOL = 1e-9


# --------------------------------------------------------------------------------------
# The schema as Python types (documentation; validation is done by hand below)
# --------------------------------------------------------------------------------------


class Spot(TypedDict):
    price: float
    time: str
    source: str


class HorizonForecast(TypedDict):
    days: int
    log_return_quantiles: list[float] | None
    prob_up: float | None
    note: NotRequired[str | None]


class Forecast(TypedDict):
    origin: str
    origin_price: float
    model: str
    levels: list[float]
    horizons: list[HorizonForecast]


class HistoryPoint(TypedDict):
    time: str
    close: float


class CoveragePoint(TypedDict):
    nominal: float
    observed: float | None


class ReliabilityPoint(TypedDict):
    level: float
    observed: float | None


class Direction(TypedDict):
    hit_rate: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    always_up_hit_rate: float | None
    p_value_vs_always_up: float | None


class Accuracy(TypedDict):
    crps: float | None
    benchmark_crps: float | None
    crps_skill: float | None
    crps_skill_p_value: float | None
    second_benchmark_crps: NotRequired[float | None]
    second_crps_skill: NotRequired[float | None]
    second_crps_skill_p_value: NotRequired[float | None]
    median_mae: float | None
    no_change_mae: float | None
    median_mae_p_value: NotRequired[float | None]


class LeaderboardRow(TypedDict):
    model: str
    role: Role
    n: int | None
    crps: float | None
    crps_skill: float | None
    coverage_80: float | None
    hit_rate: float | None
    p_value: float | None
    second_crps_skill: NotRequired[float | None]
    second_p_value: NotRequired[float | None]


class RollingPoint(TypedDict):
    time: str
    observed: float | None


class BacktestHorizon(TypedDict):
    days: int
    n: int
    coverage: list[CoveragePoint]
    reliability: list[ReliabilityPoint]
    direction: Direction
    accuracy: Accuracy
    leaderboard: list[LeaderboardRow]
    rolling_coverage: list[RollingPoint]


class RecentForecast(TypedDict):
    target_time: str
    lo_80: float
    median: float
    hi_80: float
    realized: float


class Backtest(TypedDict):
    model: str
    benchmark: str
    second_benchmark: NotRequired[str | None]
    start: str
    end: str
    rolling_window_days: int
    rolling_nominal: float
    horizons: list[BacktestHorizon]
    recent: list[RecentForecast]


class Volatility(TypedDict):
    daily: float | None
    percentile: float | None
    history_start: str | None


class MemberForecast(TypedDict):
    model: str
    role: Role  # never "final"
    weight: float | None
    median: float | None
    lo_80: float | None
    hi_80: float | None


class MemberHorizon(TypedDict):
    days: int
    members: list[MemberForecast]


class Indicator(TypedDict):
    name: str
    value: float | None
    kind: Literal["percent", "signed_percent", "usd", "number"]
    percentile: float | None
    since: NotRequired[str | None]
    meaning: str


class Drivers(TypedDict):
    volatility: Volatility | None
    members: list[MemberHorizon]
    indicators: list[Indicator]


class LiveForecast(TypedDict):
    issued_at: str
    origin: str
    days: int
    origin_price: float
    median: float
    lo_80: float
    hi_80: float
    prob_up: float | None
    realized: float | None


class Source(TypedDict):
    name: str
    last_time: str | None
    max_age_hours: float
    required: bool
    note: NotRequired[str | None]


class ReportData(TypedDict):
    schema_version: int
    generated_at: str
    tool_version: str
    notice: NotRequired[str | None]
    spot: Spot
    forecast: Forecast
    history: list[HistoryPoint]
    backtest: NotRequired[Backtest | None]
    drivers: NotRequired[Drivers | None]
    live: NotRequired[list[LiveForecast]]
    sources: NotRequired[list[Source]]


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


class ReportDataError(ValueError):
    """The report input violates the schema.  ``field`` is the dotted path of the bad value."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        super().__init__(f"{field}: {message}")


def _key(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _obj(value: Any, path: str, required: Sequence[str], optional: Sequence[str] = ()) -> Mapping:
    if not isinstance(value, Mapping):
        raise ReportDataError(path or "(root)", f"expected an object, got {type(value).__name__}")
    allowed = (*required, *optional)
    for key in value:
        if key not in allowed:
            raise ReportDataError(_key(path, str(key)), f"unknown key; allowed keys are {', '.join(allowed)}")
    for key in required:
        if key not in value:
            raise ReportDataError(_key(path, key), "required key is missing")
    return value


def _list(value: Any, path: str) -> Sequence:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ReportDataError(path, f"expected a list, got {type(value).__name__}")
    return value


def _number(
    value: Any,
    path: str,
    *,
    nullable: bool = False,
    gt: float | None = None,
    ge: float | None = None,
    le: float | None = None,
) -> float | None:
    """A finite real number (bools are not numbers); NaN counts as missing when nullable."""
    if value is None:
        if nullable:
            return None
        raise ReportDataError(path, "a number is required, got null")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ReportDataError(path, f"expected a number, got {type(value).__name__} {value!r}")
    x = float(value)
    if math.isnan(x):
        if nullable:
            return None
        raise ReportDataError(path, "must be a finite number, got NaN")
    if math.isinf(x):
        raise ReportDataError(path, f"must be a finite number, got {x}")
    if gt is not None and not x > gt:
        raise ReportDataError(path, f"must be > {gt:g}, got {x:g}")
    if ge is not None and not x >= ge:
        raise ReportDataError(path, f"must be >= {ge:g}, got {x:g}")
    if le is not None and not x <= le:
        raise ReportDataError(path, f"must be <= {le:g}, got {x:g}")
    return x


def _prob(value: Any, path: str, *, nullable: bool = True) -> float | None:
    x = _number(value, path, nullable=nullable)
    if x is not None and not 0.0 <= x <= 1.0:
        raise ReportDataError(path, f"must be a probability in [0, 1], got {x:g}")
    return x


def _price(value: Any, path: str, *, nullable: bool = False) -> float | None:
    return _number(value, path, nullable=nullable, gt=0.0)


def _integer(value: Any, path: str, *, ge: int | None = None, nullable: bool = False) -> int | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ReportDataError(path, f"expected an integer, got {type(value).__name__} {value!r}")
    n = int(value)
    if ge is not None and n < ge:
        raise ReportDataError(path, f"must be >= {ge}, got {n}")
    return n


def _string(value: Any, path: str, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str):
        raise ReportDataError(path, f"expected a string, got {type(value).__name__}")
    if not value.strip():
        raise ReportDataError(path, "must be a non-empty string")
    return value


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ReportDataError(path, f"expected a boolean (true/false), got {type(value).__name__}")
    return value


def parse_time(value: Any, path: str = "time") -> datetime:
    """Parse an ISO-8601 UTC timestamp; raises :class:`ReportDataError` naming ``path``."""
    if not isinstance(value, str):
        raise ReportDataError(path, f"expected an ISO-8601 UTC timestamp string, got {type(value).__name__}")
    try:
        t = datetime.fromisoformat(value)
    except ValueError:
        raise ReportDataError(path, f"not an ISO-8601 timestamp: {value!r}") from None
    if t.tzinfo is None:
        raise ReportDataError(path, f"must include a UTC offset (Z or +00:00): {value!r}")
    if t.utcoffset() != timedelta(0):
        raise ReportDataError(path, f"must be in UTC (Z or +00:00), got offset {t.utcoffset()}: {value!r}")
    return t


def _time(value: Any, path: str, *, nullable: bool = False) -> datetime | None:
    if value is None and nullable:
        return None
    return parse_time(value, path)


def _increasing(times: list[datetime], path: str, key: str) -> None:
    for i in range(1, len(times)):
        if not times[i] > times[i - 1]:
            raise ReportDataError(f"{path}[{i}].{key}", "times must be strictly increasing")


def _unique_days(rows: list[dict], path: str) -> None:
    seen: set[int] = set()
    for i, row in enumerate(rows):
        if row["days"] in seen:
            raise ReportDataError(f"{path}[{i}].days", f"duplicate horizon {row['days']}")
        seen.add(row["days"])


def _ordered_interval(lo: float | None, mid: float | None, hi: float | None, path: str) -> None:
    if lo is not None and mid is not None and hi is not None and not lo <= mid <= hi:
        raise ReportDataError(path, f"need lo_80 <= median <= hi_80, got {lo:g}, {mid:g}, {hi:g}")


# ---- sections ------------------------------------------------------------------------


def _spot(value: Any, path: str) -> dict:
    v = _obj(value, path, ("price", "time", "source"))
    return {
        "price": _price(v["price"], f"{path}.price"),
        "time": _time(v["time"], f"{path}.time"),
        "source": _string(v["source"], f"{path}.source"),
    }


def _levels(value: Any, path: str) -> list[float]:
    levels = [_number(x, f"{path}[{i}]", gt=0.0) for i, x in enumerate(_list(value, path))]
    for i, x in enumerate(levels):
        if not x < 1.0:
            raise ReportDataError(f"{path}[{i}]", f"quantile levels must be < 1, got {x:g}")
        if i and not x > levels[i - 1]:
            raise ReportDataError(f"{path}[{i}]", "quantile levels must be strictly increasing")
    missing = [lv for lv in REQUIRED_LEVELS if not any(abs(lv - x) < _LEVEL_TOL for x in levels)]
    if missing:
        raise ReportDataError(
            path,
            f"must include the levels {', '.join(f'{lv:g}' for lv in REQUIRED_LEVELS)}; "
            f"missing {', '.join(f'{lv:g}' for lv in missing)}",
        )
    return levels


def _horizon_forecast(value: Any, path: str, n_levels: int) -> dict:
    v = _obj(value, path, ("days", "log_return_quantiles", "prob_up"), ("note",))
    q = v["log_return_quantiles"]
    if q is not None:
        q = _list(q, f"{path}.log_return_quantiles")
        if len(q) != n_levels:
            raise ReportDataError(
                f"{path}.log_return_quantiles", f"length {len(q)} does not match forecast.levels (length {n_levels})"
            )
        q = [_number(x, f"{path}.log_return_quantiles[{i}]") for i, x in enumerate(q)]
        if any(b < a - 1e-12 for a, b in zip(q, q[1:])):
            raise ReportDataError(f"{path}.log_return_quantiles", "quantiles must be non-decreasing")
    return {
        "days": _integer(v["days"], f"{path}.days", ge=1),
        "log_return_quantiles": q,
        "prob_up": _prob(v["prob_up"], f"{path}.prob_up"),
        "note": _string(v.get("note"), f"{path}.note", nullable=True),
    }


def _forecast(value: Any, path: str) -> dict:
    v = _obj(value, path, ("origin", "origin_price", "model", "levels", "horizons"))
    levels = _levels(v["levels"], f"{path}.levels")
    rows = _list(v["horizons"], f"{path}.horizons")
    if not rows:
        raise ReportDataError(f"{path}.horizons", "needs at least one horizon")
    horizons = [_horizon_forecast(h, f"{path}.horizons[{i}]", len(levels)) for i, h in enumerate(rows)]
    _unique_days(horizons, f"{path}.horizons")
    return {
        "origin": _time(v["origin"], f"{path}.origin"),
        "origin_price": _price(v["origin_price"], f"{path}.origin_price"),
        "model": _string(v["model"], f"{path}.model"),
        "levels": levels,
        "horizons": horizons,
    }


def _history(value: Any, path: str, origin: datetime) -> list[dict]:
    rows = []
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(row, p, ("time", "close"))
        rows.append({"time": _time(v["time"], f"{p}.time"), "close": _price(v["close"], f"{p}.close")})
    _increasing([r["time"] for r in rows], path, "time")
    for i, r in enumerate(rows):
        if r["time"] > origin:
            raise ReportDataError(f"{path}[{i}].time", "history must not extend after the forecast origin")
    return rows


def _direction(value: Any, path: str) -> dict:
    keys = ("hit_rate", "ci_low", "ci_high", "p_value", "always_up_hit_rate", "p_value_vs_always_up")
    v = _obj(value, path, keys)
    out = {k: _prob(v[k], f"{path}.{k}") for k in keys}
    lo, hi = out["ci_low"], out["ci_high"]
    if lo is not None and hi is not None and lo > hi:
        raise ReportDataError(f"{path}.ci_low", f"ci_low {lo:g} is above ci_high {hi:g}")
    return out


def _accuracy(value: Any, path: str) -> dict:
    keys = ("crps", "benchmark_crps", "crps_skill", "crps_skill_p_value", "median_mae", "no_change_mae")
    optional = ("second_benchmark_crps", "second_crps_skill", "second_crps_skill_p_value", "median_mae_p_value")
    v = _obj(value, path, keys, optional)
    out = {
        k: _number(v.get(k), f"{path}.{k}", nullable=True, ge=0.0)
        for k in ("crps", "benchmark_crps", "second_benchmark_crps", "median_mae", "no_change_mae")
    }
    for k in ("crps_skill", "second_crps_skill"):
        out[k] = _number(v.get(k), f"{path}.{k}", nullable=True)
    for k in ("crps_skill_p_value", "second_crps_skill_p_value", "median_mae_p_value"):
        out[k] = _prob(v.get(k), f"{path}.{k}")
    return out


def _role(value: Any, path: str) -> str:
    if value not in ROLES:
        raise ReportDataError(path, f"must be one of {', '.join(ROLES)}; got {value!r}")
    return value


def _leaderboard(value: Any, path: str) -> list[dict]:
    rows = []
    final_seen = False
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(
            row, p, ("model", "role", "n", "crps", "crps_skill", "coverage_80", "hit_rate", "p_value"),
            ("second_crps_skill", "second_p_value"),
        )
        role = _role(v["role"], f"{p}.role")
        if role == "final":
            if final_seen:
                raise ReportDataError(f"{p}.role", "only one model per horizon can be the final model")
            final_seen = True
        rows.append(
            {
                "model": _string(v["model"], f"{p}.model"),
                "role": role,
                "n": _integer(v["n"], f"{p}.n", ge=0, nullable=True),
                "crps": _number(v["crps"], f"{p}.crps", nullable=True, ge=0.0),
                "crps_skill": _number(v["crps_skill"], f"{p}.crps_skill", nullable=True),
                "coverage_80": _prob(v["coverage_80"], f"{p}.coverage_80"),
                "hit_rate": _prob(v["hit_rate"], f"{p}.hit_rate"),
                "p_value": _prob(v["p_value"], f"{p}.p_value"),
                "second_crps_skill": _number(v.get("second_crps_skill"), f"{p}.second_crps_skill", nullable=True),
                "second_p_value": _prob(v.get("second_p_value"), f"{p}.second_p_value"),
            }
        )
    return rows


def _points(value: Any, path: str, x_key: str) -> list[dict]:
    rows = []
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(row, p, (x_key, "observed"))
        rows.append({x_key: _prob(v[x_key], f"{p}.{x_key}", nullable=False), "observed": _prob(v["observed"], f"{p}.observed")})
    return rows


def _rolling(value: Any, path: str) -> list[dict]:
    rows = []
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(row, p, ("time", "observed"))
        rows.append({"time": _time(v["time"], f"{p}.time"), "observed": _prob(v["observed"], f"{p}.observed")})
    _increasing([r["time"] for r in rows], path, "time")
    return rows


def _backtest_horizon(value: Any, path: str) -> dict:
    v = _obj(
        value,
        path,
        ("days", "n", "coverage", "reliability", "direction", "accuracy", "leaderboard", "rolling_coverage"),
    )
    return {
        "days": _integer(v["days"], f"{path}.days", ge=1),
        "n": _integer(v["n"], f"{path}.n", ge=0),
        "coverage": _points(v["coverage"], f"{path}.coverage", "nominal"),
        "reliability": _points(v["reliability"], f"{path}.reliability", "level"),
        "direction": _direction(v["direction"], f"{path}.direction"),
        "accuracy": _accuracy(v["accuracy"], f"{path}.accuracy"),
        "leaderboard": _leaderboard(v["leaderboard"], f"{path}.leaderboard"),
        "rolling_coverage": _rolling(v["rolling_coverage"], f"{path}.rolling_coverage"),
    }


def _recent(value: Any, path: str) -> list[dict]:
    rows = []
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(row, p, ("target_time", "lo_80", "median", "hi_80", "realized"))
        r = {
            "target_time": _time(v["target_time"], f"{p}.target_time"),
            **{k: _price(v[k], f"{p}.{k}") for k in ("lo_80", "median", "hi_80", "realized")},
        }
        _ordered_interval(r["lo_80"], r["median"], r["hi_80"], p)
        rows.append(r)
    _increasing([r["target_time"] for r in rows], path, "target_time")
    return rows


def _backtest(value: Any, path: str) -> dict | None:
    if value is None:
        return None
    v = _obj(
        value,
        path,
        ("model", "benchmark", "start", "end", "rolling_window_days", "rolling_nominal", "horizons", "recent"),
        ("second_benchmark",),
    )
    horizons = [_backtest_horizon(h, f"{path}.horizons[{i}]") for i, h in enumerate(_list(v["horizons"], f"{path}.horizons"))]
    _unique_days(horizons, f"{path}.horizons")
    nominal = _prob(v["rolling_nominal"], f"{path}.rolling_nominal", nullable=False)
    if not 0.0 < nominal < 1.0:
        raise ReportDataError(f"{path}.rolling_nominal", f"must be strictly between 0 and 1, got {nominal:g}")
    out = {
        "model": _string(v["model"], f"{path}.model"),
        "benchmark": _string(v["benchmark"], f"{path}.benchmark"),
        "second_benchmark": _string(v.get("second_benchmark"), f"{path}.second_benchmark", nullable=True),
        "start": _time(v["start"], f"{path}.start"),
        "end": _time(v["end"], f"{path}.end"),
        "rolling_window_days": _integer(v["rolling_window_days"], f"{path}.rolling_window_days", ge=1),
        "rolling_nominal": nominal,
        "horizons": horizons,
        "recent": _recent(v["recent"], f"{path}.recent"),
    }
    if out["end"] < out["start"]:
        raise ReportDataError(f"{path}.end", "end is before start")
    _check_second_benchmark(out, path)
    return out


def _check_second_benchmark(bt: dict, path: str) -> None:
    """Skills against a second benchmark need its name, and it must not be the first one."""
    second = bt["second_benchmark"]
    if second is not None:
        if second == bt["benchmark"]:
            raise ReportDataError(f"{path}.second_benchmark", f"must differ from backtest.benchmark ({second!r})")
        return
    for i, h in enumerate(bt["horizons"]):
        p = f"{path}.horizons[{i}]"
        for k in ("second_benchmark_crps", "second_crps_skill", "second_crps_skill_p_value"):
            if h["accuracy"][k] is not None:
                raise ReportDataError(f"{p}.accuracy.{k}", "is given but backtest.second_benchmark is not")
        for j, r in enumerate(h["leaderboard"]):
            for k in ("second_crps_skill", "second_p_value"):
                if r[k] is not None:
                    raise ReportDataError(f"{p}.leaderboard[{j}].{k}", "is given but backtest.second_benchmark is not")


def _drivers(value: Any, path: str) -> dict | None:
    if value is None:
        return None
    v = _obj(value, path, ("volatility", "members", "indicators"))
    vol = v["volatility"]
    if vol is not None:
        p = f"{path}.volatility"
        w = _obj(vol, p, ("daily", "percentile", "history_start"))
        vol = {
            "daily": _number(w["daily"], f"{p}.daily", nullable=True, ge=0.0),
            "percentile": _prob(w["percentile"], f"{p}.percentile"),
            "history_start": _time(w["history_start"], f"{p}.history_start", nullable=True),
        }
    members = []
    for i, block in enumerate(_list(v["members"], f"{path}.members")):
        p = f"{path}.members[{i}]"
        b = _obj(block, p, ("days", "members"))
        rows = []
        for j, row in enumerate(_list(b["members"], f"{p}.members")):
            q = f"{p}.members[{j}]"
            r = _obj(row, q, ("model", "role", "weight", "median", "lo_80", "hi_80"))
            role = _role(r["role"], f"{q}.role")
            if role == "final":
                raise ReportDataError(f"{q}.role", "the final forecast's row is drawn from forecast; do not list it here")
            if role != "member" and r["weight"] is not None:
                raise ReportDataError(f"{q}.weight", f"only an ensemble member has a weight; this model is a {role}")
            m = {
                "model": _string(r["model"], f"{q}.model"),
                "role": role,
                "weight": _prob(r["weight"], f"{q}.weight"),
                **{k: _number(r[k], f"{q}.{k}", nullable=True) for k in ("median", "lo_80", "hi_80")},
            }
            _ordered_interval(m["lo_80"], m["median"], m["hi_80"], q)
            rows.append(m)
        members.append({"days": _integer(b["days"], f"{p}.days", ge=1), "members": rows})
    _unique_days(members, f"{path}.members")
    indicators = []
    for i, row in enumerate(_list(v["indicators"], f"{path}.indicators")):
        p = f"{path}.indicators[{i}]"
        r = _obj(row, p, ("name", "value", "kind", "percentile", "meaning"), ("since",))
        if r["kind"] not in INDICATOR_KINDS:
            raise ReportDataError(f"{p}.kind", f"must be one of {', '.join(INDICATOR_KINDS)}; got {r['kind']!r}")
        indicators.append(
            {
                "name": _string(r["name"], f"{p}.name"),
                "value": _number(r["value"], f"{p}.value", nullable=True),
                "kind": r["kind"],
                "percentile": _prob(r["percentile"], f"{p}.percentile"),
                "since": _time(r.get("since"), f"{p}.since", nullable=True),
                "meaning": _string(r["meaning"], f"{p}.meaning"),
            }
        )
    return {"volatility": vol, "members": members, "indicators": indicators}


def _live(value: Any, path: str) -> list[dict]:
    rows = []
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(
            row, p, ("issued_at", "origin", "days", "origin_price", "median", "lo_80", "hi_80", "prob_up", "realized")
        )
        r = {
            "issued_at": _time(v["issued_at"], f"{p}.issued_at"),
            "origin": _time(v["origin"], f"{p}.origin"),
            "days": _integer(v["days"], f"{p}.days", ge=1),
            "origin_price": _price(v["origin_price"], f"{p}.origin_price"),
            **{k: _price(v[k], f"{p}.{k}") for k in ("median", "lo_80", "hi_80")},
            "prob_up": _prob(v["prob_up"], f"{p}.prob_up"),
            "realized": _price(v["realized"], f"{p}.realized", nullable=True),
        }
        _ordered_interval(r["lo_80"], r["median"], r["hi_80"], p)
        rows.append(r)
    return rows


def _sources(value: Any, path: str) -> list[dict]:
    rows = []
    for i, row in enumerate(_list(value, path)):
        p = f"{path}[{i}]"
        v = _obj(row, p, ("name", "last_time", "max_age_hours", "required"), ("note",))
        rows.append(
            {
                "name": _string(v["name"], f"{p}.name"),
                "last_time": _time(v["last_time"], f"{p}.last_time", nullable=True),
                "max_age_hours": _number(v["max_age_hours"], f"{p}.max_age_hours", gt=0.0),
                "required": _bool(v["required"], f"{p}.required"),
                "note": _string(v.get("note"), f"{p}.note", nullable=True),
            }
        )
    return rows


def normalize(data: Mapping) -> dict:
    """Validate ``data`` and return it normalised for rendering.

    Timestamps become aware ``datetime`` objects, NaN becomes ``None``, numbers become
    ``float``/``int``, and optional sections are filled with their defaults (``None`` or
    ``[]``).  Raises :class:`ReportDataError` naming the first offending field.
    """
    v = _obj(
        data,
        "",
        ("schema_version", "generated_at", "tool_version", "spot", "forecast", "history"),
        ("notice", "backtest", "drivers", "live", "sources"),
    )
    version = _integer(v["schema_version"], "schema_version")
    if version != SCHEMA_VERSION:
        raise ReportDataError("schema_version", f"this renderer reads schema version {SCHEMA_VERSION}, got {version}")
    forecast = _forecast(v["forecast"], "forecast")
    return {
        "schema_version": version,
        "generated_at": _time(v["generated_at"], "generated_at"),
        "tool_version": _string(v["tool_version"], "tool_version"),
        "notice": _string(v.get("notice"), "notice", nullable=True),
        "spot": _spot(v["spot"], "spot"),
        "forecast": forecast,
        "history": _history(v["history"], "history", forecast["origin"]),
        "backtest": _backtest(v.get("backtest"), "backtest"),
        "drivers": _drivers(v.get("drivers"), "drivers"),
        "live": _live(v.get("live", []), "live"),
        "sources": _sources(v.get("sources", []), "sources"),
    }


def validate_report_data(data: Mapping) -> None:
    """Check ``data`` against the schema; raise :class:`ReportDataError` naming the bad field."""
    normalize(data)
