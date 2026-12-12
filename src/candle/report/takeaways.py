"""Plain-language takeaways, generated from the backtest numbers by fixed rules.

The rules are deliberately simple and conservative, so a reader can check them:

* **Direction.**  A hit rate counts as better (or worse) than a coin flip only when its 95%
  interval excludes 50%, or, without an interval, when its p-value is below 0.05.  If it
  cannot be told apart from 50%, the page says so directly.
* **Calibration.**  An interval's observed coverage is "in line" when it is within two
  standard errors of the promised rate (at least 2 points).  Multi-day outcomes overlap,
  so the standard error uses an effective sample size of ``n / days``.
* **Accuracy.**  CRPS skill is judged against every naive benchmark supplied, with one verdict
  per horizon (:func:`edge_verdict`): better than each of them with p < 0.001 is "a small but
  clear edge"; better than each with p < 0.05 is "a small edge, on modest evidence"; anything
  else is "no demonstrable edge", naming the benchmark it cannot be told apart from (or is
  worse than).  Only the first verdict uses words like "clear".  The median is called more
  (or less) accurate than no change only when a test of the difference gives p < 0.05;
  otherwise it is "no more accurate than no change".
* **Base rate.**  Bitcoin has mostly drifted up, so every model leans slightly up.  Today's
  chance of finishing higher is set beside the share of backtest periods that finished
  higher; within 5 percentage points of it, it is "about the usual odds, not a signal".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping, Sequence

from . import fmt

#: Significance level used throughout.
ALPHA = 0.05
#: A skill with a p-value below this against every benchmark is "a small but clear edge".
CLEAR_ALPHA = 0.001
#: Fewer scored days than this at a horizon earns a "treat as rough" caution.
MIN_SCORED_DAYS = 365
#: Smallest calibration tolerance (absolute coverage), however large the sample.
MIN_COVERAGE_TOL = 0.02
#: A chance of finishing higher this close to the backtest's share of up periods is "the usual odds".
BASE_RATE_BAND = 0.05

#: The verdict words of :func:`edge_verdict`, by kind.
EDGE_WORDS: dict[str, str] = {
    "clear": "a small but clear edge",
    "modest": "a small edge, on modest evidence",
    "none": "no demonstrable edge",
    "unknown": "not measured",
}


@dataclass(frozen=True)
class Takeaway:
    """One sentence for the reader.  ``tone`` is "info" or "caution" (styled differently)."""

    text: str
    tone: str = "info"


def horizon_name(days: int) -> str:
    """``24 hours`` for one day, ``7 days`` otherwise."""
    return "24 hours" if days == 1 else f"{days} days"


def period_name(days: int) -> str:
    """``24-hour`` for one day, ``7-day`` otherwise (as in "7-day periods")."""
    return "24-hour" if days == 1 else f"{days}-day"


def usual_odds(prob_up: float | None, base_rate: float) -> bool:
    """Whether a chance of finishing higher is within BASE_RATE_BAND of the base rate."""
    return prob_up is not None and abs(prob_up - base_rate) <= BASE_RATE_BAND + 1e-12


def base_rate_sentence(days: int, prob_up: float | None, base_rate: float | None) -> str | None:
    """The forecast card's comparison with how often the price rose over such periods.

    ``None`` when the backtest gives no base rate for this horizon.
    """
    if base_rate is None:
        return None
    periods = f"{fmt.prob(base_rate)} of all {period_name(days)} periods"
    if prob_up is None:
        return f"In the backtest, the price finished higher in {periods}."
    text = f"For comparison, the price finished higher in {periods} in the backtest"
    return text + (", so this is about the usual odds, not a signal." if usual_odds(prob_up, base_rate) else ".")


def _join(items: Sequence[str], word: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c`` (or with another final ``word``)."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


@dataclass(frozen=True)
class Edge:
    """The verdict on a forecast's CRPS skill against the naive benchmarks at one horizon.

    ``kind`` is "clear", "modest", "none" or "unknown"; for "none", ``indistinct`` names the
    benchmarks the forecast cannot be told apart from and ``worse`` those it is significantly
    worse than.
    """

    kind: str
    worse: tuple[str, ...] = ()
    indistinct: tuple[str, ...] = ()

    @property
    def reason(self) -> str:
        """Why there is no edge (``"it cannot be told apart from rw_hist"``); empty otherwise."""
        parts = []
        if self.indistinct:
            parts.append(f"cannot be told apart from {_join(self.indistinct, 'or')}")
        if self.worse:
            parts.append(f"is worse than {_join(self.worse)}")
        return f"it {' and '.join(parts)}" if parts else ""

    @property
    def words(self) -> str:
        """The verdict in words, with the reason when there is no edge."""
        return EDGE_WORDS[self.kind] + (f": {self.reason}" if self.reason else "")

    @property
    def phrase(self) -> str:
        """The verdict with the reason in brackets, for use inside a sentence."""
        return EDGE_WORDS[self.kind] + (f" ({self.reason})" if self.reason else "")


def edge_verdict(comparisons: Iterable[tuple[str, float | None, float | None]]) -> Edge:
    """One verdict from ``(benchmark, crps_skill, p_value)`` triples; see the module docstring.

    A benchmark counts as supplied when its skill is given.  A supplied benchmark without a
    p-value can never support an edge.
    """
    supplied = [(name, skill, p) for name, skill, p in comparisons if skill is not None]
    if not supplied:
        return Edge("unknown")

    def beats(skill: float, p: float | None, alpha: float) -> bool:
        return skill > 0 and p is not None and p < alpha

    if all(beats(s, p, CLEAR_ALPHA) for _, s, p in supplied):
        return Edge("clear")
    if all(beats(s, p, ALPHA) for _, s, p in supplied):
        return Edge("modest")
    failing = [(name, s, p) for name, s, p in supplied if not beats(s, p, ALPHA)]
    worse = tuple(name for name, s, p in failing if s < 0 and p is not None and p < ALPHA)
    return Edge("none", worse=worse, indistinct=tuple(name for name, _, _ in failing if name not in worse))


def skill_comparisons(accuracy: Mapping, benchmark: str, second: str | None) -> list[tuple[str, float | None, float | None]]:
    """The ``(benchmark, crps_skill, p_value)`` triples of one horizon's ``accuracy``."""
    out = [(benchmark, accuracy.get("crps_skill"), accuracy.get("crps_skill_p_value"))]
    if second is not None:
        out.append((second, accuracy.get("second_crps_skill"), accuracy.get("second_crps_skill_p_value")))
    return out


def direction_verdict(d: dict) -> str:
    """``"better"``, ``"worse"``, ``"coin_flip"`` or ``"unknown"`` against a 50% hit rate."""
    hit = d.get("hit_rate")
    if hit is None:
        return "unknown"
    lo, hi = d.get("ci_low"), d.get("ci_high")
    if lo is not None and hi is not None:
        return "better" if lo > 0.5 else "worse" if hi < 0.5 else "coin_flip"
    p = d.get("p_value")
    if p is None:
        return "unknown"
    if p < ALPHA:
        return "better" if hit > 0.5 else "worse"
    return "coin_flip"


def calibration_verdict(observed: float | None, nominal: float, n: int, days: int) -> str:
    """``"ok"``, ``"narrow"`` (covers too rarely), ``"wide"`` (too often) or ``"unknown"``."""
    if observed is None or n <= 0:
        return "unknown"
    n_eff = max(n / max(days, 1), 1.0)
    tol = max(MIN_COVERAGE_TOL, 2.0 * math.sqrt(nominal * (1.0 - nominal) / n_eff))
    if observed < nominal - tol:
        return "narrow"
    if observed > nominal + tol:
        return "wide"
    return "ok"


def always_up_verdict(d: dict) -> str:
    """``"better"``, ``"worse"``, ``"same"`` or ``"unknown"`` against always saying "up"."""
    hit, up, p = d.get("hit_rate"), d.get("always_up_hit_rate"), d.get("p_value_vs_always_up")
    if hit is None or up is None or p is None:
        return "unknown"
    if p < ALPHA and hit != up:
        return "better" if hit > up else "worse"
    return "same"


def coverage_at(h: dict, nominal: float) -> float | None:
    """Observed coverage of the central interval with this nominal rate, if reported."""
    for row in h.get("coverage", []):
        if abs(row["nominal"] - nominal) < 1e-9:
            return row["observed"]
    return None


def _direction_takeaways(horizons: list[dict]) -> list[Takeaway]:
    out: list[Takeaway] = []
    by = {v: [h for h in horizons if direction_verdict(h["direction"]) == v] for v in ("coin_flip", "better", "worse", "unknown")}
    if by["coin_flip"]:
        rates = _join([f"{fmt.pct(h['direction']['hit_rate'])} ({horizon_name(h['days'])})" for h in by["coin_flip"]])
        which = "" if len(by["coin_flip"]) == len(horizons) else f" at {_join([horizon_name(h['days']) for h in by['coin_flip']])}"
        out.append(Takeaway(
            f"Direction: the up-or-down call was right {rates} of the time, which cannot be told apart from "
            f"a coin flip (50%). The tool cannot call up or down better than a coin flip{which}; what it can "
            "do is say how far the price is likely to move.",
            "caution",
        ))
    for h in by["better"]:
        d = h["direction"]
        text = f"Direction at {horizon_name(h['days'])}: right {fmt.pct(d['hit_rate'])} of the time"
        if d["ci_low"] is not None and d["ci_high"] is not None:
            text += f" (95% interval {fmt.pct(d['ci_low'])}–{fmt.pct(d['ci_high'])})"
        text += ", better than a coin flip"
        up, p_up = d.get("always_up_hit_rate"), d.get("p_value_vs_always_up")
        if up is not None and (d["hit_rate"] <= up or (p_up is not None and p_up >= ALPHA)):
            text += f", but not better than simply always saying “up”, which was right {fmt.pct(up)} of the time."
            out.append(Takeaway(text, "caution"))
        elif up is not None and p_up is not None:
            text += f", and better than always saying “up” ({fmt.pct(up)}, {fmt.p_value(p_up)}). The edge is small."
            out.append(Takeaway(text))
        else:
            text += "; it has not been compared with always saying “up”."
            out.append(Takeaway(text, "caution"))
    for h in by["worse"]:
        d = h["direction"]
        out.append(Takeaway(
            f"Direction at {horizon_name(h['days'])}: right only {fmt.pct(d['hit_rate'])} of the time, worse than "
            "a coin flip. Ignore its direction at this horizon.",
            "caution",
        ))
    for h in by["unknown"]:
        d = h["direction"]
        if d.get("hit_rate") is None:
            text = f"Direction at {horizon_name(h['days'])}: no hit rate was measured."
        else:
            text = (f"Direction at {horizon_name(h['days'])}: right {fmt.pct(d['hit_rate'])} of the time, but no "
                    "uncertainty was reported, so it cannot be compared with a coin flip; treat it as unproven.")
        out.append(Takeaway(text, "caution"))
    return out


def beats_always_up(d: dict) -> bool:
    """Whether the direction calls beat always saying "up" by a significant margin."""
    hit, up, p = d.get("hit_rate"), d.get("always_up_hit_rate"), d.get("p_value_vs_always_up")
    return hit is not None and up is not None and p is not None and hit > up and p < ALPHA


def _base_rate_takeaways(horizons: list[dict], prob_up: Mapping[int, float | None]) -> list[Takeaway]:
    """Today's chance of finishing higher against the share of backtest periods that rose."""
    known = [h for h in horizons if h["direction"].get("always_up_hit_rate") is not None]
    if not known:
        return []
    rates = _join([f"{fmt.pct(h['direction']['always_up_hit_rate'])} of {period_name(h['days'])} periods" for h in known])
    text = (f"Chance of finishing higher: Bitcoin has mostly drifted up, so in the backtest the price finished higher "
            f"over {rates}. A chance a little above 50% is therefore normal, not a sign of a coming rise.")
    compared = [h for h in known if prob_up.get(h["days"]) is not None]
    near = [h for h in compared if usual_odds(prob_up[h["days"]], h["direction"]["always_up_hit_rate"])]
    far = [h for h in compared if h not in near]
    if near:
        which = "" if len(near) == len(compared) else f" at {_join([horizon_name(h['days']) for h in near])}"
        chance = "chance is" if len(near) == 1 else "chances are"
        text += f" Today's {chance} within 5 points of those usual odds{which}."
    tone = "info"
    for proven in (False, True):
        group = [h for h in far if beats_always_up(h["direction"]) == proven]
        if not group:
            continue
        chances = _join([f"{fmt.prob(prob_up[h['days']])} at {horizon_name(h['days'])}" for h in group])
        lead = (f" Today's chance ({chances}) differs" if len(group) == 1
                else f" Today's chances ({chances}) differ")
        if proven:
            text += (f"{lead} from the usual odds by more than 5 points, and the up-or-down calls there have "
                     "beaten always saying “up”, though only slightly.")
        else:
            text += (f"{lead} from the usual odds by more than 5 points, but the up-or-down calls there have not "
                     "beaten simply always saying “up”, so that is not a reliable signal either.")
            tone = "caution"
    return [Takeaway(text, tone)]


def _calibration_takeaways(horizons: list[dict]) -> list[Takeaway]:
    known = [h for h in horizons if coverage_at(h, 0.8) is not None]
    out: list[Takeaway] = []
    if known:
        parts = [f"{fmt.pct(coverage_at(h, 0.8))} of {fmt.count(h['n'])} days ({horizon_name(h['days'])})" for h in known]
        verdicts = {h["days"]: calibration_verdict(coverage_at(h, 0.8), 0.8, h["n"], h["days"]) for h in known}
        ok = [horizon_name(d) for d, v in verdicts.items() if v == "ok"]
        narrow = [horizon_name(d) for d, v in verdicts.items() if v == "narrow"]
        wide = [horizon_name(d) for d, v in verdicts.items() if v == "wide"]
        text = f"Calibration: 80% ranges contained the outcome {_join(parts)}."
        if ok:
            text += f" That is in line with the promised 80%{'' if len(ok) == len(known) else ' at ' + _join(ok)}."
        out.append(Takeaway(text))
        if narrow:
            out.append(Takeaway(
                f"At {_join(narrow)} the ranges have been too narrow: the price landed outside them more often "
                "than promised, so expect surprises more often than one time in five.",
                "caution",
            ))
        if wide:
            out.append(Takeaway(
                f"At {_join(wide)} the ranges have been wider than needed: the price stayed inside them more "
                "often than promised, so they overstate the uncertainty."
            ))
    missing = [horizon_name(h["days"]) for h in horizons if coverage_at(h, 0.8) is None]
    if missing:
        out.append(Takeaway(f"Calibration of the 80% range was not measured at {_join(missing)}.", "caution"))
    return out


def _skill_takeaways(horizons: list[dict], benchmark: str, second: str | None) -> list[Takeaway]:
    """Per horizon: the skill and p-value against each benchmark, then the verdict."""
    out: list[Takeaway] = []
    for h in horizons:
        name = horizon_name(h["days"])
        comparisons = skill_comparisons(h["accuracy"], benchmark, second)
        edge = edge_verdict(comparisons)
        if edge.kind == "unknown":
            out.append(Takeaway(f"The overall score (CRPS skill) was not measured at {name}.", "caution"))
            continue
        measured, unmeasured = [], []
        for bench, skill, p in comparisons:
            if skill is None:
                unmeasured.append(bench)
            else:
                measured.append(f"{fmt.signed_pct(skill)} against {bench} ({fmt.p_value(p) if p is not None else 'not tested'})")
        text = f"Overall score (CRPS skill) at {name}: {_join(measured)}"
        if unmeasured:
            text += f"; not measured against {_join(unmeasured)}"
        words = edge.words
        out.append(Takeaway(f"{text}. {words[0].upper()}{words[1:]}.", "info" if edge.kind == "clear" else "caution"))
    return out


def _edge_summary(horizons: list[dict], benchmark: str, second: str | None) -> str:
    """The "In short" sentence on skill: an edge only where the rule finds one, none elsewhere."""
    edges = {h["days"]: edge_verdict(skill_comparisons(h["accuracy"], benchmark, second)) for h in horizons}

    def names(kind: str) -> list[str]:
        return [horizon_name(d) for d, e in edges.items() if e.kind == kind]

    found = [f"{EDGE_WORDS[kind]}{',' if kind == 'modest' else ''} at {_join(names(kind))}"
             for kind in ("clear", "modest") if names(kind)]
    reasons: dict[str, list[str]] = {}
    for d, e in edges.items():
        if e.kind == "none":
            reasons.setdefault(e.reason, []).append(horizon_name(d))
    missing = [f"{EDGE_WORDS['none']} at {_join(where)} ({reason})" for reason, where in reasons.items()]
    lead = (f"Against both naive benchmarks ({benchmark} and {second})" if second
            else f"Against the {benchmark} benchmark")
    text = ""
    if found or missing:
        shown = _join(found) + (", but " if found and missing else "") + _join(missing)
        text = f"{lead}, its overall score (CRPS) shows {shown}."
    if names("unknown"):
        text += f"{' ' if text else ''}Its overall score was not measured at {_join(names('unknown'))}."
    return text


def _median_takeaways(horizons: list[dict]) -> list[Takeaway]:
    same, better, worse = [], [], []
    for h in horizons:
        a = h["accuracy"]
        mae, nc, p = a.get("median_mae"), a.get("no_change_mae"), a.get("median_mae_p_value")
        if mae is None or nc is None or nc <= 0:
            continue
        test = "" if p is None else f", {fmt.p_value(p)}"
        phrase = f"{fmt.pct(mae, 2)} against {fmt.pct(nc, 2)} ({horizon_name(h['days'])}"
        if p is not None and p < ALPHA and mae < nc:
            better.append(f"{phrase}), {fmt.pct(1.0 - mae / nc)} less than assuming no change ({fmt.p_value(p)})")
        elif p is not None and p < ALPHA and mae > nc:
            worse.append(f"{phrase}{test})")
        else:
            same.append(f"{phrase}{test})")
    out = []
    if same:
        out.append(Takeaway(
            f"The middle of the forecast (the median) is no more accurate than assuming the price stays where it "
            f"is: typical miss {_join(same)}."
        ))
    if better:
        out.append(Takeaway(f"The median forecast's typical miss is {_join(better)}."))
    if worse:
        out.append(Takeaway(f"The median forecast misses by more than assuming no change: {_join(worse)}.", "caution"))
    return out


def _summary(horizons: list[dict], benchmark: str, second: str | None) -> Takeaway:
    edge = _edge_summary(horizons, benchmark, second)
    first = _ranges_and_direction(horizons)
    return Takeaway(f"{first} {edge}" if edge else first)


def _ranges_and_direction(horizons: list[dict]) -> str:
    cal = {h["days"]: calibration_verdict(coverage_at(h, 0.8), 0.8, h["n"], h["days"]) for h in horizons}
    direc = {h["days"]: direction_verdict(h["direction"]) for h in horizons}
    narrow = [horizon_name(d) for d, v in cal.items() if v == "narrow"]
    if all(v == "unknown" for v in cal.values()):
        ranges = "how well its ranges hold has not been measured"
    elif narrow:
        ranges = f"its ranges have been too narrow at {_join(narrow)}"
    else:
        ranges = "its 80% ranges have held about as often as promised"
    better = [h for h in horizons if direc[h["days"]] == "better"]
    proven = [h for h in better if beats_always_up(h["direction"])]
    unchecked = [h for h in better if h["direction"].get("p_value_vs_always_up") is None
                 or h["direction"].get("always_up_hit_rate") is None]
    if proven:
        names = _join([horizon_name(h["days"]) for h in proven])
        direction = f"its up-or-down calls beat always saying “up” only at {names}, and only slightly"
    elif unchecked:
        names = _join([horizon_name(h["days"]) for h in unchecked])
        direction = f"its up-or-down calls beat a coin flip only at {names}, and only slightly"
    elif better:
        # Better than a coin flip only because Bitcoin has mostly risen: always "up" did as well.
        direction = "its up-or-down calls have not beaten simply always saying “up”"
    else:
        direction = "its up-or-down calls have not beaten a coin flip"
    if not narrow and not (proven or unchecked):
        return f"In short: trust the ranges more than the direction. Over the backtest, {ranges}; {direction}."
    return f"In short: over the backtest, {ranges}; {direction}."


def trust_takeaways(backtest: dict, prob_up: Mapping[int, float | None] | None = None) -> list[Takeaway]:
    """Takeaways for the "how much to trust this" section, summary first.

    ``prob_up`` maps horizon days to today's chance of finishing higher, for the base-rate rule.
    """
    horizons = sorted(backtest["horizons"], key=lambda h: h["days"])
    if not horizons:
        return [Takeaway("No backtest results were supplied, so this forecast's skill is unknown.", "caution")]
    benchmark, second = backtest["benchmark"], backtest.get("second_benchmark")
    out = [_summary(horizons, benchmark, second)]
    short = [f"{fmt.count(h['n'])} days at {horizon_name(h['days'])}" for h in horizons if h["n"] < MIN_SCORED_DAYS]
    if short:
        out.append(Takeaway(f"Only {_join(short)} have been scored; treat these numbers as rough.", "caution"))
    out += _calibration_takeaways(horizons)
    out += _direction_takeaways(horizons)
    out += _base_rate_takeaways(horizons, prob_up or {})
    out += _skill_takeaways(horizons, benchmark, second)
    out += _median_takeaways(horizons)
    return out


def volatility_sentence(daily: float | None, percentile: float | None, since: datetime | None) -> str:
    """What today's forecast volatility means and how unusual it is."""
    if daily is None:
        return "The forecast's daily volatility was not reported."
    text = (f"The forecast expects a typical daily move of about {fmt.pct(daily)} "
            f"(roughly {fmt.pct(daily * math.sqrt(30), 0)} over 30 days).")
    if percentile is None:
        return text + " How that compares with history was not reported."
    where = f" since {fmt.date(since)}" if since else " in the available history"
    if percentile < 0.25:
        regime = "calmer than usual"
    elif percentile > 0.75:
        regime = "more turbulent than usual"
    else:
        regime = "about usual"
    return text + f" That is higher than on {fmt.pct(percentile, 0)} of days{where}: {regime}."


def live_sentence(matured: Iterable[dict], pending: int = 0) -> str:
    """How the issued forecasts that have matured turned out, with a small-sample warning, and
    how many are still pending."""
    rows = list(matured)
    verb = "is" if pending == 1 else "are"
    if not rows:
        return "No forecast issued by this tool has matured yet" + (f"; {fmt.count(pending)} {verb} pending." if pending else ".")
    inside = sum(1 for r in rows if r["lo_80"] <= r["realized"] <= r["hi_80"])
    text = (f"{fmt.count(inside)} of {fmt.count(len(rows))} matured forecasts landed inside their 80% range "
            f"({fmt.pct(inside / len(rows), 0)}).")
    if len(rows) < 30:
        text += " That is too few to judge; the backtest above is the better guide for now."
    if pending:
        text += f" {fmt.count(pending)} more {verb} still pending."
    return text
