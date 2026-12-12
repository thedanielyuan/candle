"""Plain words for the models and the parts they play, shown next to their names.

Descriptions are keyed by the model names the pipeline uses.  A name not listed here gets a
neutral fallback, so a new model never breaks the page; add a line here when one is added.
"""

from __future__ import annotations

from . import fmt

#: How each role is labelled in tables and chart rows.
ROLE_LABELS: dict[str, str] = {
    "final": "final forecast",
    "ensemble": "intermediate ensemble",
    "member": "ensemble member",
    "challenger": "challenger, not in the ensemble",
    "benchmark": "naive benchmark, not in the ensemble",
}

#: Group headings of the "What these models are" list, in role order.
ROLE_GROUPS: dict[str, str] = {
    "final": "The final forecast",
    "ensemble": "Intermediate ensembles",
    "member": "Ensemble members",
    "challenger": "Challengers: scored and shown here, but never part of the forecast",
    "benchmark": "Naive benchmarks: the yardsticks every model is measured against",
}

#: One plain sentence per known model (a fragment; :func:`model_sentence` makes it a sentence).
MODEL_DESCRIPTIONS: dict[str, str] = {
    "rw_hist": "every past price change over the same horizon, ignoring current conditions",
    "rw_ewma": "no expected change, with a range set by recent volatility",
    "garch": "a classical volatility model (GJR-GARCH) that reacts to recent large moves, falls more than rises",
    "har": "a regression on daily, weekly and monthly realized volatility, plus options-implied volatility "
           "when available",
    "gbm_vol": "gradient-boosted trees that forecast volatility from about 130 market, on-chain, derivatives, "
               "sentiment and macro indicators",
    "gbm_q": "gradient-boosted trees that forecast the quantiles of the price change directly",
    "gbm_ridge": "gbm_vol plus a linear tilt of the centre from momentum, valuation and sentiment indicators; "
                 "a test of whether direction can be forecast",
    "gbm_tilt": "gbm_vol plus a tree-based tilt of the centre; the same test, more flexible",
    "chronos": "a general-purpose pretrained time-series model used without training on this data; kept out of "
               "the ensemble because its training data may have included Bitcoin prices",
    "ens_equal": "the members averaged with equal weights",
    "ens_weighted": "the members weighted by their recent accuracy",
    "final": "ens_weighted with its ranges widened or narrowed to match its recent record; this is the forecast "
             "shown at the top",
}

_FALLBACK = "no description of this model is available"


def role_label(role: str, weight: float | None = None) -> str:
    """``"ensemble member, weight 30%"``, ``"challenger, not in the ensemble"``, ..."""
    label = ROLE_LABELS[role]
    if role == "member" and weight is not None:
        label += f", weight {fmt.pct(weight, 0)}"
    return label


def label_lines(label: str, width: int = 19) -> tuple[str, ...]:
    """A role label on one line, or broken after its first comma when it is longer than ``width``."""
    head, sep, tail = label.partition(", ")
    if len(label) <= width or not sep:
        return (label,)
    return (head + ",", tail)


def model_description(name: str) -> str:
    """The plain description fragment for ``name``, or a neutral fallback."""
    return MODEL_DESCRIPTIONS.get(name, _FALLBACK)


def model_sentence(name: str) -> str:
    """The description as a sentence.  It keeps a leading model name (``gbm_vol plus ...``) as written."""
    text = model_description(name)
    if "_" not in text.split(" ", 1)[0]:
        text = text[0].upper() + text[1:]
    return text if text.endswith(".") else text + "."


def benchmark_sentence(name: str, second: str | None = None) -> str:
    """The lede's sentence about the benchmark(s) skill is measured against."""
    if second is not None:
        both = [f"{n} ({MODEL_DESCRIPTIONS[n]})" if n in MODEL_DESCRIPTIONS else n for n in (name, second)]
        return f"Skill is measured against two naive benchmarks: {both[0]} and {both[1]}."
    if name in MODEL_DESCRIPTIONS:
        return f"The benchmark, {name}, is a naive forecast: {MODEL_DESCRIPTIONS[name]}."
    return f"The benchmark, {name}, is a naive forecast that every model is measured against."


__all__ = [
    "MODEL_DESCRIPTIONS",
    "ROLE_GROUPS",
    "ROLE_LABELS",
    "benchmark_sentence",
    "label_lines",
    "model_description",
    "model_sentence",
    "role_label",
]
