"""Scoring of probabilistic forecasts against realized outcomes.

:func:`evaluate` turns a set of :class:`~candle.core.ForecastSet` (one per model) and the
:class:`~candle.core.Dataset` they forecast into tidy tables that say how good the forecasts
were: proper scores (CRPS, pinball), calibration (interval coverage, PIT), point and
directional accuracy against the no-change forecast, and skill against a benchmark with a
Diebold-Mariano test.

Only origins whose outcome ``y[t, h]`` is realized in the dataset and whose forecast slice is
finite are scored.  Outcomes at the 7 and 30-day horizons overlap from one origin to the next,
and forecast errors can stay correlated for much longer than ``h`` (a model that is too wide
tends to stay too wide for months).  Every standard error, confidence interval and p-value
therefore uses one long-run variance estimator that allows for both; see
:func:`diebold_mariano`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import fft, stats

from ..core import (
    INTERVALS,
    Dataset,
    ForecastSet,
    cdf_from_quantiles,
    interval_levels,
    level_index,
    pinball_loss,
    utc_timestamp,
)

__all__ = [
    "CALIBRATION_LEVELS",
    "CORE_COLUMNS",
    "PIT_BINS",
    "ROLLING_WINDOW",
    "SCORE_COLUMNS",
    "Evaluation",
    "diebold_mariano",
    "evaluate",
]

log = logging.getLogger("candle.backtest.metrics")

#: Nominal levels of the calibration curve: 0.05, 0.10, ..., 0.95.
CALIBRATION_LEVELS: tuple[float, ...] = tuple(float(x) for x in np.round(np.arange(1, 20) * 0.05, 2))

#: Number of equal-width bins of the PIT histogram.
PIT_BINS: int = 20

#: Length, in origins, of the trailing window of :attr:`Evaluation.rolling`.
ROLLING_WINDOW: int = 180

#: ``prob_up`` within this distance of 0.5 is "no directional view": half a hit either way.
_TIE_TOL: float = 1e-9

#: Origins per cosine term of the long-run variance estimator (see :func:`diebold_mariano`).
_EWC_SPAN: int = 200

_COVERAGE_COLUMNS = [f"coverage_{round(c * 100)}" for c in INTERVALS]
_WIDTH_COLUMNS = [f"width_{round(c * 100)}" for c in INTERVALS]

#: Columns of :attr:`Evaluation.scores` and :attr:`Evaluation.common_scores` after ``model, horizon``.
SCORE_COLUMNS: list[str] = [
    "n",
    "n_eff",
    "crps",
    "pinball",
    *_COVERAGE_COLUMNS,
    *_WIDTH_COLUMNS,
    "mae_median",
    "mae_zero",
    "mae_skill",
    "hit_rate",
    "hit_rate_se",
    "hit_ci_low",
    "hit_ci_high",
    "hit_pvalue",
    "always_up_hit_rate",
    "hit_vs_up_pvalue",
    "up_rate",
    "brier",
    "brier_ref",
    "pit_ks",
    "n_skill",
    "crps_skill",
    "dm_stat",
    "dm_pvalue",
]

#: Columns of :attr:`Evaluation.by_year` after ``model, horizon, year``.
CORE_COLUMNS: list[str] = [
    "n",
    "n_eff",
    "crps",
    "crps_skill",
    *_COVERAGE_COLUMNS,
    "width_80",
    "mae_skill",
    "hit_rate",
    "up_rate",
    "brier",
    "pit_ks",
]

_INT_COLUMNS = ("horizon", "n", "n_skill", "year", "bin")


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Evaluation:
    """The result of :func:`evaluate`: tidy tables with one row per model and horizon (and more).

    ``scores``
        One row per (model, horizon) on every origin the model can be scored on; columns
        ``model, horizon`` and :data:`SCORE_COLUMNS`.  ``crps_skill``, ``dm_stat`` and
        ``dm_pvalue`` compare the model with the baseline on the ``n_skill`` origins where both
        have forecasts; ``dm_stat > 0`` means the model's CRPS is higher (worse).

        Direction: on the origins with a non-zero outcome, ``hit_rate`` is the share of calls
        (``prob_up > 0.5`` means "up") that were right, a ``prob_up`` of exactly 0.5 counting
        half.  ``hit_rate_se``, the 95% interval ``hit_ci_low``/``hit_ci_high`` and
        ``hit_pvalue`` (two-sided, against 0.5) allow for overlapping outcomes.
        ``always_up_hit_rate`` is the hit rate of always calling "up" on the same origins (the
        share of up moves), and ``hit_vs_up_pvalue`` tests the model's hits against it,
        origin by origin (1.0 when they agree everywhere).  ``n_eff`` is the nominal ``n / h``;
        the tests do not use it.  Standard errors, intervals and p-values need at least 400
        origins (see :func:`diebold_mariano`) and are NaN below that.
    ``common_scores``
        The same columns computed, per horizon, on the origins where every model that has any
        forecast at that horizon has one, so models are compared on identical origins.
    ``by_year``
        :data:`CORE_COLUMNS` per (model, horizon, calendar year of the origin).
    ``calibration``
        Per (model, horizon, level in :data:`CALIBRATION_LEVELS`): ``observed``, the share of
        outcomes at or below the forecast quantile, and ``n``.
    ``pit_hist``
        Per (model, horizon, bin): the share of PIT values in ``[lo, hi)`` (the last bin is
        closed), :data:`PIT_BINS` bins.
    ``rolling``
        Per (model, horizon, date): ``coverage_80`` and ``crps_skill`` over the trailing
        :data:`ROLLING_WINDOW` scored origins ending at ``date``, for charts.
    """

    scores: pd.DataFrame
    common_scores: pd.DataFrame
    by_year: pd.DataFrame
    calibration: pd.DataFrame
    pit_hist: pd.DataFrame
    rolling: pd.DataFrame
    baseline: str | None
    start: pd.Timestamp | None
    end: pd.Timestamp | None

    def to_dict(self, *, rolling: bool = True) -> dict[str, Any]:
        """Everything as plain JSON-serialisable Python objects (NaN becomes ``None``).

        ``rolling=False`` leaves out the ``rolling`` table, which is by far the largest (one
        row per model, horizon and origin: about 15 MB of JSON for ten models over ten years).
        """
        out: dict[str, Any] = {
            "baseline": self.baseline,
            "start": None if self.start is None else self.start.isoformat(),
            "end": None if self.end is None else self.end.isoformat(),
            "scores": _records(self.scores),
            "common_scores": _records(self.common_scores),
            "by_year": _records(self.by_year),
            "calibration": _records(self.calibration),
            "pit_hist": _records(self.pit_hist),
        }
        if rolling:
            out["rolling"] = _records(self.rolling)
        return out


def evaluate(
    forecasts: Mapping[str, ForecastSet],
    ds: Dataset,
    *,
    baseline: str | None = "rw_ewma",
    start: Any = None,
    end: Any = None,
) -> Evaluation:
    """Score each model's forecasts against the outcomes ``ds.target(h)``.

    ``forecasts`` maps a model name to its forecasts; every origin must be a row of ``ds``.
    ``baseline`` names the model that skill scores and Diebold-Mariano tests compare against
    (``None``: no comparison).  ``start`` and ``end`` restrict the scored origins (inclusive).
    """
    if not forecasts:
        raise ValueError("evaluate needs at least one forecast set")
    if baseline is not None and baseline not in forecasts:
        raise KeyError(f"baseline {baseline!r} is not among the forecasts {sorted(forecasts)}")
    lo = None if start is None else utc_timestamp(start)
    hi = None if end is None else utc_timestamp(end)
    for name, fs in forecasts.items():
        outside = ~fs.origins.isin(ds.index)
        if outside.any():
            raise ValueError(
                f"forecasts of {name!r} have {int(outside.sum())} origins that are not rows of the dataset "
                f"(first: {fs.origins[outside][0]}); were they made on bars anchored at another hour?"
            )

    horizons = sorted({h for fs in forecasts.values() for h in fs.horizons})
    targets = {h: ds.target(h) for h in horizons}
    scored: dict[tuple[str, int], _Scored] = {}
    for h in horizons:
        base = None
        if baseline is not None and h in forecasts[baseline].horizons:
            base = _score(forecasts[baseline], h, targets[h], lo, hi, base_crps=None)
        base_series = None if base is None else pd.Series(base.crps, index=base.origins)
        for name, fs in forecasts.items():
            if h in fs.horizons:
                scored[name, h] = _score(fs, h, targets[h], lo, hi, base_crps=base_series)

    rows, common_rows, year_rows, cal_rows, pit_rows, rolling_parts = [], [], [], [], [], []
    for h in horizons:
        per_model = {name: s for (name, hh), s in scored.items() if hh == h}
        common = _common_origins(per_model, h)
        for name, s in per_model.items():
            key = {"model": name, "horizon": h}
            rows.append(key | _aggregate(s, np.ones(len(s.y), dtype=bool)))
            common_rows.append(key | _aggregate(s, s.origins.isin(common)))
            years = s.origins.year
            for year in np.unique(years):
                agg = _aggregate(s, np.asarray(years == year))
                year_rows.append(key | {"year": int(year)} | {c: agg[c] for c in CORE_COLUMNS})
            cal_rows.extend(key | r for r in _calibration(s))
            pit_rows.extend(key | r for r in _pit_histogram(s))
            rolling_parts.append(_rolling(s, name))

    return Evaluation(
        scores=_frame(rows, ["model", "horizon", *SCORE_COLUMNS]),
        common_scores=_frame(common_rows, ["model", "horizon", *SCORE_COLUMNS]),
        by_year=_frame(year_rows, ["model", "horizon", "year", *CORE_COLUMNS]),
        calibration=_frame(cal_rows, ["model", "horizon", "level", "observed", "n"]),
        pit_hist=_frame(pit_rows, ["model", "horizon", "bin", "lo", "hi", "share"]),
        rolling=_concat_rolling(rolling_parts),
        baseline=baseline,
        start=lo,
        end=hi,
    )


def diebold_mariano(loss_diff: np.ndarray, h: int) -> tuple[float, float]:
    """Two-sided Diebold-Mariano test that a loss differential has mean zero.

    ``loss_diff`` is the per-origin loss of a model minus that of its benchmark, in time
    order; ``h`` is the forecast horizon in bars.  Returns ``(stat, pvalue)``; ``stat > 0``
    means the model's loss is higher.

    The variance of the mean comes from the equal-weighted cosine (EWC) estimator (Müller
    2004; Lazarus, Lewis, Stock and Watson 2018): with ``n`` origins and
    ``B = n // max(200, 5 * h)``, it averages the squares of the first ``B`` cosine
    transforms ``sqrt(2 / n) * sum_t cos(pi * j * (t + 1/2) / n) * d_t``, and the statistic
    is referred to Student's t with ``B`` degrees of freedom.  The same estimator gives the
    hit-rate standard errors, intervals and p-values of :func:`evaluate`.

    It was chosen by simulated size (rejections of a true null at nominal 5%) at ``n`` = 600
    and 4000 and ``h`` = 1, 7, 30, under MA(``h - 1``) differentials and under two
    exchangeable forecasters whose scales carry independent persistent errors (log-scale
    AR(1), rho 0.97, sd 0.2) scored by CRPS on overlapping outcomes.  Kernel estimators with
    ``h - 1`` lags (rectangular, or Bartlett with bandwidth ``h``, ``2(h - 1) + 1`` or
    ``3(h - 1) + 1``; HLN-corrected, t reference) do well on MA(``h - 1``) differentials but
    reject 25-28% of the time at ``h = 1`` under the persistent null, because the
    differential stays correlated far beyond ``h - 1`` lags.  EWC with 200 origins per term
    stayed between 3.8% and 5.5% in every cell (10 000 replications), the closest to 5% of
    the candidates.  The cost is power against small differences; its size drifts to about
    8% when scale errors are even more persistent (rho 0.99).

    Losses that are identical at every origin give ``(0.0, 1.0)``.  Series with non-finite
    values or too short for two cosine terms (``n < 2 * max(200, 5 * h)``: 400 origins for
    ``h <= 40``) give ``(nan, nan)``.
    """
    if h < 1:
        raise ValueError(f"horizon must be at least 1, got {h}")
    return _mean_test(np.asarray(loss_diff, dtype=float), h)


def _mean_test(x: np.ndarray, h: int) -> tuple[float, float]:
    """``(t statistic, two-sided p-value)`` of the hypothesis that ``x`` has mean zero."""
    if not len(x) or not np.isfinite(x).all():
        return float("nan"), float("nan")
    if not x.any():
        return 0.0, 1.0
    se, df = _long_run_se(x, h)
    mean = float(x.mean())
    if not df:
        return float("nan"), float("nan")
    if se == 0.0:
        return float(np.copysign(np.inf, mean)), 0.0
    stat = mean / se
    return stat, float(2.0 * stats.t.sf(abs(stat), df=df))


def _long_run_se(x: np.ndarray, h: int) -> tuple[float, int]:
    """Standard error of ``x.mean()`` and its degrees of freedom by the EWC estimator.

    ``(nan, 0)`` when ``x`` is too short for two cosine terms.  The cosine transforms of a
    constant are zero, so ``x`` and ``x - c`` have the same standard error.
    """
    n = len(x)
    b = n // max(_EWC_SPAN, 5 * h)
    if b < 2:
        return float("nan"), 0
    lam = fft.dct(x - x.mean(), type=2, norm="ortho")[1 : b + 1]
    return float(np.sqrt(np.mean(lam**2) / n)), b


# --------------------------------------------------------------------------------------
# Per-origin scores
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Scored:
    """Per-origin scores of one model at one horizon, on the origins it can be scored on."""

    horizon: int
    origins: pd.DatetimeIndex
    y: np.ndarray
    crps: np.ndarray
    base_crps: np.ndarray  # the baseline's CRPS at the same origin; NaN where it has none
    covered: np.ndarray  # (n, len(INTERVALS)) bool
    width: np.ndarray  # (n, len(INTERVALS))
    median: np.ndarray
    prob_up: np.ndarray
    pit: np.ndarray
    below: np.ndarray  # (n, len(CALIBRATION_LEVELS)) bool: outcome <= forecast quantile


def _score(
    fs: ForecastSet,
    h: int,
    target: pd.Series,
    lo: pd.Timestamp | None,
    hi: pd.Timestamp | None,
    base_crps: pd.Series | None,
) -> _Scored:
    q = fs.hslice(h)
    y = target.reindex(fs.origins).to_numpy(dtype=float)
    keep = np.isfinite(q).all(axis=-1) & np.isfinite(y)
    if lo is not None:
        keep &= np.asarray(fs.origins >= lo)
    if hi is not None:
        keep &= np.asarray(fs.origins <= hi)
    q, y, origins = q[keep], y[keep], fs.origins[keep]

    bounds = [tuple(level_index(x) for x in interval_levels(c)) for c in INTERVALS]
    lower = np.stack([q[:, i] for i, _ in bounds], axis=1)
    upper = np.stack([q[:, j] for _, j in bounds], axis=1)
    cal_idx = [level_index(x) for x in CALIBRATION_LEVELS]
    base = (
        np.full(len(y), np.nan)
        if base_crps is None
        else base_crps.reindex(origins).to_numpy(dtype=float)
    )
    return _Scored(
        horizon=h,
        origins=origins,
        y=y,
        crps=2.0 * pinball_loss(q, y).mean(axis=-1),
        base_crps=base,
        covered=(lower <= y[:, None]) & (y[:, None] <= upper),
        width=upper - lower,
        median=q[:, level_index(0.5)],
        prob_up=1.0 - cdf_from_quantiles(q, 0.0),
        pit=cdf_from_quantiles(q, y),
        below=y[:, None] <= q[:, cal_idx],
    )


def _aggregate(s: _Scored, mask: np.ndarray) -> dict[str, float]:
    """All :data:`SCORE_COLUMNS` over the origins selected by ``mask``."""
    h = s.horizon
    n = int(mask.sum())
    out: dict[str, float] = dict.fromkeys(SCORE_COLUMNS, float("nan"))
    out["n"], out["n_eff"], out["n_skill"] = n, n / h, 0
    if n == 0:
        return out
    y, crps, prob_up = s.y[mask], s.crps[mask], s.prob_up[mask]
    out["crps"] = float(crps.mean())
    out["pinball"] = out["crps"] / 2.0
    for k, (cov_col, width_col) in enumerate(zip(_COVERAGE_COLUMNS, _WIDTH_COLUMNS)):
        out[cov_col] = float(s.covered[mask, k].mean())
        out[width_col] = float(s.width[mask, k].mean())
    out["mae_median"] = float(np.abs(y - s.median[mask]).mean())
    out["mae_zero"] = float(np.abs(y).mean())
    out["mae_skill"] = _skill(out["mae_median"], out["mae_zero"])

    up = (y > 0).astype(float)
    nonzero = y != 0
    if nonzero.any():
        out |= _direction(prob_up[nonzero], up[nonzero], h)
    out["up_rate"] = float(up.mean())
    out["brier"] = float(np.mean((prob_up - up) ** 2))
    out["brier_ref"] = float(np.mean((0.5 - up) ** 2))
    out["pit_ks"] = _ks_uniform(s.pit[mask])

    paired = mask & np.isfinite(s.base_crps)
    out["n_skill"] = int(paired.sum())
    if paired.any():
        out["crps_skill"] = _skill(float(s.crps[paired].mean()), float(s.base_crps[paired].mean()))
        out["dm_stat"], out["dm_pvalue"] = diebold_mariano(s.crps[paired] - s.base_crps[paired], h)
    return out


def _direction(prob_up: np.ndarray, up: np.ndarray, h: int) -> dict[str, float]:
    """Hit rate and its inference on origins with a non-zero outcome (``up`` is 1 or 0)."""
    tie = np.abs(prob_up - 0.5) <= _TIE_TOL
    credit = np.where(tie, 0.5, ((prob_up > 0.5) == (up > 0)).astype(float))
    hit = float(credit.mean())
    se, df = _long_run_se(credit, h)
    low = high = float("nan")
    if df:
        half = float(stats.t.ppf(0.975, df)) * se
        low, high = max(0.0, hit - half), min(1.0, hit + half)
    return {
        "hit_rate": hit,
        "hit_rate_se": se,
        "hit_ci_low": low,
        "hit_ci_high": high,
        "hit_pvalue": _mean_test(credit - 0.5, h)[1],
        "always_up_hit_rate": float(up.mean()),
        "hit_vs_up_pvalue": _mean_test(credit - up, h)[1],
    }


def _skill(score: float, reference: float) -> float:
    """``1 - score / reference``; 0 when both are 0, NaN when only the reference is."""
    if reference > 0:
        return 1.0 - score / reference
    return 0.0 if score == reference else float("nan")


def _ks_uniform(u: np.ndarray) -> float:
    """Kolmogorov distance between the empirical distribution of ``u`` and U(0, 1)."""
    n = len(u)
    if n == 0:
        return float("nan")
    u = np.sort(u)
    i = np.arange(1, n + 1)
    return float(max((i / n - u).max(), (u - (i - 1) / n).max()))


def _common_origins(per_model: Mapping[str, _Scored], h: int) -> pd.DatetimeIndex:
    """Origins scored for every model that has at least one scored origin at this horizon."""
    live = [s.origins for s in per_model.values() if len(s.origins)]
    dead = [name for name, s in per_model.items() if not len(s.origins)]
    if dead:
        log.warning("h=%d: no scorable forecasts from %s; left out of the common origins", h, dead)
    if not live:
        return pd.DatetimeIndex([], tz="UTC")
    common = live[0]
    for idx in live[1:]:
        common = common.intersection(idx)
    return common


def _calibration(s: _Scored) -> list[dict[str, float]]:
    n = len(s.y)
    observed = s.below.mean(axis=0) if n else np.full(len(CALIBRATION_LEVELS), np.nan)
    return [
        {"level": level, "observed": float(obs), "n": n} for level, obs in zip(CALIBRATION_LEVELS, observed)
    ]


def _pit_histogram(s: _Scored) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, PIT_BINS + 1)
    counts, _ = np.histogram(s.pit, bins=edges)
    shares = counts / len(s.pit) if len(s.pit) else np.full(PIT_BINS, np.nan)
    return [
        {"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "share": float(shares[b])}
        for b in range(PIT_BINS)
    ]


def _rolling(s: _Scored, name: str) -> pd.DataFrame:
    """Trailing-window coverage_80 and CRPS skill; rows start once the window is full."""
    w = ROLLING_WINDOW
    if len(s.y) < w:
        return pd.DataFrame(columns=["model", "horizon", "date", "coverage_80", "crps_skill"])
    k80 = INTERVALS.index(0.80)
    coverage = pd.Series(s.covered[:, k80].astype(float)).rolling(w, min_periods=w).mean()
    paired = np.isfinite(s.base_crps)
    num = pd.Series(np.where(paired, s.crps, np.nan)).rolling(w, min_periods=w // 2).sum()
    den = pd.Series(np.where(paired, s.base_crps, np.nan)).rolling(w, min_periods=w // 2).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        skill = np.where(den > 0, 1.0 - num / den, np.nan)
    frame = pd.DataFrame(
        {
            "model": name,
            "horizon": s.horizon,
            "date": s.origins,
            "coverage_80": coverage.to_numpy(),
            "crps_skill": skill,
        }
    )
    return frame.iloc[w - 1 :].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Table helpers
# --------------------------------------------------------------------------------------


def _frame(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=columns)
    for col in _INT_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].astype(np.int64)
    return frame


def _concat_rolling(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    columns = ["model", "horizon", "date", "coverage_80", "crps_skill"]
    if not parts:
        return pd.DataFrame(
            {
                "model": pd.Series(dtype=object),
                "horizon": pd.Series(dtype=np.int64),
                "date": pd.DatetimeIndex([], tz="UTC"),
                "coverage_80": pd.Series(dtype=float),
                "crps_skill": pd.Series(dtype=float),
            }
        )[columns]
    frame = pd.concat(parts, ignore_index=True)[columns]
    frame["horizon"] = frame["horizon"].astype(np.int64)
    return frame


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as JSON-ready dicts: NaN -> None, timestamps -> ISO 8601 strings."""
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15))
