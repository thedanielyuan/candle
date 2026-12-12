"""Building blocks of the gradient-boosted forecasters in :mod:`candle.models.gbm`.

Kept separate from the forecaster classes so each piece can be tested on its own:

* LightGBM configuration and training helpers (one thread, deterministic, fixed seed);
* the purged time-ordered K-fold splitter that produces out-of-fold predictions;
* label and filter construction (realized-volatility label, RiskMetrics EWMA volatility);
* the ridge predictor machinery of ``gbm_ridge`` (named and ``log(a/b)`` predictors,
  training-window standardisation, closed-form ridge);
* cross-validated selection of the location shrinkage ``k`` on the pinball loss.

LightGBM is imported lazily, inside :func:`train_booster`, so importing this module (and
building the forecaster registry) never loads it.  PyTorch and LightGBM must not share a
process (``candle.core.Forecaster`` rule 8); a worker that only runs PyTorch models can
therefore import the registry safely.  Unpickling a fitted booster loads LightGBM, as it must.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import QUANTILE_LEVELS, pinball_loss

if TYPE_CHECKING:  # annotations only; see the module docstring
    import lightgbm as lgb

#: Number of contiguous time blocks of the purged K-fold.
N_FOLDS: int = 5

#: Fixed seed of every LightGBM model (bagging and feature subsampling).
SEED: int = 7

#: Daily variance floor of the realized-volatility label (0.1% daily vol): flat bars in thin
#: early markets have zero range and would otherwise give log(0).
VARIANCE_FLOOR: float = 1e-6

#: Shrinkage factors ``k`` tried for the directional tilt.  ``0`` reproduces gbm_vol exactly.
K_GRID: tuple[float, ...] = tuple(float(k) for k in np.round(np.linspace(0.0, 1.0, 11), 2))

#: One-standard-error rule of the shrinkage selection: a tilt is kept only as far as its
#: cross-validated improvement exceeds this many standard errors.
SHRINKAGE_SE: float = 1.0

#: Standardised predictors are clipped to this many standard deviations.
PREDICTOR_CLIP: float = 4.0

#: Settings shared by every LightGBM model: single-threaded, reproducible, quiet.
_RUNTIME: Mapping[str, object] = MappingProxyType(
    {
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "seed": SEED,
        "verbose": -1,
        "max_bin": 63,
    }
)


@dataclass(frozen=True)
class LgbConfig:
    """A LightGBM model specification: training parameters plus the number of boosting rounds."""

    params: Mapping[str, object]
    rounds: int

    def full_params(self) -> dict[str, object]:
        """The parameters handed to LightGBM, with the shared runtime settings enforced."""
        return {**self.params, **_RUNTIME}


def train_booster(config: LgbConfig, X: np.ndarray, y: np.ndarray) -> lgb.Booster:
    """Train one booster on ``X`` (NaN allowed) and ``y``.

    Columns are passed to LightGBM under positional names ``f0, f1, ...`` so that arbitrary
    feature names can never trip LightGBM's name validation; callers map them back.
    """
    import lightgbm as lgb  # lazy: see the module docstring

    params = config.full_params()
    data = lgb.Dataset(
        np.ascontiguousarray(X, dtype=float),
        label=np.asarray(y, dtype=float),
        feature_name=[f"f{i}" for i in range(X.shape[1])],
        params=params,
    )
    return lgb.train(params, data, num_boost_round=config.rounds)


def predict_booster(booster: lgb.Booster, X: np.ndarray) -> np.ndarray:
    """Single-threaded prediction."""
    return booster.predict(np.ascontiguousarray(X, dtype=float), num_threads=1)


def oof_and_final(
    config: LgbConfig,
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    center: bool = False,
) -> tuple[lgb.Booster, np.ndarray]:
    """Out-of-fold predictions for every row plus a final booster trained on all rows.

    ``folds`` are ``(train_idx, val_idx)`` pairs indexing the rows of ``X`` (see
    :func:`purged_kfold`); every row must be validated exactly once.

    ``center=True`` trains every booster on ``y`` minus its own training mean and without
    LightGBM's ``boost_from_average``, so predictions carry no intercept.  Location models
    need this: a per-fold intercept (the training-fold mean) is anti-correlated with the
    validation block's mean and would bias out-of-fold tilts against themselves.
    """
    if center:
        config = LgbConfig(MappingProxyType({**config.params, "boost_from_average": False}), config.rounds)

    def fit(idx: np.ndarray) -> lgb.Booster:
        target = y[idx] - y[idx].mean() if center else y[idx]
        return train_booster(config, X[idx], target)

    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        oof[va] = predict_booster(fit(tr), X[va])
    return fit(np.arange(len(y))), oof


def gain_shares(booster: lgb.Booster | Sequence[lgb.Booster], names: Sequence[str], top: int) -> dict[str, float]:
    """The ``top`` features by total split gain, as shares of the total gain (largest first).

    Several boosters (a list or tuple, e.g. one per quantile level) are pooled by summing
    their gains.
    """
    boosters = list(booster) if isinstance(booster, (list, tuple)) else [booster]
    gain = np.zeros(len(names))
    for b in boosters:
        gain += b.feature_importance(importance_type="gain")
    total = gain.sum()
    if total <= 0:
        return {}
    order = np.argsort(-gain, kind="stable")[:top]
    return {str(names[i]): float(gain[i] / total) for i in order if gain[i] > 0}


# --------------------------------------------------------------------------------------
# Purged K-fold
# --------------------------------------------------------------------------------------


def purged_kfold(
    rows: np.ndarray, horizon: int, n_folds: int = N_FOLDS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous, purged K-fold splits of time-ordered training rows.

    ``rows`` are the strictly increasing row positions of the eligible training rows (those
    whose ``horizon``-bar label is realized).  They are cut into ``n_folds`` contiguous
    blocks.  A block spanning rows ``a..b`` carries labels up to row ``b + horizon``, so a
    training row ``r`` is kept only if its own feature row and label window ``r..r+horizon``
    stay clear of ``a..b+horizon``: ``r < a - horizon`` or ``r > b + horizon``.

    Returns ``(train_idx, val_idx)`` pairs of indices INTO ``rows`` (not row positions);
    every index appears in exactly one ``val_idx``.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if n_folds < 2 or len(rows) < 2 * n_folds:
        raise ValueError(f"purged_kfold needs at least {2 * max(n_folds, 2)} rows for {n_folds} folds, got {len(rows)}")
    folds = []
    for block in np.array_split(np.arange(len(rows)), n_folds):
        a, b = rows[block[0]], rows[block[-1]]
        keep = (rows < a - horizon) | (rows > b + horizon)
        folds.append((np.flatnonzero(keep), block))
    return folds


# --------------------------------------------------------------------------------------
# Labels and filters
# --------------------------------------------------------------------------------------


def realized_vol_label(variance: np.ndarray, horizon: int) -> np.ndarray:
    """``0.5 * log(mean(variance[s+1 .. s+horizon]))`` for each row ``s``.

    The log of the realized daily volatility over the next ``horizon`` bars; NaN where any of
    those bars is missing or beyond the end of the array.  The mean variance is floored at
    :data:`VARIANCE_FLOOR`.
    """
    v = np.asarray(variance, dtype=float)
    n = len(v)
    out = np.full(n, np.nan)
    if n <= horizon:
        return out
    # windows[s] covers v[s+1 .. s+horizon]
    windows = np.lib.stride_tricks.sliding_window_view(v[1:], horizon)
    mean = windows.mean(axis=1)
    with np.errstate(invalid="ignore"):
        out[: n - horizon] = 0.5 * np.log(np.maximum(mean, VARIANCE_FLOOR))
    out[: n - horizon][~np.isfinite(mean)] = np.nan
    return out


def ewma_vol(returns: np.ndarray, lam: float = 0.94, warmup: int = 30) -> np.ndarray:
    """RiskMetrics volatility, strictly causal.

    ``var[t] = lam * var[t-1] + (1 - lam) * r[t]^2``, seeded at row ``warmup`` with the mean
    squared return of rows ``1..warmup`` (row 0 has no return).  Rows before ``warmup`` are
    NaN, so no value ever depends on a later row.  A missing return leaves the variance
    unchanged.  The value at ``t`` is the volatility forecast for the bar after ``t``.
    """
    r2 = np.asarray(returns, dtype=float) ** 2
    n = len(r2)
    out = np.full(n, np.nan)
    if n <= warmup:
        return out
    var = float(np.nanmean(r2[1 : warmup + 1]))
    out[warmup] = var
    for i in range(warmup + 1, n):
        if np.isfinite(r2[i]):
            var = lam * var + (1.0 - lam) * r2[i]
        out[i] = var
    return np.sqrt(out)


# --------------------------------------------------------------------------------------
# Ridge predictors (gbm_ridge)
# --------------------------------------------------------------------------------------

_LOG_RATIO = re.compile(r"^log\((?P<num>[A-Za-z0-9_]+)/(?P<den>[A-Za-z0-9_]+)\)$")


def _spec_columns(spec: str) -> tuple[str, ...]:
    """Feature columns a predictor spec needs: itself, or both sides of ``log(a/b)``."""
    if spec.startswith("log("):
        m = _LOG_RATIO.match(spec.replace(" ", ""))
        if m is None:
            raise ValueError(f"cannot parse predictor {spec!r}; expected a column name or 'log(a/b)'")
        return (m["num"], m["den"])
    return (spec,)


def available_predictors(specs: Iterable[str], columns: Iterable[str]) -> tuple[str, ...]:
    """The specs whose required feature columns all exist, in the given order."""
    present = set(columns)
    return tuple(s for s in specs if all(c in present for c in _spec_columns(s)))


def predictor_matrix(features: pd.DataFrame, specs: Sequence[str]) -> np.ndarray:
    """Raw predictor values, one column per spec (all NaN where a needed column is absent).

    ``log(a/b)`` is NaN wherever ``a`` or ``b`` is missing or non-positive.
    """
    out = np.full((len(features), len(specs)), np.nan)
    for j, spec in enumerate(specs):
        cols = _spec_columns(spec)
        if not all(c in features.columns for c in cols):
            continue
        if len(cols) == 1:
            out[:, j] = features[cols[0]].to_numpy(dtype=float)
        else:
            a = features[cols[0]].to_numpy(dtype=float)
            b = features[cols[1]].to_numpy(dtype=float)
            ok = (a > 0) & (b > 0)
            out[ok, j] = np.log(a[ok] / b[ok])
    return out


@dataclass(frozen=True)
class PredictorStandardizer:
    """Training-window standardisation: ``clip((x - mean) / std, ±4)``, missing -> 0.

    A predictor with fewer than two finite training values or zero spread is unusable and
    always maps to 0, so it contributes no tilt.
    """

    mean: np.ndarray
    std: np.ndarray
    usable: np.ndarray = field(repr=False)

    @staticmethod
    def fit(P: np.ndarray) -> "PredictorStandardizer":
        P = np.asarray(P, dtype=float)
        finite = np.isfinite(P)
        count = finite.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(count > 0, np.nansum(np.where(finite, P, 0.0), axis=0) / np.maximum(count, 1), 0.0)
            dev = np.where(finite, P - mean, 0.0)
            std = np.sqrt((dev**2).sum(axis=0) / np.maximum(count - 1, 1))
        usable = (count >= 2) & (std > 1e-12)
        return PredictorStandardizer(mean, np.where(usable, std, 1.0), usable)

    def transform(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=float)
        z = np.clip((P - self.mean) / self.std, -PREDICTOR_CLIP, PREDICTOR_CLIP)
        z = np.where(np.isfinite(z) & self.usable, z, 0.0)
        return z


def ridge_coefficients(P: np.ndarray, z: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge slopes of ``z`` on ``P`` with an unpenalised intercept (which is not returned).

    The intercept is left out of the tilt on purpose: the residual quantiles absorb any
    constant, so the tilt ``P @ beta`` is purely what the predictors say.
    """
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    Pc = P - P.mean(axis=0)
    zc = z - z.mean()
    gram = Pc.T @ Pc + alpha * np.eye(P.shape[1])
    return np.linalg.solve(gram, Pc.T @ zc)


# --------------------------------------------------------------------------------------
# Shrinkage selection
# --------------------------------------------------------------------------------------


def hac_standard_error(d: np.ndarray, lags: int) -> float:
    """Newey-West (Bartlett kernel) standard error of the mean of the time series ``d``."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return float("inf")
    e = d - d.mean()
    var = float(e @ e) / n
    for lag in range(1, min(lags, n - 1) + 1):
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * float(e[lag:] @ e[:-lag]) / n
    return math.sqrt(max(var, 0.0) / n)


@dataclass(frozen=True)
class ShrinkageChoice:
    """Result of :func:`select_shrinkage`.

    ``losses[c, j]`` is the out-of-fold mean pinball loss of candidate ``c`` at ``k_grid[j]``;
    ``loss_k0`` is the loss with no tilt (identical for every candidate); ``k_argmin`` is the
    loss-minimising ``k`` of the chosen candidate and ``k`` the (smaller or equal) value the
    one-standard-error rule settled on, with ``loss`` its loss.
    """

    candidate: int
    k: float
    loss: float
    loss_k0: float
    k_argmin: float
    losses: np.ndarray
    k_grid: tuple[float, ...]


def select_shrinkage(
    y: np.ndarray,
    scale: np.ndarray,
    candidates: Sequence[np.ndarray],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    horizon: int = 1,
    k_grid: Sequence[float] = K_GRID,
    n_se: float = SHRINKAGE_SE,
) -> ShrinkageChoice:
    """Choose a location candidate and shrinkage ``k`` by out-of-fold pinball loss.

    For each candidate out-of-fold location ``m`` (standardised units) and each ``k``, the
    forecast for a validation row is ``scale * (k * m + eq)`` where ``eq`` are the quantiles
    of the residuals ``y / scale - k * m`` over that fold's (purged) training rows, so the
    residual shape is out-of-fold too.  The loss is the pinball loss on the full quantile
    grid in log-return units, averaged over all validated rows.

    The candidate is the one with the lowest loss at any ``k > 0`` (so it is meaningful even
    when no tilt wins).  For that candidate, ``k`` is the smallest value whose loss is within
    ``n_se`` standard errors of the minimum (the one-standard-error rule), the standard
    error being that of the paired per-row loss difference, computed with Newey-West
    weights over at least ``horizon`` lags because multi-day labels overlap.  With little
    evidence for a tilt this returns ``k = 0``: a CV improvement has to be clearly larger
    than its own noise before the forecast takes a directional view.  Exact ties go to the
    smaller ``k`` and the earlier candidate.
    """
    y = np.asarray(y, dtype=float)
    scale = np.asarray(scale, dtype=float)
    z = y / scale
    k_grid = tuple(float(k) for k in k_grid)
    if not k_grid or list(k_grid) != sorted(k_grid) or k_grid[0] < 0.0 or k_grid[-1] > 1.0:
        raise ValueError(f"k_grid must be ascending values in [0, 1], got {k_grid}")
    if not candidates:
        raise ValueError("select_shrinkage needs at least one candidate location")
    validated = np.sort(np.concatenate([va for _, va in folds]))
    # row_loss[c, j, i]: pinball loss averaged over the grid for validated row i (time order)
    row_loss = np.full((len(candidates), len(k_grid), len(y)), np.nan)
    for c, m in enumerate(candidates):
        m = np.asarray(m, dtype=float)
        for j, k in enumerate(k_grid):
            if k == 0.0 and c > 0:  # without a tilt every candidate gives the same forecast
                row_loss[c, j] = row_loss[0, j]
                continue
            resid = z - k * m
            for tr, va in folds:
                eq = np.quantile(resid[tr], QUANTILE_LEVELS)
                q = scale[va, None] * (k * m[va, None] + eq[None, :])
                row_loss[c, j, va] = pinball_loss(q, y[va]).mean(axis=1)
    row_loss = row_loss[:, :, validated]
    losses = row_loss.mean(axis=2)

    # np.argmin returns the first minimum, which implements both tie-breaking rules
    tilted = np.array([k > 0.0 for k in k_grid])
    c = int(np.argmin(losses[:, tilted].min(axis=1))) if tilted.any() else 0
    j_best = int(np.argmin(losses[c]))
    lags = max(int(horizon), int(4 * (len(validated) / 100.0) ** (2.0 / 9.0)))
    j = j_best
    for cand in range(j_best):
        diff = row_loss[c, cand] - row_loss[c, j_best]
        if diff.mean() <= n_se * hac_standard_error(diff, lags):
            j = cand
            break
    loss_k0 = float(losses[0, 0]) if k_grid[0] == 0.0 else float("nan")
    return ShrinkageChoice(c, k_grid[j], float(losses[c, j]), loss_k0, k_grid[j_best], losses, k_grid)
