"""Gradient-boosted probabilistic forecasters (LightGBM).

Four forecasters that together answer two questions: does machine learning on the full
feature set add anything over plain volatility models, and does trying to predict the
*direction* add anything at all?

``gbm_vol``
    Scale only.  Per horizon ``h`` a LightGBM regression predicts the log of the realized
    daily volatility over the next ``h`` bars; the ``h``-day scale is
    ``s = sqrt(h) * exp(prediction)`` and the quantiles are ``s * zq`` with ``zq`` the
    empirical quantiles of ``y / s_oof`` (filtered historical simulation).  The ML
    counterpart of GARCH/HAR.
``gbm_ridge``
    The same scale plus a small linear directional tilt: a ridge regression of the
    standardized outcome ``z = y / s_oof`` on a short list of momentum/valuation/sentiment
    predictors, shrunk by a factor ``k`` in [0, 1].  Quantiles are ``s * (k * m + eq)``.
``gbm_tilt``
    The same with a deliberately weak LightGBM on all features as the location model.
``gbm_q``
    Direct quantile regression: one LightGBM quantile model per level on
    ``y / (sqrt(h) * ewma_vol)``, interpolated to the full grid.

Why it is built this way
------------------------
The setting is hostile to ML (a few thousand daily rows, almost no directional signal,
overlapping multi-day labels, features missing for years), so every choice errs towards
"no opinion":

* Residual distributions and location models are built from OUT-OF-FOLD scale predictions
  (purged, time-ordered 5-fold); in-sample predictions would make intervals too narrow.
* The tilt penalty and the shrinkage ``k`` are chosen by purged cross-validation on the
  pinball loss of the resulting quantiles, with a one-standard-error rule: a tilt is used
  only as far as its out-of-fold improvement clearly exceeds its own noise.  Otherwise
  ``k = 0`` and ``gbm_ridge``/``gbm_tilt`` reproduce ``gbm_vol`` exactly.
* Location models never carry an intercept (the residual distribution absorbs any
  constant), and are fitted to the standardized outcome winsorized at ±4.
* LightGBM hyperparameters are fixed and conservative (see the ``*_MODEL`` constants); no
  search happens inside ``fit`` beyond the ridge penalty and ``k``.
* A row enters a fit only if its label is fully realized by ``train_end``; ``fit`` slices the
  dataset at ``train_end`` before computing anything.

Every model exposes :meth:`explain` (chosen ``k``, ridge coefficients, top features by gain)
as plain dicts for the report.

LightGBM is imported only when a model trains (or a fitted one is unpickled), never by
importing this module or constructing a forecaster: see :mod:`candle.models._gbm_core`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from ..core import (
    HORIZONS,
    N_LEVELS,
    Dataset,
    ForecastSet,
    InsufficientData,
    fix_crossing,
    interp_quantiles,
    standardized_quantiles,
    utc_timestamp,
    variance_proxy,
)
from ._gbm_core import (
    LgbConfig,
    PredictorStandardizer,
    ShrinkageChoice,
    available_predictors,
    ewma_vol,
    gain_shares,
    oof_and_final,
    predict_booster,
    predictor_matrix,
    purged_kfold,
    realized_vol_label,
    ridge_coefficients,
    select_shrinkage,
    train_booster,
)

if TYPE_CHECKING:  # annotations only; LightGBM is imported lazily
    import lightgbm as lgb

__all__ = [
    "FORECASTERS",
    "GBMVol",
    "GBMRidge",
    "GBMTilt",
    "GBMQuantile",
    "DEFAULT_RIDGE_PREDICTORS",
    "QUANTILE_MODEL_LEVELS",
]

log = logging.getLogger("candle.models.gbm")

#: ``fit`` raises InsufficientData below this many realized 1-day labels.
MIN_TRAIN_ROWS: int = 750

#: A horizon with fewer realized labels than this is not fitted (its forecasts are NaN).
MIN_HORIZON_ROWS: int = 600

#: The standardized outcome is winsorized at this many units before a location model is
#: fitted to it, so a single crash day cannot dominate the tilt.  The residual
#: distribution itself is built from the raw outcomes.
LOCATION_TARGET_CLIP: float = 4.0

#: Ridge penalties tried by gbm_ridge, per training row (``alpha = c * n``).  Predictors are
#: standardized, so ``c = 1`` halves an uncorrelated predictor's least-squares slope.
RIDGE_PENALTIES: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)

#: gbm_ridge's predictors; ``log(a/b)`` is derived from two feature columns.
DEFAULT_RIDGE_PREDICTORS: tuple[str, ...] = (
    "px_mom_z_7d",
    "px_mom_z_30d",
    "px_mom_z_90d",
    "px_ma200_dist",
    "oc_mvrv_z",
    "drv_funding_7d",
    "sent_fng",
    "log(vol_rv_7d/vol_rv_30d)",
    "log(drv_dvol/vol_rv_30d)",
)

#: Levels gbm_q fits directly; the rest of the grid is interpolated.
QUANTILE_MODEL_LEVELS: tuple[float, ...] = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)

#: RiskMetrics decay and warm-up (bars) of gbm_q's normalising volatility.
EWMA_LAMBDA: float = 0.94
EWMA_WARMUP: int = 30

#: Scale model: log realized volatility over the next h bars.
SCALE_MODEL = LgbConfig(
    MappingProxyType(
        {
            "objective": "regression",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_data_in_leaf": 50,
            "lambda_l2": 10.0,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
        }
    ),
    rounds=300,
)

#: gbm_tilt's location model: deliberately weak (3-leaf trees of depth 2, leaves of at
#: least 200 rows, strong L2, half the features per tree, low learning rate, few trees).
TILT_MODEL = LgbConfig(
    MappingProxyType(
        {
            "objective": "regression",
            "learning_rate": 0.02,
            "num_leaves": 3,
            "max_depth": 2,
            "min_data_in_leaf": 200,
            "lambda_l2": 100.0,
            "feature_fraction": 0.5,
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
        }
    ),
    rounds=150,
)


def quantile_model(level: float, h: int) -> LgbConfig:
    """gbm_q's model for one quantile level at horizon ``h``.

    Tail levels have few effective observations, and overlapping ``h``-day labels divide
    the effective sample by about ``h``.  A leaf must therefore hold about 10 independent
    observations beyond its quantile: ``min_data_in_leaf = max(200, 10 * h / tail)``.  At
    1 day the 1% model needs leaves of 1,000 rows; at 30 days most levels cannot split at
    all and stay at the unconditional quantile of the EWMA-standardized return, which is
    what a few dozen independent 30-day windows can support.
    """
    tail = min(level, 1.0 - level)
    return LgbConfig(
        MappingProxyType(
            {
                "objective": "quantile",
                "alpha": float(level),
                "learning_rate": 0.02,
                "num_leaves": 4,
                "max_depth": 2,
                "min_data_in_leaf": max(200, math.ceil(10.0 * h / tail)),
                "lambda_l2": 10.0,
                "feature_fraction": 0.7,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
            }
        ),
        rounds=100,
    )


# --------------------------------------------------------------------------------------
# Shared skeleton
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _TrainWindow:
    """The part of a dataset a fit may see: rows up to and including ``train_end``."""

    bars: pd.DataFrame
    features: pd.DataFrame

    @cached_property
    def X(self) -> np.ndarray:
        """The feature matrix (NaN left for LightGBM to handle)."""
        return self.features.to_numpy(dtype=float)

    def target(self, h: int) -> np.ndarray:
        """``y[s, h]``; NaN where ``s + h`` lies beyond ``train_end`` (label not realized)."""
        close = self.bars["close"].to_numpy(dtype=float)
        out = np.full(len(close), np.nan)
        out[: len(close) - h] = np.log(close[h:] / close[:-h])
        return out


class _GBMForecaster:
    """Fit/predict skeleton shared by the four forecasters.

    Subclasses implement ``_fit_horizon`` (returning a per-horizon state, or ``None`` when the
    horizon has too little data), ``_predict_horizon`` and ``_explain_horizon``.
    """

    name: str = ""
    version: str = "1"
    isolated: bool = False

    def __init__(self, *, min_train_rows: int = MIN_TRAIN_ROWS, min_horizon_rows: int = MIN_HORIZON_ROWS) -> None:
        self.min_train_rows = int(min_train_rows)
        self.min_horizon_rows = int(min_horizon_rows)
        self.feature_names_: tuple[str, ...] | None = None
        self.train_end_: pd.Timestamp | None = None
        self.horizons_: dict[int, Any] = {}

    # ---- protocol --------------------------------------------------------------------

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> "_GBMForecaster":
        """Fit every horizon on the rows of ``ds`` up to ``train_end`` (later rows are never read)."""
        train_end = utc_timestamp(train_end)
        p_end = ds.pos(train_end)
        if p_end < self.min_train_rows:  # rows 0 .. p_end-1 have a realized 1-day label
            raise InsufficientData(
                f"{self.name}: only {p_end} realized 1-day labels by {train_end:%Y-%m-%d} "
                f"(need {self.min_train_rows})"
            )
        win = _TrainWindow(ds.bars.iloc[: p_end + 1], ds.features.iloc[: p_end + 1])
        horizons = {h: self._fit_horizon(win, h) for h in HORIZONS}
        self.feature_names_ = tuple(str(c) for c in win.features.columns)
        self.train_end_ = train_end
        self.horizons_ = horizons
        return self

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet:
        """Quantile forecasts for ``origins`` (rows of ``ds``), each using only rows up to itself."""
        if self.feature_names_ is None:
            raise RuntimeError(f"{self.name}: fit must be called before predict")
        pos = ds.index.get_indexer(origins)
        if (pos < 0).any():
            missing = origins[pos < 0][:3]
            raise KeyError(f"{self.name}: origins not in the dataset, e.g. {list(missing)}")
        X = ds.features.iloc[pos].reindex(columns=list(self.feature_names_)).to_numpy(dtype=float)
        q = np.full((len(pos), len(HORIZONS), N_LEVELS), np.nan)
        if len(pos):
            context = self._predict_context(ds, pos)
            for j, h in enumerate(HORIZONS):
                state = self.horizons_.get(h)
                if state is not None:
                    q[:, j, :] = self._predict_horizon(state, h, ds, pos, X, context)
        return ForecastSet(self.name, origins, q)

    def explain(self, top: int = 10) -> dict[str, Any]:
        """What the fitted model learned, as plain data for the report.

        Returns ``{"model", "version", "train_end" (ISO string), "n_features", "horizons"}``
        where ``horizons`` maps each horizon (int) to ``None`` (not fitted: too little data)
        or a dict with at least ``n_train`` (rows used).  Location-scale models add ``k``
        (shrinkage of the directional tilt; 0 = no opinion) and ``scale_importance``; see the
        subclasses for the rest.  Importances are shares of the total LightGBM split gain of
        the ``top`` features, largest first.
        """
        if self.feature_names_ is None:
            raise RuntimeError(f"{self.name}: fit must be called before explain")
        return {
            "model": self.name,
            "version": self.version,
            "train_end": self.train_end_.isoformat(),
            "n_features": len(self.feature_names_),
            "horizons": {
                h: (None if state is None else self._explain_horizon(state, top))
                for h, state in self.horizons_.items()
            },
        }

    # ---- hooks -----------------------------------------------------------------------

    def _fit_horizon(self, win: _TrainWindow, h: int) -> Any:
        raise NotImplementedError

    def _predict_context(self, ds: Dataset, pos: np.ndarray) -> Any:
        """Row-dependent quantities computed once per predict call from the predict dataset."""
        return None

    def _predict_horizon(self, state: Any, h: int, ds: Dataset, pos: np.ndarray, X: np.ndarray, context: Any) -> np.ndarray:
        raise NotImplementedError

    def _explain_horizon(self, state: Any, top: int) -> dict[str, Any]:
        raise NotImplementedError

    def _too_few(self, rows: np.ndarray, h: int) -> bool:
        if len(rows) < self.min_horizon_rows:
            log.info("%s: horizon %d skipped, %d training rows (< %d)", self.name, h, len(rows), self.min_horizon_rows)
            return True
        return False


# --------------------------------------------------------------------------------------
# Location-scale forecasters: gbm_vol, gbm_ridge, gbm_tilt
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _LocationFit:
    """A fitted directional tilt: the cross-validated shrinkage choice and the model state
    needed to compute the tilt for new origins."""

    choice: ShrinkageChoice
    state: Any


@dataclass(frozen=True)
class _LocScaleHorizon:
    n_train: int
    scale: lgb.Booster
    eq: np.ndarray
    k: float
    location: _LocationFit | None


class _LocationScaleForecaster(_GBMForecaster):
    """``q = s * (k * m + eq)``: a LightGBM scale, an optional shrunk tilt ``m``, an
    out-of-fold residual distribution ``eq``."""

    def _fit_horizon(self, win: _TrainWindow, h: int) -> _LocScaleHorizon | None:
        y = win.target(h)
        label = realized_vol_label(variance_proxy(win.bars).to_numpy(dtype=float), h)
        rows = np.flatnonzero(np.isfinite(y) & np.isfinite(label))
        if self._too_few(rows, h):
            return None
        folds = purged_kfold(rows, h)
        X = win.X[rows]
        scale, log_vol_oof = oof_and_final(SCALE_MODEL, X, label[rows], folds)
        s_oof = math.sqrt(h) * np.exp(log_vol_oof)
        y = y[rows]

        fitted = self._fit_location(win, h, rows, X, y, s_oof, folds)
        location, m_oof = (None, None) if fitted is None else fitted
        k = 0.0 if location is None else location.choice.k
        if k > 0.0:  # residuals of the shrunk out-of-fold tilt
            eq = standardized_quantiles(y, s_oof, loc=s_oof * k * m_oof)
        else:
            eq = standardized_quantiles(y, s_oof)
        if location is not None:
            log.debug(
                "%s h=%d: k=%.2f, cv pinball %.6g vs %.6g without tilt",
                self.name, h, k, location.choice.loss, location.choice.loss_k0,
            )
        return _LocScaleHorizon(len(rows), scale, eq, k, location)

    def _fit_location(
        self, win: _TrainWindow, h: int, rows: np.ndarray, X: np.ndarray, y: np.ndarray, s_oof: np.ndarray, folds: list
    ) -> tuple[_LocationFit, np.ndarray] | None:
        """Fit the directional tilt.

        Returns the fit and the out-of-fold tilt it was judged on (one value per training
        row, used only to build the residual distribution), or ``None`` for no location
        model at all.
        """
        return None

    def _location(self, state: Any, ds: Dataset, pos: np.ndarray, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _predict_horizon(self, state: _LocScaleHorizon, h, ds, pos, X, context) -> np.ndarray:
        s = math.sqrt(h) * np.exp(predict_booster(state.scale, X))
        shift = np.zeros(len(pos))
        if state.k > 0.0:
            shift = state.k * self._location(state.location.state, ds, pos, X)
        return fix_crossing(s[:, None] * (shift[:, None] + state.eq[None, :]))

    def _explain_horizon(self, state: _LocScaleHorizon, top: int) -> dict[str, Any]:
        info: dict[str, Any] = {
            "n_train": int(state.n_train),
            "k": float(state.k),
            "scale_importance": gain_shares(state.scale, self.feature_names_, top),
        }
        if state.location is not None:
            choice = state.location.choice
            info["k_argmin"] = float(choice.k_argmin)
            info["cv_pinball"] = float(choice.loss)
            info["cv_pinball_k0"] = float(choice.loss_k0)
        return info

    @staticmethod
    def _z_fit(y: np.ndarray, s_oof: np.ndarray) -> np.ndarray:
        return np.clip(y / s_oof, -LOCATION_TARGET_CLIP, LOCATION_TARGET_CLIP)


class GBMVol(_LocationScaleForecaster):
    """``gbm_vol``: LightGBM volatility scale times out-of-fold standardized residual quantiles.

    ``explain()`` per horizon: ``n_train``, ``k`` (always 0), ``scale_importance``.
    """

    name = "gbm_vol"
    version = "1"


@dataclass(frozen=True)
class _RidgeState:
    specs: tuple[str, ...]
    standardizer: PredictorStandardizer
    beta: np.ndarray
    penalty: float


class GBMRidge(_LocationScaleForecaster):
    """``gbm_ridge``: gbm_vol's scale plus a shrunk ridge tilt on a few named predictors.

    Predictors are feature names or ``log(a/b)`` of two features; those whose columns are
    absent are skipped, those that are all-NaN or constant in the training window contribute
    nothing.  Each is standardized with training-window statistics, clipped at ±4 and
    missing values set to 0.  The ridge penalty (per row, from :data:`RIDGE_PENALTIES`) and
    the shrinkage ``k`` are chosen by purged cross-validation on the pinball loss.

    ``explain()`` per horizon adds ``ridge_penalty``, ``ridge_coef`` (slope per standardized
    predictor used, before shrinkage; empty if no predictor was usable), ``k_argmin`` (the
    loss-minimising ``k`` before the one-standard-error rule), ``cv_pinball`` (out-of-fold
    pinball loss at the chosen ``k``) and ``cv_pinball_k0`` (the same without a tilt).
    """

    name = "gbm_ridge"
    version = "1"

    def __init__(self, predictors: Sequence[str] = DEFAULT_RIDGE_PREDICTORS, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        available_predictors(predictors, [])  # validate the spec syntax early
        self.predictors = tuple(predictors)

    def _fit_location(self, win, h, rows, X, y, s_oof, folds) -> tuple[_LocationFit, np.ndarray] | None:
        specs = available_predictors(self.predictors, win.features.columns)
        raw = predictor_matrix(win.features, specs)
        std = PredictorStandardizer.fit(raw)  # training-window statistics
        keep = np.flatnonzero(std.usable)
        if keep.size == 0:
            return None
        specs = tuple(specs[i] for i in keep)
        std = PredictorStandardizer(std.mean[keep], std.std[keep], std.usable[keep])
        P = std.transform(raw[:, keep])[rows]
        z = self._z_fit(y, s_oof)

        candidates = []
        for c in RIDGE_PENALTIES:
            m_oof = np.full(len(rows), np.nan)
            for tr, va in folds:
                m_oof[va] = P[va] @ ridge_coefficients(P[tr], z[tr], c * len(tr))
            candidates.append(m_oof)
        choice = select_shrinkage(y, s_oof, candidates, folds, horizon=h)
        penalty = RIDGE_PENALTIES[choice.candidate]
        beta = ridge_coefficients(P, z, penalty * len(rows))
        return _LocationFit(choice, _RidgeState(specs, std, beta, penalty)), candidates[choice.candidate]

    def _location(self, state: _RidgeState, ds, pos, X) -> np.ndarray:
        raw = predictor_matrix(ds.features.iloc[pos], state.specs)
        return state.standardizer.transform(raw) @ state.beta

    def _explain_horizon(self, state: _LocScaleHorizon, top: int) -> dict[str, Any]:
        info = super()._explain_horizon(state, top)
        ridge: _RidgeState | None = None if state.location is None else state.location.state
        info["ridge_penalty"] = float(ridge.penalty) if ridge else None
        info["ridge_coef"] = {s: float(b) for s, b in zip(ridge.specs, ridge.beta)} if ridge else {}
        return info


class GBMTilt(_LocationScaleForecaster):
    """``gbm_tilt``: gbm_vol's scale plus a shrunk tilt from a deliberately weak LightGBM on
    all features (see :data:`TILT_MODEL`), with out-of-fold tilts and cross-validated ``k``.

    ``explain()`` per horizon adds ``location_importance`` (reported even when ``k = 0``),
    ``k_argmin``, ``cv_pinball`` and ``cv_pinball_k0`` (as for gbm_ridge).
    """

    name = "gbm_tilt"
    version = "1"

    def _fit_location(self, win, h, rows, X, y, s_oof, folds) -> tuple[_LocationFit, np.ndarray]:
        booster, m_oof = oof_and_final(TILT_MODEL, X, self._z_fit(y, s_oof), folds, center=True)
        return _LocationFit(select_shrinkage(y, s_oof, [m_oof], folds, horizon=h), booster), m_oof

    def _location(self, state: lgb.Booster, ds, pos, X) -> np.ndarray:
        return predict_booster(state, X)

    def _explain_horizon(self, state: _LocScaleHorizon, top: int) -> dict[str, Any]:
        info = super()._explain_horizon(state, top)
        info["location_importance"] = gain_shares(state.location.state, self.feature_names_, top)
        return info


# --------------------------------------------------------------------------------------
# Direct quantile regression: gbm_q
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _QuantileHorizon:
    n_train: int
    boosters: tuple[lgb.Booster, ...]


class GBMQuantile(_GBMForecaster):
    """``gbm_q``: one LightGBM quantile regression per level of :data:`QUANTILE_MODEL_LEVELS`.

    The target is ``y[s, h] / (sqrt(h) * ewma_vol[s])`` with a causal RiskMetrics volatility
    (lambda 0.94) recomputed from the returns of whichever dataset is being used.  Predicted
    levels are rearranged to be monotone, interpolated to the full grid in normal-score
    space, and multiplied back by ``sqrt(h) * ewma_vol[t]``.  Origins inside the EWMA warm-up
    get NaN.

    ``explain()`` per horizon: ``n_train``, ``quantile_importance`` (gain pooled over levels).
    """

    name = "gbm_q"
    version = "1"

    @staticmethod
    def _ewma(bars_close: pd.Series) -> np.ndarray:
        returns = np.log(bars_close / bars_close.shift(1)).to_numpy(dtype=float)
        return ewma_vol(returns, lam=EWMA_LAMBDA, warmup=EWMA_WARMUP)

    def _fit_horizon(self, win: _TrainWindow, h: int) -> _QuantileHorizon | None:
        with np.errstate(divide="ignore", invalid="ignore"):  # zero/NaN volatility -> dropped below
            u = win.target(h) / (math.sqrt(h) * self._ewma(win.bars["close"]))
        rows = np.flatnonzero(np.isfinite(u))
        if self._too_few(rows, h):
            return None
        X, u = win.X[rows], u[rows]
        boosters = tuple(train_booster(quantile_model(level, h), X, u) for level in QUANTILE_MODEL_LEVELS)
        return _QuantileHorizon(len(rows), boosters)

    def _predict_context(self, ds: Dataset, pos: np.ndarray) -> np.ndarray:
        # the recursion is causal; stopping at the last origin makes that evident
        return self._ewma(ds.close.iloc[: int(pos.max()) + 1])[pos]

    def _predict_horizon(self, state: _QuantileHorizon, h, ds, pos, X, context) -> np.ndarray:
        raw = np.column_stack([predict_booster(b, X) for b in state.boosters])
        u = interp_quantiles(QUANTILE_MODEL_LEVELS, fix_crossing(raw))
        q = (math.sqrt(h) * context)[:, None] * u
        q[~(context > 0)] = np.nan  # warm-up (NaN) or a dead market (zero volatility)
        return q

    def _explain_horizon(self, state: _QuantileHorizon, top: int) -> dict[str, Any]:
        return {
            "n_train": int(state.n_train),
            "quantile_importance": gain_shares(state.boosters, self.feature_names_, top),
        }


#: name -> zero-argument factory returning a fresh, unfitted forecaster.
FORECASTERS = {
    "gbm_vol": GBMVol,
    "gbm_ridge": GBMRidge,
    "gbm_tilt": GBMTilt,
    "gbm_q": GBMQuantile,
}
