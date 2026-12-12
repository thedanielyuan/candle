"""Statistical forecasters: the two benchmarks and the two volatility models.

``rw_hist``
    The know-nothing benchmark: for each horizon, the empirical distribution of every past
    ``h``-day log return realized by the origin.  Same shape whatever the market is doing.
``rw_ewma``
    The hard-to-beat benchmark: RiskMetrics EWMA volatility (lambda 0.94).
``garch``
    GJR-GARCH(1,1) with zero mean and Student-t shocks, estimated with ``arch``.  Falls back
    to plain GARCH(1,1) and then to the EWMA scale, so a fit never fails for numerical
    reasons; ``variant_`` records which one is in use.
``har``
    Log-HAR on realized variance with one direct regression per horizon, plus a second
    specification with implied variance (``drv_dvol``) used wherever DVOL is available.

The last three are location-scale forecasts with zero location: the quantiles of ``y[t, h]``
are ``s[t, h] * zq[h]``, where ``s[t, h]`` is the model's ``h``-day volatility forecast at
origin ``t`` and ``zq[h]`` the empirical quantiles of standardized training outcomes
``y[s, h] / s[s, h]`` (filtered historical simulation).  The shape keeps fat tails and skew
without a parametric assumption, and absorbs any constant bias of the scale and the average
drift.  Only training pairs fully realized by ``train_end`` enter the shape.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from arch import arch_model
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

from ..core import (
    HORIZONS,
    N_LEVELS,
    QUANTILE_LEVELS,
    Dataset,
    Forecaster,
    ForecastSet,
    InsufficientData,
    fix_crossing,
    standardized_quantiles,
    variance_proxy,
)

__all__ = [
    "FORECASTERS",
    "GarchForecaster",
    "GarchParams",
    "HarForecaster",
    "RandomWalkEWMA",
    "RandomWalkHistorical",
]

logger = logging.getLogger("candle.models.stat")

#: Minimum number of realized ``h``-day outcomes behind an empirical distribution or shape.
MIN_OUTCOMES = 365
#: RiskMetrics decay of the EWMA variance.
EWMA_LAMBDA = 0.94
#: The EWMA starts at this row from the mean squared return of rows 1..WARMUP_BARS; the EWMA
#: and GARCH filters give no forecast for earlier origins.
WARMUP_BARS = 60
#: Minimum number of daily returns up to ``train_end`` to estimate a GARCH model.
GARCH_MIN_RETURNS = 750
#: Cap on the GARCH persistence used for multi-day variance forecasts.
MAX_PERSISTENCE = 0.999
#: Minimum number of usable training rows per horizon for the HAR regression.
HAR_MIN_ROWS = 500
#: Minimum number of usable training rows with implied volatility for the HAR DVOL regression.
HAR_MIN_DVOL_ROWS = 365
#: Floor on the daily variance proxy so that its logarithm stays finite on degenerate bars
#: (equivalent to a daily volatility of 0.01%, far below anything Bitcoin has traded at).
VARIANCE_FLOOR = 1e-8

_HORIZONS = np.asarray(HORIZONS, dtype=float)


# --------------------------------------------------------------------------------------
# Inputs and shared helpers
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Inputs:
    """Row-aligned arrays the forecasters read, cut to the first ``stop`` rows of a Dataset.

    ``ret[t] = ln(close[t] / close[t-1])`` (NaN at row 0); ``var`` is the floored
    :func:`candle.core.variance_proxy`; ``dvol`` is ``drv_dvol`` or all-NaN when the dataset
    has no such column.
    """

    close: np.ndarray
    ret: np.ndarray
    var: np.ndarray
    dvol: np.ndarray

    @classmethod
    def from_dataset(cls, ds: Dataset, stop: int) -> _Inputs:
        bars = ds.bars.iloc[:stop]
        close = bars["close"].to_numpy(dtype=float)
        ret = np.full(len(close), np.nan)
        ret[1:] = np.log(close[1:] / close[:-1])
        var = np.maximum(variance_proxy(bars).to_numpy(dtype=float), VARIANCE_FLOOR)
        if "drv_dvol" in ds.features.columns:
            dvol = ds.features["drv_dvol"].iloc[:stop].to_numpy(dtype=float)
        else:
            dvol = np.full(len(close), np.nan)
        return cls(close=close, ret=ret, var=var, dvol=dvol)


def _forward_returns(close: np.ndarray, h: int) -> np.ndarray:
    """``y[s, h] = ln(close[s+h] / close[s])``; NaN where row ``s + h`` is not in ``close``."""
    y = np.full(len(close), np.nan)
    if len(close) > h:
        y[:-h] = np.log(close[h:] / close[:-h])
    return y


def _trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of ``values[t-window+1 .. t]`` at each row ``t``; NaN for the first rows."""
    out = np.full(len(values), np.nan)
    if len(values) >= window:
        out[window - 1 :] = sliding_window_view(values, window).mean(axis=1)
    return out


def _origin_positions(ds: Dataset, origins: pd.DatetimeIndex) -> np.ndarray:
    """Row positions of ``origins`` in ``ds``; ``KeyError`` if any origin is not a row."""
    pos = ds.index.get_indexer(origins)
    if (pos < 0).any():
        missing = list(origins[pos < 0][:3])
        raise KeyError(f"every origin must be a row of the dataset; not found: {missing}")
    return pos


def _ewma_variance(ret: np.ndarray) -> np.ndarray:
    """RiskMetrics variance at each row: ``var[t]`` forecasts the variance of ``ret[t+1]``.

    ``var[t] = 0.94 var[t-1] + 0.06 ret[t]^2``, started at row :data:`WARMUP_BARS` from the
    mean squared return of rows ``1..WARMUP_BARS``; NaN before that row.
    """
    out = np.full(len(ret), np.nan)
    if len(ret) <= WARMUP_BARS:
        return out
    start = float(np.mean(ret[1 : WARMUP_BARS + 1] ** 2))
    out[WARMUP_BARS] = start
    if len(ret) > WARMUP_BARS + 1:
        out[WARMUP_BARS + 1 :] = lfilter(
            [1.0 - EWMA_LAMBDA], [1.0, -EWMA_LAMBDA], ret[WARMUP_BARS + 1 :] ** 2, zi=[EWMA_LAMBDA * start]
        )[0]
    return out


def _ewma_scales(x: _Inputs) -> np.ndarray:
    """EWMA ``h``-day volatility ``sqrt(h * var[t])``, shape ``(1, n_rows, n_horizons)``."""
    return np.sqrt(_ewma_variance(x.ret)[None, :, None] * _HORIZONS[None, None, :])


# --------------------------------------------------------------------------------------
# rw_hist
# --------------------------------------------------------------------------------------


class RandomWalkHistorical:
    """Benchmark ``rw_hist``: the empirical distribution of all past ``h``-day log returns.

    The forecast for origin ``t`` is the set of quantiles of the overlapping returns
    ``y[s, h]`` with ``s + h <= t``, read from the dataset passed to :meth:`predict`
    (an expanding window).  It ignores the current market state by design.  An origin with
    fewer than :data:`MIN_OUTCOMES` realized ``h``-day returns gets a NaN slice.
    """

    name = "rw_hist"
    version = "1"

    def __init__(self) -> None:
        self._fitted = False

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> RandomWalkHistorical:
        """Check that ``train_end`` has enough realized returns; nothing else is estimated."""
        self._fitted = False
        stop = ds.pos(train_end) + 1
        for h in HORIZONS:
            realized = max(stop - h, 0)
            if realized < MIN_OUTCOMES:
                raise InsufficientData(
                    f"{self.name}: horizon {h}: only {realized} realized returns by {train_end} "
                    f"(need {MIN_OUTCOMES})"
                )
        self._fitted = True
        return self

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet:
        if not self._fitted:
            raise RuntimeError(f"{self.name}: call fit before predict")
        pos = _origin_positions(ds, origins)
        q = np.full((len(pos), len(HORIZONS), N_LEVELS), np.nan)
        if len(pos):
            close = ds.bars["close"].iloc[: int(pos.max()) + 1].to_numpy(dtype=float)
            for j, h in enumerate(HORIZONS):
                y = _forward_returns(close, h)
                for i, p in enumerate(pos):
                    realized = int(p) - h + 1  # y[s, h] for s = 0 .. p - h
                    if realized >= MIN_OUTCOMES:
                        q[i, j] = np.quantile(y[:realized], QUANTILE_LEVELS)
        return ForecastSet(self.name, origins, fix_crossing(q))


# --------------------------------------------------------------------------------------
# Location-scale forecasters
# --------------------------------------------------------------------------------------


class _ScaleShapeForecaster:
    """Shared fit/predict for forecasts ``s[t, h] * zq[h]`` (filtered historical simulation).

    A subclass estimates its scale model in :meth:`_fit_scale` and computes scales in
    :meth:`_scales`: one ``(n_rows, n_horizons)`` array per *specification*, stacked from
    fallback to preferred, NaN where a specification has no forecast.  :meth:`fit` estimates
    one shape per specification and horizon from the training pairs that specification
    covers; each origin is then forecast with the most preferred specification available
    there (only ``har`` has more than one).
    """

    name: str
    version = "1"

    def __init__(self) -> None:
        #: Standardized quantiles, shape ``(n_specs, n_horizons, N_LEVELS)``; NaN for a
        #: specification that could not be estimated at a horizon.  None until fitted.
        self.shape_: np.ndarray | None = None

    # ---- subclass hooks -----------------------------------------------------------------

    def _fit_scale(self, x: _Inputs) -> None:
        """Estimate the scale model from training rows ``x`` (all realized by train_end)."""

    def _scales(self, x: _Inputs) -> np.ndarray:
        """``h``-day volatility forecasts for every row, shape ``(n_specs, n_rows, n_horizons)``.

        Row ``t`` must depend only on rows ``<= t`` of ``x`` and on fitted parameters.
        """
        raise NotImplementedError

    # ---- Forecaster protocol ------------------------------------------------------------

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> _ScaleShapeForecaster:
        self.shape_ = None
        x = _Inputs.from_dataset(ds, ds.pos(train_end) + 1)
        self._fit_scale(x)
        scales = self._scales(x)
        shape = np.full((len(scales), len(HORIZONS), N_LEVELS), np.nan)
        for j, h in enumerate(HORIZONS):
            y = _forward_returns(x.close, h)  # NaN unless realized by train_end
            for k, scale in enumerate(scales):
                try:
                    shape[k, j] = standardized_quantiles(y, scale[:, j], min_obs=MIN_OUTCOMES)
                except InsufficientData as exc:
                    if k == 0:
                        raise InsufficientData(f"{self.name}: horizon {h}: {exc}") from None
                    logger.debug("%s: specification %d unavailable at horizon %d: %s", self.name, k, h, exc)
        self.shape_ = shape
        return self

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet:
        scale, shape = self._select(ds, origins)
        return ForecastSet(self.name, origins, scale[..., None] * shape)

    def scale(self, ds: Dataset, origins: pd.DatetimeIndex) -> pd.DataFrame:
        """The volatility scale ``s[t, h]`` behind each forecast (columns: horizons).

        This is the model's ``h``-day log-return volatility before the shape is applied;
        the shape absorbs any constant bias, so compare it across origins, not in level.
        NaN where the forecast is NaN.
        """
        scale, _ = self._select(ds, origins)
        return pd.DataFrame(scale, index=origins, columns=list(HORIZONS))

    # ---- internals ----------------------------------------------------------------------

    def _select(self, ds: Dataset, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        """Scale ``(n_origins, n_horizons)`` and shape ``(n_origins, n_horizons, N_LEVELS)``
        of the most preferred usable specification per origin and horizon (NaN if none)."""
        if self.shape_ is None:
            raise RuntimeError(f"{self.name}: call fit before predict")
        pos = _origin_positions(ds, origins)
        scale = np.full((len(pos), len(HORIZONS)), np.nan)
        shape = np.full((len(pos), len(HORIZONS), N_LEVELS), np.nan)
        if not len(pos):
            return scale, shape
        candidates = self._scales(_Inputs.from_dataset(ds, int(pos.max()) + 1))[:, pos, :]
        shape_ok = np.isfinite(self.shape_).all(axis=-1)
        for k, candidate in enumerate(candidates):  # later specifications override earlier ones
            use = np.isfinite(candidate) & (candidate > 0) & shape_ok[k][None, :]
            scale[use] = candidate[use]
            shape[use] = self.shape_[k][np.nonzero(use)[1]]
        return scale, shape


class RandomWalkEWMA(_ScaleShapeForecaster):
    """Benchmark ``rw_ewma`` (RiskMetrics): ``s[t, h] = sqrt(h * var[t])`` with
    ``var[t] = 0.94 var[t-1] + 0.06 r[t]^2``, times an empirical shape.

    Nothing is estimated but the shape.  Origins before row :data:`WARMUP_BARS` of the
    dataset get NaN slices.
    """

    name = "rw_ewma"

    def _scales(self, x: _Inputs) -> np.ndarray:
        return _ewma_scales(x)


# --------------------------------------------------------------------------------------
# garch
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GarchParams:
    """(GJR-)GARCH(1,1) parameters in daily log-return units (``gamma = 0`` for plain GARCH).

    One-day variance recursion:
    ``var[t+1] = omega + (alpha + gamma * 1[r[t] < 0]) * r[t]^2 + beta * var[t]``.
    """

    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float

    @property
    def persistence(self) -> float:
        """Geometric rate at which the expected variance reverts, capped below 1."""
        return min(self.alpha + self.gamma / 2.0 + self.beta, MAX_PERSISTENCE)

    @property
    def long_run_variance(self) -> float:
        """The level the expected variance reverts to: ``omega / (1 - persistence)``."""
        return self.omega / (1.0 - self.persistence)

    def is_valid(self) -> bool:
        """Finite, positive variance recursion that cannot explode, and a finite-variance t."""
        values = (self.omega, self.alpha, self.gamma, self.beta, self.nu)
        return bool(
            np.isfinite(values).all()
            and self.omega > 0
            and self.alpha >= 0
            and self.alpha + self.gamma >= 0
            and 0 <= self.beta < 1
            and self.nu > 2
        )


def _estimate_garch(returns_pct: np.ndarray, asymmetric: bool) -> GarchParams | None:
    """Fit a zero-mean (GJR-)GARCH(1,1) with Student-t shocks to percent returns.

    Returns the parameters in daily (decimal) units, or None if the estimation raises, does
    not converge, or gives parameters that cannot drive a stable variance recursion.
    """
    label = "GJR-GARCH" if asymmetric else "GARCH"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = arch_model(
                returns_pct, mean="zero", vol="GARCH", p=1, o=1 if asymmetric else 0, q=1, dist="t", rescale=False
            )
            result = model.fit(disp="off", show_warning=False)
    except Exception as exc:  # noqa: BLE001 - any optimiser failure means "use the fallback"
        logger.warning("garch: %s estimation failed (%s: %s)", label, type(exc).__name__, exc)
        return None
    if result.convergence_flag != 0:
        logger.warning("garch: %s estimation did not converge (flag %s)", label, result.convergence_flag)
        return None
    raw = result.params
    params = GarchParams(
        omega=float(raw["omega"]) / 1e4,  # percent^2 -> daily decimal variance
        alpha=float(raw["alpha[1]"]),
        gamma=float(raw["gamma[1]"]) if asymmetric else 0.0,
        beta=float(raw["beta[1]"]),
        nu=float(raw["nu"]),
    )
    if not params.is_valid():
        logger.warning("garch: %s estimate is unusable: %s", label, params)
        return None
    return params


def _garch_variance(ret: np.ndarray, params: GarchParams) -> np.ndarray:
    """One-day variance known at each row: ``var[t]`` forecasts the variance of ``ret[t+1]``.

    Starts at row 0 from the long-run variance (fitted state only, no look-ahead) and runs
    the GJR recursion over ``ret[1:]``.
    """
    out = np.full(len(ret), np.nan)
    if not len(ret):
        return out
    out[0] = params.long_run_variance
    if len(ret) > 1:
        r = ret[1:]
        shock = params.omega + (params.alpha + params.gamma * (r < 0)) * r**2
        out[1:] = lfilter([1.0], [1.0, -params.beta], shock, zi=[params.beta * out[0]])[0]
    return out


class GarchForecaster(_ScaleShapeForecaster):
    """GJR-GARCH(1,1) volatility, zero mean, Student-t shocks, times an empirical shape.

    :meth:`fit` estimates the model with ``arch`` on percent returns from all rows up to
    ``train_end`` (at least :data:`GARCH_MIN_RETURNS`).  :meth:`predict` ignores arch's
    stored state and runs the variance recursion over the returns of the dataset it is
    given.  The ``h``-day variance is the sum of the expected one-day variances for steps
    ``1..h``, which revert geometrically at rate ``alpha + gamma/2 + beta`` (capped at
    :data:`MAX_PERSISTENCE`) towards ``omega / (1 - persistence)``.

    If GJR-GARCH fails, plain GARCH(1,1) is used; if that fails too, the EWMA scale of
    ``rw_ewma``.  ``variant_`` is ``"gjr"``, ``"garch"`` or ``"ewma"``; ``params_`` holds the
    parameters in daily units (None for ``"ewma"``).
    """

    name = "garch"

    def __init__(self) -> None:
        super().__init__()
        self.variant_: str | None = None
        self.params_: GarchParams | None = None

    def _fit_scale(self, x: _Inputs) -> None:
        returns = x.ret[1:]
        if len(returns) < GARCH_MIN_RETURNS:
            raise InsufficientData(
                f"{self.name}: only {len(returns)} daily returns (need {GARCH_MIN_RETURNS})"
            )
        self.variant_, self.params_ = "ewma", None
        for variant, asymmetric in (("gjr", True), ("garch", False)):
            params = _estimate_garch(100.0 * returns, asymmetric)
            if params is not None:
                self.variant_, self.params_ = variant, params
                break
        if self.params_ is None:
            logger.warning("garch: every GARCH estimation failed; using the EWMA scale")
        logger.info("garch: variant %s, params %s, from %d returns", self.variant_, self.params_, len(returns))

    def _scales(self, x: _Inputs) -> np.ndarray:
        if self.params_ is None:
            return _ewma_scales(x)
        rho, long_run = self.params_.persistence, self.params_.long_run_variance
        var1 = _garch_variance(x.ret, self.params_)
        var1[:WARMUP_BARS] = np.nan
        total = _HORIZONS * long_run + (var1[:, None] - long_run) * (1.0 - rho**_HORIZONS) / (1.0 - rho)
        return np.sqrt(total)[None]


# --------------------------------------------------------------------------------------
# har
# --------------------------------------------------------------------------------------


def _har_regressors(x: _Inputs) -> tuple[np.ndarray, np.ndarray]:
    """HAR regressors known at each row, and the log implied variance (NaN where absent).

    Columns: constant, ``log v[t]``, ``log mean v[t-6..t]``, ``log mean v[t-29..t]``, and
    the leverage term ``min(r[t], 0) / sqrt(mean v[t-29..t])`` (the negative part of the
    last return in units of recent volatility).  Rows without the full history are NaN.
    """
    v7 = _trailing_mean(x.var, 7)
    v30 = _trailing_mean(x.var, 30)
    with np.errstate(divide="ignore", invalid="ignore"):
        leverage = np.minimum(x.ret, 0.0) / np.sqrt(v30)
        log_iv = np.where(x.dvol > 0, np.log(x.dvol**2), np.nan)
    base = np.column_stack([np.ones(len(x.var)), np.log(x.var), np.log(v7), np.log(v30), leverage])
    return base, log_iv


def _har_target(var: np.ndarray, h: int) -> np.ndarray:
    """``log(mean v over bars t+1..t+h)``; NaN where those bars are not all in ``var``."""
    out = np.full(len(var), np.nan)
    if len(var) > h:
        out[:-h] = np.log(_trailing_mean(var, h)[h:])
    return out


def _ols(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(design, target, rcond=None)[0]


class HarForecaster(_ScaleShapeForecaster):
    """Log-HAR volatility with a direct regression per horizon, times an empirical shape.

    With ``v = variance_proxy(bars)``, regresses ``log(mean v over bars t+1..t+h)`` on the
    regressors of :func:`_har_regressors`; the DVOL specification adds ``log(drv_dvol^2)``.
    Only rows whose label is realized by ``train_end`` enter the fit (at least
    :data:`HAR_MIN_ROWS` per horizon).  The DVOL specification is estimated for a horizon
    only when at least :data:`HAR_MIN_DVOL_ROWS` of those rows have a finite ``drv_dvol``;
    :meth:`predict` uses it at origins where ``drv_dvol`` is finite and the base
    specification elsewhere.  ``s[t, h] = sqrt(h * exp(fitted))``; each specification has its
    own shape, which absorbs the log-transform bias.
    """

    name = "har"

    def __init__(self) -> None:
        super().__init__()
        #: Base coefficients per horizon, shape ``(n_horizons, 5)``.
        self.coef_base_: np.ndarray | None = None
        #: DVOL coefficients per horizon, shape ``(n_horizons, 6)``; NaN rows where not fitted.
        self.coef_dvol_: np.ndarray | None = None

    @property
    def dvol_horizons(self) -> tuple[int, ...]:
        """Horizons for which the DVOL specification was estimated."""
        if self.coef_dvol_ is None:
            return ()
        return tuple(h for h, coef in zip(HORIZONS, self.coef_dvol_) if np.isfinite(coef).all())

    def _fit_scale(self, x: _Inputs) -> None:
        base, log_iv = _har_regressors(x)
        with_iv = np.column_stack([base, log_iv])
        coef_base = np.full((len(HORIZONS), base.shape[1]), np.nan)
        coef_dvol = np.full((len(HORIZONS), with_iv.shape[1]), np.nan)
        usable_base = np.isfinite(base).all(axis=1)
        for j, h in enumerate(HORIZONS):
            target = _har_target(x.var, h)
            rows = usable_base & np.isfinite(target)
            if rows.sum() < HAR_MIN_ROWS:
                raise InsufficientData(
                    f"{self.name}: horizon {h}: only {int(rows.sum())} usable rows (need {HAR_MIN_ROWS})"
                )
            coef_base[j] = _ols(base[rows], target[rows])
            iv_rows = rows & np.isfinite(log_iv)
            if iv_rows.sum() >= HAR_MIN_DVOL_ROWS:
                coef_dvol[j] = _ols(with_iv[iv_rows], target[iv_rows])
        self.coef_base_, self.coef_dvol_ = coef_base, coef_dvol
        logger.info("har: fitted on %d rows; DVOL specification for horizons %s", len(x.var), self.dvol_horizons)

    def _scales(self, x: _Inputs) -> np.ndarray:
        base, log_iv = _har_regressors(x)
        with_iv = np.column_stack([base, log_iv])
        log_mean_var = np.stack([base @ self.coef_base_.T, with_iv @ self.coef_dvol_.T])
        with np.errstate(over="ignore"):
            return np.sqrt(_HORIZONS * np.exp(log_mean_var))


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

#: Forecaster name -> zero-argument factory returning a fresh, unfitted instance.
FORECASTERS: dict[str, Callable[[], Forecaster]] = {
    RandomWalkHistorical.name: RandomWalkHistorical,
    RandomWalkEWMA.name: RandomWalkEWMA,
    GarchForecaster.name: GarchForecaster,
    HarForecaster.name: HarForecaster,
}
