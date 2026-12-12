"""The shared contract for candle.

Several modules are built independently against the definitions in this file: the data
conventions, the :class:`Dataset` handed to models, the :class:`Forecaster` protocol, and the
:class:`ForecastSet` every model returns.  Treat it as the source of truth.

Conventions
-----------
Time
    Every index is a ``DatetimeIndex`` that is tz-aware UTC with **nanosecond** resolution,
    strictly increasing, and named ``"time"``.  Build one with :func:`utc_index` (pandas 3
    infers second/millisecond/microsecond resolutions from its input, and mixed resolutions
    break joins, so never rely on the inferred one).

Daily bars are labelled by their CLOSE time
    The bar covering 2026-12-10 00:00-24:00 UTC is labelled ``2026-12-11 00:00:00+00:00``.
    A row labelled ``t`` therefore holds exactly what is knowable at time ``t``, and nothing
    later.  The daily grid is gapless: consecutive rows are exactly 24 hours apart.

Returns and targets
    Natural-log returns.  The forecast target for horizon ``h`` (in bars = days) at origin
    ``t`` is ``y[t, h] = ln(close[t + h bars] / close[t])``.

Units
    Volatility-type quantities are daily log-return standard deviations (0.03 = 3% per day)
    unless a name says otherwise.  Variances are squared daily units.

Forecasts
    A forecast is the set of quantiles of ``y[t, h]`` on the fixed grid
    :data:`QUANTILE_LEVELS` for each horizon in :data:`HORIZONS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
from scipy.special import ndtri

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

#: Forecast horizons, in daily bars.
HORIZONS: tuple[int, ...] = (1, 7, 30)

#: Spacing of the quantile grid.
LEVEL_STEP: float = 0.005

#: The quantile grid every forecast is expressed on: 0.005, 0.010, ..., 0.995 (199 levels).
QUANTILE_LEVELS: np.ndarray = np.round(np.arange(1, 200) * LEVEL_STEP, 3)
QUANTILE_LEVELS.setflags(write=False)

N_LEVELS: int = len(QUANTILE_LEVELS)

#: Central prediction intervals reported everywhere (coverage probabilities).
INTERVALS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)

#: Benchmark forecasters.  They are scored but never used as ensemble members.
BASELINES: tuple[str, ...] = ("rw_hist", "rw_ewma")

#: Challengers: scored in the tournament like any model, but never ensemble members.
#:
#: gbm_ridge, gbm_tilt   the direction-tilt variants.  They equal gbm_vol whenever no tilt is
#:                       detected, so as members they would count the same model three times.
#:                       They stay in the tournament as the test of "can direction be forecast?".
#: chronos               the zero-shot foundation model.  Its pretraining data may include Bitcoin
#:                       history, so letting it into the ensemble would put the headline backtest
#:                       in doubt; it is shown beside the ensemble instead.
CHALLENGERS: tuple[str, ...] = ("gbm_ridge", "gbm_tilt", "chronos")

ONE_DAY = pd.Timedelta(days=1)

#: Columns every ``Dataset.bars`` frame must have (extra columns are allowed).
#:
#: open, high, low, close   prices in USD (USDT-quoted prices are treated as USD)
#: volume                   base volume in BTC over the bar
#: rv                       realized variance of the bar: sum of squared hourly log returns
#:                          (NaN where hourly data does not exist)
#: gk_var                   Garman-Klass variance estimate from the bar's OHLC (never NaN)
BAR_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "rv", "gk_var")

#: Feature names start with a family prefix.
FEATURE_PREFIXES: dict[str, str] = {
    "px_": "price action: returns, momentum, trend, drawdown",
    "vol_": "volatility: realized, range-based, vol-of-vol",
    "vlm_": "volume and liquidity",
    "cal_": "calendar and halving cycle",
    "oc_": "on-chain activity and valuation",
    "drv_": "derivatives: funding rates, implied volatility",
    "sent_": "sentiment and attention",
    "mac_": "macro and cross-asset",
    "stb_": "stablecoin supply",
}

#: Features that models may reference by name.  The feature builder must produce all of
#: them (NaN where the underlying source has no data yet); models must cope if one is absent.
WELL_KNOWN_FEATURES: dict[str, str] = {
    "px_ret_1d": "ln(close[t] / close[t-1])",
    "px_ret_7d": "ln(close[t] / close[t-7])",
    "px_ret_30d": "ln(close[t] / close[t-30])",
    "px_ret_90d": "ln(close[t] / close[t-90])",
    "px_mom_z_7d": "px_ret_7d / (trailing 90-day close-to-close daily vol * sqrt(7))",
    "px_mom_z_30d": "px_ret_30d / (trailing 90-day close-to-close daily vol * sqrt(30))",
    "px_mom_z_90d": "px_ret_90d / (trailing 365-day close-to-close daily vol * sqrt(90))",
    "px_ma200_dist": "ln(close / SMA200(close))",
    "vol_rv_1d": "sqrt(variance_proxy) of the last bar, daily vol units",
    "vol_rv_7d": "sqrt(mean variance_proxy over the last 7 bars)",
    "vol_rv_30d": "sqrt(mean variance_proxy over the last 30 bars)",
    "drv_dvol": "Deribit DVOL implied-volatility index as daily vol: DVOL / 100 / sqrt(365)",
    "drv_funding_7d": "mean 8-hourly perpetual funding rate over the last 7 days",
    "oc_mvrv_z": "z-score of MVRV against its trailing 4-year distribution",
    "sent_fng": "Fear & Greed index scaled to [0, 1]",
}


class ContractError(ValueError):
    """An object does not satisfy the contract described in this module."""


class InsufficientData(RuntimeError):
    """Raised by ``Forecaster.fit`` when there is not enough history to fit at all."""


# --------------------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------------------


def utc_index(values: Any, unit: str | None = None, name: str = "time") -> pd.DatetimeIndex:
    """Build the canonical time index: tz-aware UTC, nanosecond resolution.

    ``values`` may be epoch numbers (pass ``unit="s"`` or ``"ms"``), strings, datetimes, or
    an existing index.  Naive inputs are interpreted as UTC.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(values, unit=unit, utc=True)).as_unit("ns")
    idx.name = name
    return idx


def utc_timestamp(value: Any) -> pd.Timestamp:
    """One canonical timestamp (tz-aware UTC, nanosecond resolution)."""
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.as_unit("ns")


def check_time_index(idx: Any, *, what: str = "index", gapless_days: bool = False) -> None:
    """Raise :class:`ContractError` unless ``idx`` is a canonical time index."""
    if not isinstance(idx, pd.DatetimeIndex):
        raise ContractError(f"{what}: expected DatetimeIndex, got {type(idx).__name__}")
    if idx.tz is None or str(idx.tz).upper() != "UTC":
        raise ContractError(f"{what}: must be tz-aware UTC, got tz={idx.tz!r}")
    if idx.unit != "ns":
        raise ContractError(f"{what}: must have nanosecond resolution, got {idx.unit!r}")
    if not idx.is_unique or not idx.is_monotonic_increasing:
        raise ContractError(f"{what}: must be strictly increasing with no duplicates")
    if gapless_days and len(idx) > 1:
        steps = np.diff(idx.asi8)
        if not (steps == ONE_DAY.value).all():
            bad = idx[1:][steps != ONE_DAY.value][0]
            raise ContractError(f"{what}: rows must be exactly 24h apart (first break at {bad})")


# --------------------------------------------------------------------------------------
# Quantile helpers
# --------------------------------------------------------------------------------------


def level_index(level: float) -> int:
    """Position of ``level`` on :data:`QUANTILE_LEVELS`; raises if it is not on the grid."""
    i = int(round(level / LEVEL_STEP)) - 1
    if not 0 <= i < N_LEVELS or abs(QUANTILE_LEVELS[i] - level) > 1e-9:
        raise ContractError(f"quantile level {level} is not on the grid")
    return i


def interval_levels(coverage: float) -> tuple[float, float]:
    """Lower and upper quantile levels of the central interval with this coverage."""
    lo = round((1.0 - coverage) / 2.0, 6)
    return lo, round(1.0 - lo, 6)


def fix_crossing(q: np.ndarray) -> np.ndarray:
    """Make quantiles non-decreasing along the last axis (sorting = rearrangement).

    Slices that are entirely NaN stay NaN.
    """
    q = np.asarray(q, dtype=float)
    return np.sort(q, axis=-1)


def interp_quantiles(
    src_levels: Sequence[float], src_q: np.ndarray, dst_levels: Sequence[float] = QUANTILE_LEVELS
) -> np.ndarray:
    """Re-express quantiles given at ``src_levels`` on ``dst_levels`` (default: the grid).

    Interpolates linearly in normal-score space (``q`` against ``Phi^-1(level)``), which is
    exact for any normal distribution and well behaved for bell-shaped ones, and extrapolates
    beyond the outermost source levels with the slope of the last segment.  ``src_q`` has the
    source levels on its last axis; the result is non-decreasing along that axis.
    """
    xs = ndtri(np.asarray(src_levels, dtype=float))
    xd = ndtri(np.asarray(dst_levels, dtype=float))
    src_q = np.asarray(src_q, dtype=float)
    if src_q.shape[-1] != len(xs):
        raise ContractError("src_q last axis must match src_levels")
    if len(xs) < 2 or not (np.diff(xs) > 0).all():
        raise ContractError("src_levels must be at least two strictly increasing levels")
    i1 = np.clip(np.searchsorted(xs, xd), 1, len(xs) - 1)
    i0 = i1 - 1
    w = (xd - xs[i0]) / (xs[i1] - xs[i0])
    out = src_q[..., i0] * (1.0 - w) + src_q[..., i1] * w
    return fix_crossing(out)


def cdf_from_quantiles(
    q: np.ndarray, y: np.ndarray | float, levels: np.ndarray = QUANTILE_LEVELS
) -> np.ndarray:
    """Evaluate the forecast CDF at ``y``: the probability that the outcome is <= ``y``.

    ``q`` has quantile levels on its last axis and ``y`` broadcasts against the leading axes.
    Linear interpolation between grid points; outside the grid the result is half the
    probability mass of the outer tail (0.0025 or 0.9975 on the default grid).  NaN where
    either input is NaN.  Evaluated at a realized outcome this is the PIT value.
    """
    q = np.asarray(q, dtype=float)
    levels = np.asarray(levels, dtype=float)
    y = np.broadcast_to(np.asarray(y, dtype=float), q.shape[:-1])
    n = q.shape[-1]
    with np.errstate(invalid="ignore"):
        below = (q < y[..., None]).sum(axis=-1)
    lo = np.clip(below - 1, 0, n - 1)
    hi = np.clip(below, 0, n - 1)
    q_lo = np.take_along_axis(q, lo[..., None], axis=-1)[..., 0]
    q_hi = np.take_along_axis(q, hi[..., None], axis=-1)[..., 0]
    span = q_hi - q_lo
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(span > 0, (y - q_lo) / np.where(span > 0, span, 1.0), 0.5)
    p = levels[lo] + frac * (levels[hi] - levels[lo])
    p = np.where(below == 0, levels[0] / 2.0, p)
    p = np.where(below == n, 1.0 - (1.0 - levels[-1]) / 2.0, p)
    bad = np.isnan(y) | np.isnan(q).any(axis=-1)
    return np.where(bad, np.nan, p)


def pinball_loss(
    q: np.ndarray, y: np.ndarray | float, levels: np.ndarray = QUANTILE_LEVELS
) -> np.ndarray:
    """Pinball (quantile) loss per level; same shape as ``q``.

    ``y`` broadcasts against the leading axes of ``q``.  Averaged over a uniform grid of
    levels, twice this loss approximates the CRPS.
    """
    q = np.asarray(q, dtype=float)
    levels = np.asarray(levels, dtype=float)
    diff = np.asarray(y, dtype=float)[..., None] - q
    return np.maximum(levels * diff, (levels - 1.0) * diff)


def standardized_quantiles(
    y: np.ndarray,
    scale: np.ndarray,
    loc: np.ndarray | float = 0.0,
    levels: np.ndarray = QUANTILE_LEVELS,
    min_obs: int = 100,
) -> np.ndarray:
    """Empirical quantiles of the standardized outcomes ``(y - loc) / scale``.

    This is the shape estimate used by every location-scale forecaster (filtered historical
    simulation): the forecast for a new origin is ``loc + scale * standardized_quantiles``.
    Pairs with a NaN or non-positive scale are dropped.  Raises :class:`InsufficientData`
    if fewer than ``min_obs`` usable pairs remain.
    """
    y = np.asarray(y, dtype=float)
    scale = np.asarray(scale, dtype=float)
    loc = np.broadcast_to(np.asarray(loc, dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(scale) & np.isfinite(loc) & (scale > 0)
    if ok.sum() < min_obs:
        raise InsufficientData(f"only {int(ok.sum())} standardized outcomes (< {min_obs})")
    z = (y[ok] - loc[ok]) / scale[ok]
    return np.quantile(z, np.asarray(levels, dtype=float))


def variance_proxy(bars: pd.DataFrame) -> pd.Series:
    """Best available daily variance per bar: hourly realized variance, else Garman-Klass."""
    return bars["rv"].where(bars["rv"].notna(), bars["gk_var"]).rename("variance_proxy")


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Dataset:
    """Daily bars plus a causal feature matrix on the same index.

    ``bars``
        Indexed by bar close time (gapless 24h grid).  Has at least :data:`BAR_COLUMNS`.
    ``features``
        Same index as ``bars``.  Every column is float64; NaN is allowed (a source may not
        exist yet), infinities are not.  **Row ``t`` uses only information available at
        ``t``.**  Feature names start with one of :data:`FEATURE_PREFIXES`.
    ``meta``
        Free-form provenance (anchor hour, data freshness, ...).
    """

    bars: pd.DataFrame
    features: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_time_index(self.bars.index, what="Dataset.bars.index", gapless_days=True)
        missing = [c for c in BAR_COLUMNS if c not in self.bars.columns]
        if missing:
            raise ContractError(f"Dataset.bars is missing columns {missing}")
        if not self.features.index.equals(self.bars.index):
            raise ContractError("Dataset.features must have exactly the index of Dataset.bars")
        not_float = [c for c, dt in self.features.dtypes.items() if dt != np.float64]
        if not_float:
            raise ContractError(f"features must be float64; offending columns: {not_float[:8]}")
        if len(self.features.columns) and np.isinf(self.features.to_numpy()).any():
            raise ContractError("features must not contain infinities")
        close = self.bars["close"].to_numpy(dtype=float)
        if not (np.isfinite(close).all() and (close > 0).all()):
            raise ContractError("close must be finite and positive on every row")

    def __len__(self) -> int:
        return len(self.bars)

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.bars.index

    @property
    def close(self) -> pd.Series:
        return self.bars["close"]

    def log_returns(self) -> pd.Series:
        """One-bar log returns ``ln(close[t] / close[t-1])``; the first value is NaN."""
        c = self.bars["close"]
        return np.log(c / c.shift(1)).rename("ret")

    def target(self, h: int) -> pd.Series:
        """``y[t, h] = ln(close[t+h] / close[t])``; NaN for the last ``h`` rows."""
        c = self.bars["close"]
        return np.log(c.shift(-h) / c).rename(f"y_{h}")

    def pos(self, t: Any) -> int:
        """Row position of timestamp ``t`` (raises ``KeyError`` if it is not a row)."""
        return int(self.bars.index.get_loc(utc_timestamp(t)))

    def truncate(self, end: Any) -> "Dataset":
        """The dataset as it would have looked at time ``end`` (rows with index <= end)."""
        end = utc_timestamp(end)
        return Dataset(self.bars.loc[:end], self.features.loc[:end], dict(self.meta))


# --------------------------------------------------------------------------------------
# ForecastSet
# --------------------------------------------------------------------------------------


def _q_columns() -> list[str]:
    return [f"q{level:.3f}" for level in QUANTILE_LEVELS]


@dataclass(frozen=True, eq=False)
class ForecastSet:
    """Quantile forecasts of ``y[t, h]`` for a set of origins.

    ``q`` has shape ``(len(origins), len(horizons), N_LEVELS)``: for origin ``i`` and horizon
    ``j`` the quantiles of the ``horizons[j]``-day log return on :data:`QUANTILE_LEVELS`.
    A whole ``(origin, horizon)`` slice may be NaN (the model had no forecast); otherwise it
    is fully finite and non-decreasing.
    """

    model: str
    origins: pd.DatetimeIndex
    q: np.ndarray
    horizons: tuple[int, ...] = HORIZONS

    def __post_init__(self) -> None:
        q = np.asarray(self.q, dtype=float)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "horizons", tuple(int(h) for h in self.horizons))
        check_time_index(self.origins, what=f"ForecastSet[{self.model}].origins")
        expected = (len(self.origins), len(self.horizons), N_LEVELS)
        if q.shape != expected:
            raise ContractError(f"ForecastSet[{self.model}].q has shape {q.shape}, expected {expected}")
        finite = np.isfinite(q)
        some, every = finite.any(axis=-1), finite.all(axis=-1)
        if (some & ~every).any():
            raise ContractError(
                f"ForecastSet[{self.model}]: each (origin, horizon) slice must be all finite or all NaN"
            )
        if every.any() and (np.diff(q[every], axis=-1) < -1e-12).any():
            raise ContractError(
                f"ForecastSet[{self.model}]: quantiles must be non-decreasing (use fix_crossing)"
            )

    def __len__(self) -> int:
        return len(self.origins)

    # ---- access ----------------------------------------------------------------------

    def hpos(self, h: int) -> int:
        try:
            return self.horizons.index(int(h))
        except ValueError:
            raise KeyError(f"horizon {h} not in {self.horizons}") from None

    def hslice(self, h: int) -> np.ndarray:
        """Quantile matrix for one horizon, shape ``(len(origins), N_LEVELS)``."""
        return self.q[:, self.hpos(h), :]

    def quantile(self, h: int, level: float) -> pd.Series:
        return pd.Series(self.hslice(h)[:, level_index(level)], index=self.origins, name=f"q{level:g}")

    def median(self, h: int) -> pd.Series:
        return self.quantile(h, 0.5).rename("median")

    def interval(self, h: int, coverage: float) -> pd.DataFrame:
        """Central prediction interval (log-return units) with the given coverage."""
        lo, hi = interval_levels(coverage)
        return pd.DataFrame({"lo": self.quantile(h, lo), "hi": self.quantile(h, hi)})

    def cdf(self, h: int, y: Any) -> pd.Series:
        """Forecast CDF evaluated at ``y`` (a scalar, or a Series aligned by origin)."""
        if isinstance(y, pd.Series):
            y = y.reindex(self.origins).to_numpy(dtype=float)
        return pd.Series(cdf_from_quantiles(self.hslice(h), y), index=self.origins, name="cdf")

    def prob_up(self, h: int) -> pd.Series:
        """Forecast probability that the ``h``-day return is positive."""
        return (1.0 - self.cdf(h, 0.0)).rename("prob_up")

    def price_quantiles(self, h: int, close: pd.Series | float) -> pd.DataFrame:
        """Price-level quantiles ``close * exp(q)``; columns are the quantile levels."""
        if isinstance(close, pd.Series):
            close = close.reindex(self.origins).to_numpy(dtype=float)
        base = np.broadcast_to(np.asarray(close, dtype=float), (len(self.origins),))
        return pd.DataFrame(base[:, None] * np.exp(self.hslice(h)), index=self.origins, columns=QUANTILE_LEVELS)

    # ---- manipulation ----------------------------------------------------------------

    def select(self, origins: Iterable[Any]) -> "ForecastSet":
        """Subset to the given origins (those not present are ignored), in time order."""
        keep = self.origins.isin(utc_index(list(origins)) if not isinstance(origins, pd.DatetimeIndex) else origins)
        return ForecastSet(self.model, self.origins[keep], self.q[keep], self.horizons)

    def renamed(self, model: str) -> "ForecastSet":
        return ForecastSet(model, self.origins, self.q, self.horizons)

    @staticmethod
    def empty(model: str, horizons: tuple[int, ...] = HORIZONS) -> "ForecastSet":
        return ForecastSet(model, utc_index([]), np.empty((0, len(horizons), N_LEVELS)), horizons)

    @staticmethod
    def nan(model: str, origins: pd.DatetimeIndex, horizons: tuple[int, ...] = HORIZONS) -> "ForecastSet":
        """A forecast set with no forecasts (all NaN) for the given origins."""
        return ForecastSet(model, origins, np.full((len(origins), len(horizons), N_LEVELS), np.nan), horizons)

    @staticmethod
    def concat(parts: Sequence["ForecastSet"]) -> "ForecastSet":
        """Stack forecast sets of one model; on duplicate origins the later part wins."""
        parts = [p for p in parts if p is not None]
        if not parts:
            raise ContractError("ForecastSet.concat needs at least one part")
        model, horizons = parts[0].model, parts[0].horizons
        if any(p.horizons != horizons for p in parts):
            raise ContractError("cannot concat forecast sets with different horizons")
        origins = np.concatenate([p.origins.asi8 for p in parts])
        q = np.concatenate([p.q for p in parts], axis=0)
        order = np.argsort(origins, kind="stable")
        origins, q = origins[order], q[order]
        last = np.r_[origins[1:] != origins[:-1], True] if len(origins) else np.array([], dtype=bool)
        return ForecastSet(model, utc_index(origins[last]), q[last], horizons)

    # ---- persistence -----------------------------------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """Long table with one row per (origin, horizon) and one column per quantile level."""
        n, k = len(self.origins), len(self.horizons)
        frame = pd.DataFrame(self.q.reshape(n * k, N_LEVELS), columns=_q_columns())
        frame.insert(0, "horizon", np.tile(np.asarray(self.horizons, dtype=np.int64), n))
        frame.insert(0, "origin", np.repeat(self.origins, k))
        return frame

    @staticmethod
    def from_frame(frame: pd.DataFrame, model: str) -> "ForecastSet":
        """Inverse of :meth:`to_frame`."""
        frame = frame.sort_values(["origin", "horizon"], kind="stable")
        horizons = tuple(sorted(int(h) for h in frame["horizon"].unique()))
        origins = utc_index(frame["origin"].unique())
        if len(frame) != len(origins) * len(horizons):
            raise ContractError("frame must have every horizon for every origin")
        q = frame[_q_columns()].to_numpy(dtype=float).reshape(len(origins), len(horizons), N_LEVELS)
        return ForecastSet(model, origins, q, horizons)


# --------------------------------------------------------------------------------------
# Forecaster protocol
# --------------------------------------------------------------------------------------


@runtime_checkable
class Forecaster(Protocol):
    """A model that turns a :class:`Dataset` into quantile forecasts.

    Rules every implementation must follow
    --------------------------------------
    1. **No look-ahead in fit.**  ``fit(ds, train_end)`` may read only rows with index
       ``<= train_end``.  A horizon-``h`` label ``y[s, h]`` may be used only if it was fully
       realized by ``train_end`` (row position of ``s`` plus ``h`` is at most the position of
       ``train_end``).  ``ds`` can contain later rows; they must not influence the fit.
    2. **No look-ahead in predict.**  The forecast for origin ``t`` may read only rows with
       index ``<= t`` of the ``ds`` passed to ``predict``, plus fitted state.  ``origins`` is a
       subset of ``ds.index``; several origins are predicted in one call.
    3. **predict may receive a different Dataset than fit** (longer, or with bars anchored at
       another hour).  Keep no per-row state from fit; recompute filters from the ``ds`` given
       to predict.
    4. **Deterministic.**  Same inputs give the same outputs (fix seeds, single-threaded
       numerics), so caching and the look-ahead checks work.
    5. **Missing forecasts are NaN, not errors.**  If an (origin, horizon) cannot be forecast
       (too little history, a required input is missing), return an all-NaN slice.  ``fit``
       raises :class:`InsufficientData` if it cannot fit at all.
    6. **Output** covers every horizon in :data:`HORIZONS` on :data:`QUANTILE_LEVELS`, in
       log-return units, non-decreasing in the level.
    7. **Picklable and self-contained**, with no module-level mutable state: the backtest
       runs fit/predict blocks in worker processes.  Use one thread inside a forecaster
       (LightGBM ``num_threads=1``): the engine parallelises across blocks instead.
    8. **Native-runtime isolation.**  PyTorch and LightGBM each ship their own OpenMP runtime
       and crash or deadlock when both run in one process (verified on this machine).  A
       forecaster that needs PyTorch sets the class attribute ``isolated = True`` and imports
       torch lazily, inside ``fit``/``predict`` only.  Whoever runs forecasters (the backtest
       engine, the live pipeline) must run every ``isolated`` forecaster in a dedicated
       process that never imports LightGBM, and must never import torch anywhere else.

    ``candle.testing.assert_no_lookahead`` checks rules 1, 2 and 4 mechanically; every
    forecaster's tests must call it.
    """

    #: Unique snake_case key, e.g. ``"garch"``.
    name: str
    #: Bump whenever the algorithm changes; cached backtest forecasts are keyed on it.
    version: str
    # Optional class attribute ``isolated: bool`` (default False when absent): see rule 8.
    # Read it with ``getattr(forecaster, "isolated", False)``.

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> "Forecaster": ...

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet: ...
