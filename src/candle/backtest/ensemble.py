"""Causal combination of member forecasts, and online recalibration of the result.

The ensemble turns the members' quantile forecasts into the forecast the user gets.  It
reports three stages separately, so the track record shows what each stage adds:

``ens_equal``
    Equal-weight quantile average of the members that have a forecast at the origin.
``ens_weighted``
    Quantile average with weights from each member's trailing CRPS.
``final``
    ``ens_weighted`` after a two-parameter spread calibration fitted to its own track record.

Everything is per horizon and causal: a state fitted ``as_of = T`` uses the pair (origin
``s``, horizon ``h``) only if it was fully realized by ``T``, i.e. ``ds.pos(s) + h <= ds.pos(T)``.
The same functions serve the walk-forward backtest (:func:`run`) and the live forecast
(:func:`fit_state` then :func:`apply_state`).

Combination
    ``q_ens(level) = sum_m w_m q_m(level)`` (quantile averaging).  It keeps the shape of the
    members' distributions and cannot cross quantiles.  A member with no forecast at an origin
    is dropped there and the other weights are renormalised; with no member the slice is NaN.
    Benchmarks (:data:`candle.core.BASELINES`), challengers (:data:`candle.core.CHALLENGERS`)
    and the ensemble's own outputs (:data:`OUTPUTS`) are never members: forecast sets with those
    names are ignored.

Performance weights (``ens_weighted``)
    For horizon ``h`` at the state date, take the last ``weight_window`` realized origins on
    which all compared members have forecasts and each member's mean CRPS ``L_m`` there.  Then
    ``w_perf ∝ exp(-eta_eff (L_m - L_best) / L_best)``, blended with equal weights:
    ``w = (1 - shrink) w_perf + shrink / k`` over the ``k`` compared members.  A member with
    fewer than ``min_scored`` realized forecasts among the last ``weight_window`` realized
    origins is not compared and gets the equal share ``1 / M``; the compared members share
    the rest.

    ``eta_eff = eta * sqrt(n_eff / 730)`` with ``n_eff = n / h`` for a window of ``n``
    origins: at 7 and 30 days the realized outcomes overlap, so the window holds only about
    ``n / h`` independent outcomes and a CRPS gap is correspondingly noisier.  Scaling by
    ``sqrt(n_eff)`` makes the weights respond to how *significant* a gap is, not to its size
    alone.  With a full 730-origin window this is exactly ``eta`` at one day, ``eta / sqrt(7)``
    at 7 days and ``eta / sqrt(30)`` at 30 days; a short early window is tempered further.

    Defaults ``eta = 60``, ``shrink = 0.1`` (chosen by experiment): at one day a member 5%
    worse in CRPS keeps ``exp(-3) = 5%`` of the best member's performance weight (a total
    weight of about 0.09 with two members, 0.03 with six), while members 0.3% apart stay at
    about 0.54 / 0.46.  On the synthetic data the 730-day gap between near-identical members
    wanders by about +-0.3%, so such members stay near equal; a member with 3x the right
    volatility ends at or near the floor at every horizon.  ``shrink`` keeps that floor under every
    compared member, so a member that recovers is not ignored forever and noise never puts
    all the weight on one model.

Spread calibration (``final``)
    With ``m`` the forecast median, ``q'(level) = m + s_lo (q(level) - m)`` below the median
    and ``m + s_hi (q(level) - m)`` above it.  ``(s_lo, s_hi)`` minimise the mean pinball loss
    of the transformed ``ens_weighted`` forecasts over the last ``calib_window`` realized
    origins, where those past forecasts are the ones the ensemble really issued at the time
    (combined with the weights of the state then in force).  The loss separates into the
    levels below and above the median, so each factor is a one-dimensional convex problem,
    solved on a log-spaced grid over ``calib_bounds`` with parabolic refinement.  The optimum
    is then shrunk towards 1 in log space by ``n_eff / (n_eff + calib_prior_n)`` with
    ``n_eff = n / h``, so thin evidence moves it little; with fewer than ``min_scored``
    realized forecasts the factors are 1.  Scaling about the median preserves quantile order.

    ``calib_prior_n = 60`` acts like a prior standard deviation of about 0.15 on each log
    factor (a model misjudging its width by up to ~15%).  A full window keeps 96% of the
    estimated log correction at one day, 78% at 7 days and 45% at 30 days (about 49
    independent outcomes); at 30 days with the minimum 180 origins (6 outcomes) it keeps
    9%.  In experiments on the synthetic GARCH data a prior of 0 made well-scaled members
    worse at 30 days (+0.6% CRPS on average over five seeds, +2.2% at worst), while a prior
    of 40 closed only about a third of the 80%-coverage gap of too-narrow members there.

    Why only two parameters: the effective sample at long horizons is small (four years of
    30-day outcomes are about 49 independent observations), and a free-form correction
    (per-level, isotonic or conformal) would fit the noise of those few outcomes.  Two
    factors capture what matters most, too narrow or too wide on each side, and are
    estimable from little data.

Refresh schedule
    States are refreshed at every ``update_every``-th origin of the union of member origins,
    starting with the first (by default every origin, as a daily live refit would).
    :func:`fit_state` replays this schedule up to its ``as_of`` to reconstruct the forecasts
    the ensemble issued in the past, so a state fitted at a refresh date equals the state
    :func:`run` used there.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import (
    BASELINES,
    CHALLENGERS,
    N_LEVELS,
    QUANTILE_LEVELS,
    ContractError,
    Dataset,
    ForecastSet,
    level_index,
    pinball_loss,
    utc_index,
    utc_timestamp,
)

__all__ = [
    "ENS_EQUAL",
    "ENS_WEIGHTED",
    "FINAL",
    "OUTPUTS",
    "EnsembleConfig",
    "HorizonState",
    "EnsembleState",
    "EnsembleRun",
    "fit_state",
    "apply_state",
    "member_weights",
    "run",
    "history_frame",
]

log = logging.getLogger("candle.ensemble")

ENS_EQUAL = "ens_equal"
ENS_WEIGHTED = "ens_weighted"
FINAL = "final"
#: Names of the forecast sets the ensemble produces, in order of refinement.
OUTPUTS: tuple[str, ...] = (ENS_EQUAL, ENS_WEIGHTED, FINAL)
#: Forecast sets that are ignored when passed as members: benchmarks, challengers (scored in
#: the tournament but never combined), and the ensemble's own outputs (so a pipeline may pass
#: one dict holding every forecast set).
_NOT_MEMBERS = frozenset(BASELINES) | frozenset(CHALLENGERS) | frozenset(OUTPUTS)

#: Version of the :meth:`EnsembleState.to_dict` layout.
STATE_FORMAT = 1

#: ``EnsembleConfig.eta`` is the sharpness for a CRPS gap measured on this many independent
#: outcomes (two years of daily outcomes); with fewer it is scaled down (see ``_effective_eta``).
_ETA_REFERENCE_N = 730

_MEDIAN = level_index(0.5)
_LOWER_LEVELS = QUANTILE_LEVELS[:_MEDIAN]
_UPPER_LEVELS = QUANTILE_LEVELS[_MEDIAN + 1 :]
#: Candidate spread factors per side, log-spaced over ``calib_bounds`` (odd, so 1 is on the
#: grid for symmetric bounds); parabolic refinement makes the resolution far finer than the
#: statistical noise of the estimate.
_SPREAD_GRID_POINTS = 121
#: Origins per block when scoring spread factors (bounds peak memory to a few tens of MB).
_SPREAD_CHUNK = 128


# --------------------------------------------------------------------------------------
# Configuration and state
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EnsembleConfig:
    """Every tunable of the ensemble; the module docstring explains the defaults."""

    #: Refresh the state every this many origins (of the union of member origins).  Daily (1)
    #: makes the backtest replay exactly what a daily live refit does, and costs ~1 s per
    #: 2,000 origins; a larger value trades that parity for speed.
    update_every: int = 1
    #: Realized origins over which members' CRPS are compared.
    weight_window: int = 730
    #: Fewest realized forecasts for a member to be compared, and for calibration to be fitted.
    min_scored: int = 180
    #: Sharpness of performance weighting for a gap measured on 730 independent outcomes
    #: (scaled by ``sqrt(n_eff / 730)`` for the actual window, see the module docstring).
    eta: float = 60.0
    #: Share of equal weight blended into the performance weights of compared members.
    shrink: float = 0.1
    #: Realized origins over which the spread factors are fitted.
    calib_window: int = 1460
    #: Lower and upper bound of each spread factor.
    calib_bounds: tuple[float, float] = (0.5, 2.0)
    #: Strength, in effective (independent) observations, of the pull of the factors towards 1.
    calib_prior_n: float = 60.0

    def __post_init__(self) -> None:
        for name in ("update_every", "weight_window", "min_scored", "calib_window"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"EnsembleConfig.{name} must be a positive integer, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.min_scored > min(self.weight_window, self.calib_window):
            raise ValueError(
                f"EnsembleConfig.min_scored ({self.min_scored}) exceeds weight_window "
                f"({self.weight_window}) or calib_window ({self.calib_window}): nothing could ever be scored"
            )
        if not (math.isfinite(self.eta) and self.eta >= 0.0):
            raise ValueError(f"EnsembleConfig.eta must be finite and >= 0, got {self.eta!r}")
        if not 0.0 <= self.shrink <= 1.0:
            raise ValueError(f"EnsembleConfig.shrink must be in [0, 1], got {self.shrink!r}")
        lo, hi = (float(x) for x in self.calib_bounds)
        if not (0.0 < lo < 1.0 < hi and math.isfinite(hi)):
            raise ValueError(f"EnsembleConfig.calib_bounds must satisfy 0 < lo < 1 < hi, got {self.calib_bounds!r}")
        object.__setattr__(self, "calib_bounds", (lo, hi))
        if not (math.isfinite(self.calib_prior_n) and self.calib_prior_n >= 0.0):
            raise ValueError(f"EnsembleConfig.calib_prior_n must be finite and >= 0, got {self.calib_prior_n!r}")
        object.__setattr__(self, "eta", float(self.eta))
        object.__setattr__(self, "shrink", float(self.shrink))
        object.__setattr__(self, "calib_prior_n", float(self.calib_prior_n))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation."""
        d = asdict(self)
        d["calib_bounds"] = list(self.calib_bounds)
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "EnsembleConfig":
        """Inverse of :meth:`to_dict`."""
        return EnsembleConfig(**{**d, "calib_bounds": tuple(d["calib_bounds"])})


@dataclass(frozen=True)
class HorizonState:
    """What the ensemble learned about one horizon as of the state date.

    ``weights``
        Member -> weight; sums to 1 over the state's members.  At an origin where some members
        have no forecast the weights of the others are renormalised.
    ``crps``
        Member -> mean CRPS over the common comparison window, ``None`` if the member was not
        compared (too few realized forecasts, or fewer than two members to compare).
    ``n_scored``
        Member -> realized forecasts among the last ``weight_window`` realized origins.
    ``n_window``
        Origins in the common comparison window (0 when no comparison was made).
    ``s_lo``, ``s_hi``
        Spread factors applied below and above the median.
    ``s_lo_raw``, ``s_hi_raw``
        The pinball-loss optimum before shrinkage towards 1 (1 when not fitted).
    ``n_calib``
        Realized ``ens_weighted`` forecasts in the calibration window.
    """

    weights: dict[str, float]
    crps: dict[str, float | None]
    n_scored: dict[str, int]
    n_window: int
    s_lo: float
    s_hi: float
    s_lo_raw: float
    s_hi_raw: float
    n_calib: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "HorizonState":
        return HorizonState(
            weights={str(k): float(v) for k, v in d["weights"].items()},
            crps={str(k): (None if v is None else float(v)) for k, v in d["crps"].items()},
            n_scored={str(k): int(v) for k, v in d["n_scored"].items()},
            n_window=int(d["n_window"]),
            s_lo=float(d["s_lo"]),
            s_hi=float(d["s_hi"]),
            s_lo_raw=float(d["s_lo_raw"]),
            s_hi_raw=float(d["s_hi_raw"]),
            n_calib=int(d["n_calib"]),
        )


@dataclass(frozen=True)
class EnsembleState:
    """Everything needed to combine and calibrate member forecasts, fitted as of ``as_of``.

    Built by :func:`fit_state` (or by :func:`run` at each refresh), applied by
    :func:`apply_state`.  ``to_dict`` / ``from_dict`` round-trip through ``json``.
    """

    as_of: pd.Timestamp
    members: tuple[str, ...]
    by_horizon: dict[int, HorizonState]
    config: EnsembleConfig

    def __post_init__(self) -> None:
        object.__setattr__(self, "as_of", utc_timestamp(self.as_of))
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "by_horizon", {int(h): hs for h, hs in self.by_horizon.items()})
        for h, hs in self.by_horizon.items():
            if set(hs.weights) != set(self.members):
                raise ContractError(f"EnsembleState: horizon {h} weights cover {sorted(hs.weights)}, members are {list(self.members)}")

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted(self.by_horizon))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation (string keys, ISO timestamp, no NaN)."""
        return {
            "format": STATE_FORMAT,
            "as_of": self.as_of.isoformat(),
            "members": list(self.members),
            "config": self.config.to_dict(),
            "by_horizon": {str(h): self.by_horizon[h].to_dict() for h in self.horizons},
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "EnsembleState":
        """Inverse of :meth:`to_dict`."""
        if d.get("format") != STATE_FORMAT:
            raise ContractError(f"EnsembleState format {d.get('format')!r} is not supported (expected {STATE_FORMAT})")
        return EnsembleState(
            as_of=utc_timestamp(d["as_of"]),
            members=tuple(d["members"]),
            by_horizon={int(h): HorizonState.from_dict(v) for h, v in d["by_horizon"].items()},
            config=EnsembleConfig.from_dict(d["config"]),
        )


@dataclass(frozen=True, eq=False)
class EnsembleRun:
    """Result of the causal walk over history.

    ``forecasts``
        ``ens_equal``, ``ens_weighted`` and ``final`` on the union of member origins.
    ``states``
        Every state used, in time order; origin ``t`` was forecast with the last state whose
        ``as_of <= t``.
    ``history``
        The states as a tidy frame (see :func:`history_frame`), for the report.
    """

    forecasts: dict[str, ForecastSet]
    states: tuple[EnsembleState, ...]
    history: pd.DataFrame

    @property
    def latest(self) -> EnsembleState:
        """The most recent state (the one to persist for live use)."""
        return self.states[-1]


def history_frame(states: Sequence[EnsembleState]) -> pd.DataFrame:
    """States as a tidy frame: one row per (as_of, horizon, member, parameter).

    Member-level parameters: ``weight``, ``crps`` (NaN when not compared) and ``n_scored``.
    Horizon-level parameters, with ``member == ""``: ``s_lo``, ``s_hi``, ``s_lo_raw``,
    ``s_hi_raw``, ``n_calib`` and ``n_window``.  ``value`` is float.
    """
    records: list[tuple[pd.Timestamp, int, str, str, float]] = []
    for st in states:
        for h in st.horizons:
            hs = st.by_horizon[h]
            for m in st.members:
                crps = hs.crps[m]
                records.append((st.as_of, h, m, "weight", hs.weights[m]))
                records.append((st.as_of, h, m, "crps", math.nan if crps is None else crps))
                records.append((st.as_of, h, m, "n_scored", float(hs.n_scored[m])))
            for p in ("s_lo", "s_hi", "s_lo_raw", "s_hi_raw", "n_calib", "n_window"):
                records.append((st.as_of, h, "", p, float(getattr(hs, p))))
    frame = pd.DataFrame.from_records(records, columns=["as_of", "horizon", "member", "parameter", "value"])
    frame["as_of"] = utc_index(frame["as_of"])
    frame["horizon"] = frame["horizon"].astype(np.int64)
    frame["value"] = frame["value"].astype(np.float64)
    return frame


# --------------------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------------------


def fit_state(
    members: Mapping[str, ForecastSet], ds: Dataset, as_of: Any, config: EnsembleConfig = EnsembleConfig()
) -> EnsembleState:
    """Fit weights and spread factors from pairs realized by ``as_of``.

    ``members`` maps model name to forecasts (origins may differ between members and may
    extend past ``as_of``; NaN slices are allowed; benchmark names are ignored).  ``ds``
    supplies outcomes and must contain ``as_of`` and every member origin up to it.  Only
    pairs with ``ds.pos(s) + h <= ds.pos(as_of)`` are used, whatever ``ds`` holds later.
    """
    t = utc_timestamp(as_of)
    loc = ds.index.get_indexer([t])[0]
    if loc < 0:
        raise ContractError(f"as_of {t} is not a row of the dataset")
    panel = _Panel.build(members, until=t)
    pos = _positions(panel.origins, ds)
    schedule = np.arange(0, len(pos), config.update_every)
    grid = _spread_grid(config.calib_bounds)
    weight_fits: dict[int, _WeightFit] = {}
    spread_fits: dict[int, _SpreadFit] = {}
    for j, h in enumerate(panel.horizons):
        q, avail = panel.horizon(j)
        realize = pos + h
        y = np.where(realize <= loc, _outcomes(ds, pos, h), np.nan)
        loss = _member_losses(q, y)
        weighted = _weighted_path(q, avail, loss, realize, pos, schedule, h, config)[1]
        weight_fits[h] = _fit_weights(loss, realize, loc, h, config)
        rows = np.flatnonzero(np.isfinite(weighted[:, 0]) & np.isfinite(y))[-config.calib_window :]
        lo, hi = _spread_losses(weighted[rows], y[rows], grid)
        spread_fits[h] = _fit_spread(lo, hi, h, grid, config)
    state = _make_state(t, panel.names, weight_fits, spread_fits, config)
    log.debug("fitted ensemble state as of %s for members %s", t, list(panel.names))
    return state


def apply_state(state: EnsembleState, members: Mapping[str, ForecastSet]) -> dict[str, ForecastSet]:
    """Combine and calibrate member forecasts with a fitted state.

    Returns ``ens_equal``, ``ens_weighted`` and ``final`` for the union of member origins.
    Members absent from ``members`` (or without a forecast at an origin) are dropped and the
    remaining weights renormalised.  A member the state has never seen gets the equal share
    ``1 / M`` of ``M`` members in all, exactly as a member without enough history would.
    """
    panel = _Panel.build(members)
    if panel.horizons != state.horizons:
        raise ContractError(f"member horizons {panel.horizons} do not match the state's horizons {state.horizons}")
    unknown = [m for m in panel.names if m not in state.members]
    if unknown:
        log.warning("members %s are unknown to the ensemble state of %s; they get the equal share", unknown, state.as_of)
    n = len(panel.origins)
    out = {name: np.full((n, len(panel.horizons), N_LEVELS), np.nan) for name in OUTPUTS}
    for j, h in enumerate(panel.horizons):
        q, avail = panel.horizon(j)
        hs = state.by_horizon[h]
        weights = member_weights(state, h, panel.names)
        w = np.array([weights[m] for m in panel.names])
        out[ENS_EQUAL][:, j] = _combine(q, avail, np.ones_like(avail, dtype=float))
        weighted = _combine(q, avail, np.broadcast_to(w[:, None], avail.shape))
        out[ENS_WEIGHTED][:, j] = weighted
        out[FINAL][:, j] = _apply_spread(weighted, np.full(n, hs.s_lo), np.full(n, hs.s_hi))
    return {name: ForecastSet(name, panel.origins, arr, panel.horizons) for name, arr in out.items()}


def member_weights(state: EnsembleState, h: int, members: Sequence[str]) -> dict[str, float]:
    """The weights :func:`apply_state` uses at horizon ``h`` when exactly ``members`` have a
    forecast: the state's weights renormalised over them (summing to 1).

    A member unknown to the state takes the equal share ``1 / M`` of the ``M`` members in all
    before renormalisation; benchmarks and ensemble outputs are ignored.  These are the
    weights to show for today's forecast.
    """
    if int(h) not in state.by_horizon:
        raise ContractError(f"horizon {h} is not in the state's horizons {state.horizons}")
    hs = state.by_horizon[int(h)]
    names = [m for m in members if m not in _NOT_MEMBERS]
    if not names:
        return {}
    n_all = len(state.members) + sum(m not in hs.weights for m in names)
    raw = {m: hs.weights[m] * len(state.members) / n_all if m in hs.weights else 1.0 / n_all for m in names}
    total = sum(raw.values())
    if total <= 0.0:  # only with shrink = 0 and an underflowing exponent; see _combine
        return {m: 1.0 / len(names) for m in names}
    return {m: w / total for m, w in raw.items()}


def run(members: Mapping[str, ForecastSet], ds: Dataset, config: EnsembleConfig = EnsembleConfig()) -> EnsembleRun:
    """The causal walk over history: ensemble forecasts for every member origin.

    The state is refreshed at every ``update_every``-th origin of the union of member origins
    (starting with the first), and origin ``t`` is forecast with the most recent state whose
    ``as_of <= t``.  Every member origin must be a row of ``ds``.
    """
    started = time.perf_counter()
    panel = _Panel.build(members)
    if len(panel.origins) == 0:
        raise ContractError("the ensemble members have no forecast origins")
    pos = _positions(panel.origins, ds)
    n = len(pos)
    schedule = np.arange(0, n, config.update_every)
    block = np.searchsorted(schedule, np.arange(n), side="right") - 1
    grid = _spread_grid(config.calib_bounds)
    out = {name: np.full((n, len(panel.horizons), N_LEVELS), np.nan) for name in OUTPUTS}
    weight_fits: dict[int, list[_WeightFit]] = {}
    spread_fits: dict[int, list[_SpreadFit]] = {}
    for j, h in enumerate(panel.horizons):
        q, avail = panel.horizon(j)
        realize = pos + h
        y = _outcomes(ds, pos, h)
        loss = _member_losses(q, y)
        weight_fits[h], weighted = _weighted_path(q, avail, loss, realize, pos, schedule, h, config)
        out[ENS_EQUAL][:, j] = _combine(q, avail, np.ones_like(avail, dtype=float))
        out[ENS_WEIGHTED][:, j] = weighted

        rows = np.flatnonzero(np.isfinite(weighted[:, 0]) & np.isfinite(y))
        lo, hi = _spread_losses(weighted[rows], y[rows], grid)
        fits = []
        for p in pos[schedule]:
            end = int(np.searchsorted(rows, np.searchsorted(realize, p, side="right")))
            start = max(0, end - config.calib_window)
            fits.append(_fit_spread(lo[start:end], hi[start:end], h, grid, config))
        spread_fits[h] = fits
        s_lo = np.array([f.s_lo for f in fits])[block]
        s_hi = np.array([f.s_hi for f in fits])[block]
        out[FINAL][:, j] = _apply_spread(weighted, s_lo, s_hi)

    states = tuple(
        _make_state(
            panel.origins[k],
            panel.names,
            {h: weight_fits[h][r] for h in panel.horizons},
            {h: spread_fits[h][r] for h in panel.horizons},
            config,
        )
        for r, k in enumerate(schedule)
    )
    forecasts = {name: ForecastSet(name, panel.origins, arr, panel.horizons) for name, arr in out.items()}
    log.info(
        "ensemble run: %d origins, %d members, %d states in %.2fs",
        n, len(panel.names), len(states), time.perf_counter() - started,
    )
    return EnsembleRun(forecasts=forecasts, states=states, history=history_frame(states))


# --------------------------------------------------------------------------------------
# Member panel
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Panel:
    """Member forecasts aligned on the union of their origins (one horizon at a time)."""

    names: tuple[str, ...]
    horizons: tuple[int, ...]
    origins: pd.DatetimeIndex
    rows: tuple[np.ndarray, ...]  # per member: positions of its origins in ``origins``
    qs: tuple[np.ndarray, ...]  # per member: its quantiles, shape (len(rows), H, N_LEVELS)

    @staticmethod
    def build(members: Mapping[str, ForecastSet], until: pd.Timestamp | None = None) -> "_Panel":
        """Align the members (ignoring benchmarks and ensemble outputs); with ``until``, keep
        only origins ``<= until``."""
        if not isinstance(members, Mapping):
            raise TypeError(f"members must be a mapping of name -> ForecastSet, got {type(members).__name__}")
        names = tuple(sorted(m for m in members if m not in _NOT_MEMBERS))
        if not names:
            raise ContractError(
                f"the ensemble needs at least one member besides the benchmarks {BASELINES}, the "
                f"challengers {CHALLENGERS} and its own outputs {OUTPUTS}; got {sorted(members)}"
            )
        for m in names:
            if not isinstance(members[m], ForecastSet):
                raise TypeError(f"member {m!r}: expected a ForecastSet, got {type(members[m]).__name__}")
        horizons = members[names[0]].horizons
        for m in names:
            if members[m].horizons != horizons:
                raise ContractError(
                    f"all members must share horizons: {names[0]!r} has {horizons}, {m!r} has {members[m].horizons}"
                )
        stamps, qs = [], []
        for m in names:
            fs = members[m]
            keep = slice(None) if until is None else slice(0, int(np.searchsorted(fs.origins.asi8, until.value, side="right")))
            stamps.append(fs.origins.asi8[keep])
            qs.append(fs.q[keep])
        union = np.unique(np.concatenate(stamps))
        origins = utc_index(union)
        rows = tuple(np.searchsorted(union, s) for s in stamps)
        return _Panel(names, horizons, origins, rows, tuple(qs))

    def horizon(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """Quantiles ``(M, N, N_LEVELS)`` for horizon index ``j`` (NaN where a member has no
        forecast) and the availability mask ``(M, N)``."""
        q = np.full((len(self.names), len(self.origins), N_LEVELS), np.nan)
        for m, (rows, qm) in enumerate(zip(self.rows, self.qs)):
            q[m, rows] = qm[:, j, :]
        return q, np.isfinite(q[:, :, 0])


def _positions(origins: pd.DatetimeIndex, ds: Dataset) -> np.ndarray:
    """Row positions of ``origins`` in ``ds``; every origin must be a row."""
    pos = ds.index.get_indexer(origins)
    missing = pos < 0
    if missing.any():
        raise ContractError(
            f"{int(missing.sum())} member origins are not rows of the dataset "
            f"(first: {origins[missing][0]}; dataset covers {ds.index[0]} .. {ds.index[-1]})"
        )
    return pos.astype(np.int64)


def _outcomes(ds: Dataset, pos: np.ndarray, h: int) -> np.ndarray:
    """``y[s, h]`` for the origins at ``pos`` (NaN where the outcome lies past the dataset)."""
    return ds.target(h).to_numpy(dtype=float)[pos]


def _member_losses(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean pinball loss over the grid per (member, origin); NaN where either is missing."""
    with np.errstate(invalid="ignore"):
        return pinball_loss(q, y[None, :]).mean(axis=-1)


# --------------------------------------------------------------------------------------
# Combination and performance weights
# --------------------------------------------------------------------------------------


def _combine(q: np.ndarray, avail: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted quantile average ``(N, N_LEVELS)`` with weights ``w`` ``(M, N)`` renormalised
    over the members available at each origin; NaN where no member is available.

    If every available member has zero weight (only possible with ``shrink = 0`` and an
    underflowing exponent) the available members are averaged with equal weights.
    """
    w = np.where(avail, w, 0.0)
    mass = w.sum(axis=0)
    starved = (mass <= 0.0) & avail.any(axis=0)
    if starved.any():
        w[:, starved] = avail[:, starved]
        mass = w.sum(axis=0)
    has = mass > 0.0
    share = w / np.where(has, mass, 1.0)
    acc = np.zeros(q.shape[1:])
    for m in range(q.shape[0]):
        acc += share[m][:, None] * np.where(avail[m][:, None], q[m], 0.0)
    acc[~has] = np.nan
    return acc


def _effective_eta(eta: float, n_window: int, h: int) -> float:
    """``eta`` scaled to the evidence: ``eta * sqrt(n_eff / _ETA_REFERENCE_N)``, ``n_eff = n / h``.

    A relative CRPS gap measured on ``n_eff`` independent outcomes has noise proportional to
    ``1 / sqrt(n_eff)``, so scaling the exponent by ``sqrt(n_eff)`` makes the weights respond
    to the significance of a gap rather than to its size alone.
    """
    return eta * math.sqrt(n_window / h / _ETA_REFERENCE_N)


@dataclass(frozen=True)
class _WeightFit:
    weights: np.ndarray  # (M,) sums to 1
    crps: np.ndarray  # (M,) mean CRPS over the common window, NaN if not compared
    n_scored: np.ndarray  # (M,) realized forecasts among the last weight_window realized origins
    n_window: int


def _fit_weights(loss: np.ndarray, realize: np.ndarray, at: int, h: int, config: EnsembleConfig) -> _WeightFit:
    """Member weights for one horizon from pairs realized by row position ``at``.

    ``loss`` ``(M, N)`` is the mean pinball loss per member and origin (NaN: no forecast or no
    outcome); ``realize`` ``(N,)`` the row position at which each origin's outcome is known.
    """
    n_members = loss.shape[0]
    known = int(np.searchsorted(realize, at, side="right"))  # origins [0, known) are realized
    ok = np.isfinite(loss[:, :known])
    realized = np.flatnonzero(ok.any(axis=0))
    n_scored = ok[:, realized[-config.weight_window :]].sum(axis=1)
    compared = [m for m in range(n_members) if n_scored[m] >= config.min_scored]
    window = np.array([], dtype=np.int64)
    while len(compared) >= 2:
        common = realized[ok[np.ix_(compared, realized)].all(axis=0)]
        window = common[-config.weight_window :]
        if len(window) >= config.min_scored:
            break
        # members scored on disjoint stretches: drop the one with the least evidence
        compared.remove(min(compared, key=lambda m: (n_scored[m], m)))
        window = np.array([], dtype=np.int64)

    weights = np.full(n_members, 1.0 / n_members)
    crps = np.full(n_members, np.nan)
    if len(compared) >= 2:
        crps_c = 2.0 * loss[np.ix_(compared, window)].mean(axis=1)
        best = crps_c.min()
        gap = (crps_c - best) / best if best > 0.0 else np.zeros_like(crps_c)
        perf = np.exp(-_effective_eta(config.eta, len(window), h) * gap)
        perf /= perf.sum()
        k = len(compared)
        weights[compared] = ((1.0 - config.shrink) * perf + config.shrink / k) * k / n_members
        crps[compared] = crps_c
    return _WeightFit(weights, crps, n_scored, len(window))


def _weighted_path(
    q: np.ndarray,
    avail: np.ndarray,
    loss: np.ndarray,
    realize: np.ndarray,
    pos: np.ndarray,
    schedule: np.ndarray,
    h: int,
    config: EnsembleConfig,
) -> tuple[list[_WeightFit], np.ndarray]:
    """Weights at each refresh of ``schedule`` and the ``ens_weighted`` forecasts they issued.

    Origin ``i`` is combined with the weights of the last refresh at or before it.
    """
    fits = [_fit_weights(loss, realize, int(pos[k]), h, config) for k in schedule]
    n = q.shape[1]
    if n == 0:
        return fits, np.empty((0, N_LEVELS))
    block = np.searchsorted(schedule, np.arange(n), side="right") - 1
    w = np.stack([f.weights for f in fits], axis=1)[:, block]
    return fits, _combine(q, avail, w)


# --------------------------------------------------------------------------------------
# Spread calibration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _SpreadFit:
    s_lo: float
    s_hi: float
    s_lo_raw: float
    s_hi_raw: float
    n: int


def _spread_grid(bounds: tuple[float, float]) -> np.ndarray:
    """Candidate log spread factors, evenly spaced over the bounds."""
    return np.linspace(math.log(bounds[0]), math.log(bounds[1]), _SPREAD_GRID_POINTS)


def _spread_losses(q: np.ndarray, y: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Summed pinball loss of each origin's rescaled forecast for every candidate factor.

    Returns ``(lower, upper)``, each ``(len(q), len(grid))``: the loss over the levels below
    (above) the median when that side is scaled by ``exp(grid)``.
    """
    s = np.exp(grid)
    med = q[:, _MEDIAN]
    r = y - med
    lower = np.empty((len(q), len(grid)))
    upper = np.empty((len(q), len(grid)))
    for a in range(0, len(q), _SPREAD_CHUNK):
        b = slice(a, a + _SPREAD_CHUNK)
        for cols, tau, out in ((slice(0, _MEDIAN), _LOWER_LEVELS, lower), (slice(_MEDIAN + 1, None), _UPPER_LEVELS, upper)):
            d = q[b, cols] - med[b, None]
            u = r[b, None, None] - d[:, :, None] * s[None, None, :]
            t = tau[None, :, None]
            out[b] = np.maximum(t * u, (t - 1.0) * u).sum(axis=1)
    return lower, upper


def _argmin_log_factor(total: np.ndarray, grid: np.ndarray) -> float:
    """Minimiser of a convex loss sampled on ``grid``, refined by a parabola through the
    best grid point and its neighbours."""
    g = int(np.argmin(total))
    if 0 < g < len(grid) - 1:
        f0, f1, f2 = total[g - 1], total[g], total[g + 1]
        curvature = f0 - 2.0 * f1 + f2
        if curvature > 0.0:
            return float(grid[g] + 0.5 * (f0 - f2) / curvature * (grid[1] - grid[0]))
    return float(grid[g])


def _fit_spread(lower: np.ndarray, upper: np.ndarray, h: int, grid: np.ndarray, config: EnsembleConfig) -> _SpreadFit:
    """Spread factors from the per-origin losses of the calibration window."""
    n = len(lower)
    if n < config.min_scored:
        return _SpreadFit(1.0, 1.0, 1.0, 1.0, n)
    x_lo = _argmin_log_factor(lower.sum(axis=0), grid)
    x_hi = _argmin_log_factor(upper.sum(axis=0), grid)
    n_eff = n / h
    keep = n_eff / (n_eff + config.calib_prior_n)
    return _SpreadFit(math.exp(keep * x_lo), math.exp(keep * x_hi), math.exp(x_lo), math.exp(x_hi), n)


def _apply_spread(q: np.ndarray, s_lo: np.ndarray, s_hi: np.ndarray) -> np.ndarray:
    """Scale each forecast's distance from its median by ``s_lo`` below and ``s_hi`` above."""
    med = q[:, _MEDIAN : _MEDIAN + 1]
    scale = np.empty_like(q)
    scale[:, :_MEDIAN] = s_lo[:, None]
    scale[:, _MEDIAN:] = s_hi[:, None]
    return med + scale * (q - med)


# --------------------------------------------------------------------------------------
# State assembly
# --------------------------------------------------------------------------------------


def _make_state(
    as_of: pd.Timestamp,
    names: tuple[str, ...],
    weight_fits: Mapping[int, _WeightFit],
    spread_fits: Mapping[int, _SpreadFit],
    config: EnsembleConfig,
) -> EnsembleState:
    by_horizon = {}
    for h, wf in weight_fits.items():
        sf = spread_fits[h]
        by_horizon[h] = HorizonState(
            weights={m: float(wf.weights[i]) for i, m in enumerate(names)},
            crps={m: (None if math.isnan(wf.crps[i]) else float(wf.crps[i])) for i, m in enumerate(names)},
            n_scored={m: int(wf.n_scored[i]) for i, m in enumerate(names)},
            n_window=int(wf.n_window),
            s_lo=sf.s_lo,
            s_hi=sf.s_hi,
            s_lo_raw=sf.s_lo_raw,
            s_hi_raw=sf.s_hi_raw,
            n_calib=int(sf.n),
        )
    return EnsembleState(as_of=as_of, members=names, by_horizon=by_horizon, config=config)
