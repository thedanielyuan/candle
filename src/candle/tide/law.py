"""Tide's conditional distribution of the close and the two path extremes.

Learn a sign tilt under price reflection symmetry and a separate size coordinate
on log high-to-low distance. Training paths are measured in their own predicted
size units. At issue time the two sign masses change and *the same rescaled paths*
supply both the closing quantiles and the two barrier probabilities. No Gaussian
tails, independence assumption between the two touches or fitted model mixture.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from candle.core import utc_timestamp
from candle.data.validate import iso
from .frame import BARRIERS, HOUR, Panel, calendar

MODEL = "tide_v1"
WARNING = .20
EITHER = .50
CALL = .60
CHECKPOINTS = {4: (1, 2)}


@dataclass(frozen=True)
class Design:
    impulse: pd.DataFrame
    environment: pd.DataFrame

    def valid(self) -> pd.Series:
        return (np.isfinite(self.impulse).all(axis=1) & np.isfinite(self.environment).all(axis=1))


def design(panel: Panel, hours: int) -> Design:
    x = panel.impulse.filter(regex="^(?!rotation)")
    environment = pd.concat([panel.environment, calendar(x.index, hours)], axis=1)
    if hours >= 168:
        x = panel.impulse.filter(regex="^rotation")
    elif hours == 24:
        prefix = "btc" if panel.asset == "btc" else "alt"
        x = x.filter(regex=f"^{prefix}_(pulse|z)")
    if hours <= 24:
        # Compare the coming window with that same slot in each of the last
        # twelve UTC weeks. The newest input is at least 144 hours old.
        relative = environment.btc_range1 - environment.btc_range24
        window = relative.rolling(hours).mean()
        slots = pd.concat([window.shift(168 * k - hours) for k in range(1, 13)], axis=1)
        environment["seasonal"] = slots.mean(axis=1).where(slots.count(axis=1) >= 6)
        # Falling and rising markets of the same amplitude need not have the
        # same subsequent volatility.
        signed = panel.impulse.filter(regex="^(btc|alt)_z(1|4|24)$")
        environment = pd.concat([environment, signed], axis=1)
        # The same displacement can mean different things in thin trading and
        # during the US session. Center exposures at typical calendar fractions.
        keys = ("position", "vwap", "z1", "pulse4", "pulse24", "flow", "flow4")
        g = panel.impulse[[f"{asset}_{k}" for asset in ("btc", "alt") for k in keys]]
        factors = {"weekend": environment.weekend - 2 / 7}
        if hours < 24:
            factors["us"] = environment.us_session - 5 / 24
        effects = [g.mul(v, axis=0).add_prefix(f"context_{k}_") for k, v in factors.items()]
        x = pd.concat([x, *effects], axis=1)
    return Design(x, environment)


@dataclass(frozen=True)
class Projection:
    columns: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    intercept: float

    def __call__(self, x: pd.DataFrame) -> np.ndarray:
        if tuple(x.columns) != self.columns:
            raise ValueError("Inconsistent Tide feature specification")
        z = (x.to_numpy() - self.center) / self.scale
        return np.clip(z, -4., 4.) @ self.beta + self.intercept


def _project(x: pd.DataFrame, y: np.ndarray, penalty: float, *, odd: bool) -> Projection:
    """Ridge with normalized loss. Odd signals must change sign under reflection."""
    values = x.to_numpy(dtype=float)
    center = np.zeros(values.shape[1]) if odd else values.mean(axis=0)
    norm = np.sqrt(np.mean((values - center) ** 2, axis=0))
    norm[norm < 1e-7] = 1.
    z = np.clip((values - center) / norm, -4., 4.)
    offset = 0. if odd else float(y.mean())
    # Center again after clipping so the unpenalized intercept has zero residual.
    means = np.zeros_like(center) if odd else z.mean(axis=0)
    z -= means
    regularization = np.where(x.columns.str.startswith("context_"), 3., 1.)
    gram = z.T @ z + np.diag(regularization * (len(y) * penalty))
    beta = np.linalg.solve(gram, z.T @ (y - offset))
    return Projection(tuple(x.columns), center, norm, beta, float(offset - means @ beta))


@dataclass(frozen=True)
class Paths:
    # Sorted marginals of one empirical joint path law, sufficient for our queries.
    magnitude: np.ndarray
    rise: np.ndarray
    fall: np.ndarray
    either: np.ndarray

    @classmethod
    def measure(cls, paths: pd.DataFrame, size: np.ndarray, barrier: float) -> Paths:
        close, rise, fall = (np.abs(paths[k].to_numpy()) / size for k in ("end", "peak", "trough"))
        # Compute the union on paired paths *before* sorting. A whipsaw counts once.
        either = np.maximum(rise / np.log1p(barrier), fall / -np.log1p(-barrier))
        return cls(*(np.sort(v) for v in (close, rise, fall, either)))

    def quantile(self, level: np.ndarray) -> np.ndarray:
        # Anchor the boundary between the sign halves at return zero.
        return np.interp(level, np.linspace(0., 1., len(self.magnitude) + 1), np.r_[0., self.magnitude])

    def touch(self, level: np.ndarray, side: str) -> np.ndarray:
        v = {"pump": self.rise, "dump": self.fall, "either": self.either}[side]
        return 1 - np.searchsorted(v, level * (1 - 1e-13), side="left") / len(v)


@dataclass(frozen=True)
class Law:
    asset: str
    hours: int
    first: str
    last: str
    last_outcome: str
    n: int
    tilt: Projection
    size: Projection
    positive: Paths
    negative: Paths
    baseline_up: float
    baseline_pump: float
    baseline_dump: float
    baseline_either: float
    checkpoints: dict[int, tuple[Paths, Paths]]

    def coordinates(self, design: Design, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        eta = self.tilt(design.impulse.loc[origins])
        scale = np.exp(self.size(design.environment.loc[origins]))
        if not np.isfinite(eta).all() or not (np.isfinite(scale) & (scale > 0)).all():
            raise ValueError("Missing or invalid Tide state at a requested origin")
        # Map the fitted signed expectation to (0, 1), preserving its slope at zero.
        return expit(2 * eta).clip(1e-8, 1 - 1e-8), scale

    def quantiles(self, p: np.ndarray, size: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """Log returns for each probability level, ordered by construction."""
        u = (levels[None, :] - 1.) + p[:, None]
        below = -self.negative.quantile(-u / (1. - p[:, None]))
        above = self.positive.quantile(u / p[:, None])
        return size[:, None] * np.where(u < 0, below, above)

    def predict(self, panel: Panel, design: Design, origins: pd.DatetimeIndex) -> pd.DataFrame:
        if panel.asset != self.asset or (origins <= utc_timestamp(self.last_outcome)).any():
            raise ValueError("Tide forecasts need the fitted asset and strictly later forecast origins")
        p, size = self.coordinates(design, origins)
        barrier = BARRIERS[self.hours]
        anchor = panel.price.loc[origins].to_numpy()
        if not (np.isfinite(anchor) & (anchor > 0)).all():
            raise ValueError("Missing price at Tide forecast origin")
        price = anchor if self.asset == "btc" else np.full(len(p), 100.)
        q = self.quantiles(p, size, np.array([.025, .1, .5, .9, .975]))
        lo95, lo, mid, hi, hi95 = (price[:, None] * np.exp(q)).T
        out = pd.DataFrame({
            "price": price, "median": mid, "lo_80": lo, "hi_80": hi, "lo_95": lo95, "hi_95": hi95,
            "prob_up": p, "baseline_up": self.baseline_up, "baseline_pump": self.baseline_pump,
            "baseline_dump": self.baseline_dump, "baseline_either": self.baseline_either,
            "signal": np.where(p >= CALL, "Up", np.where(1 - p >= CALL, "Down", "No clear signal"))
                      if self.hours <= 4 else "No clear signal",
        }, index=origins)
        for side, distance in (("pump", np.log1p(barrier)), ("dump", -np.log1p(-barrier)), ("either", 1.)):
            level = distance / size
            prob = p * self.positive.touch(level, side) + (1 - p) * self.negative.touch(level, side)
            out["prob_" + side] = prob
            out["warn_" + side] = prob >= (EITHER if side == "either" else WARNING)
            for elapsed, (positive, negative) in self.checkpoints.items():
                out[f"prob_{side}_by_{elapsed}h"] = (
                    p * positive.touch(level, side) + (1 - p) * negative.touch(level, side)
                )
        return out


def events(paths: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Touching the level counts. Allow for roundoff in ratios and logarithms."""
    barrier = BARRIERS[hours]
    return pd.DataFrame({
        "pump": paths.peak >= np.log1p(barrier) - 1e-14,
        "dump": paths.trough <= np.log1p(-barrier) + 1e-14,
    })


def fit(panel: Panel, hours: int, cutoff, *, features: Design | None = None) -> Law:
    """Strict purge by the time of the last outcome, never just the row's origin."""
    state = features if features is not None else design(panel, hours)
    paths = panel.paths(hours)
    eligible = paths.index + hours * HOUR < utc_timestamp(cutoff)
    paths = paths.loc[eligible & state.valid()].dropna()
    if len(paths) < 24 * 180:
        raise ValueError("Insufficient training history for Tide")
    x = state.impulse.loc[paths.index]
    env = state.environment.loc[paths.index]
    higher = (paths.end > 0).to_numpy()
    if min(higher.sum(), (~higher).sum()) < 100:
        raise ValueError("Tide needs examples of both price directions")
    tilt = _project(x, 2. * higher - 1., {1: .5, 4: .5, 24: 1., 168: 10., 720: 25.}[hours], odd=True)
    distance = (paths.peak - paths.trough).to_numpy()
    size = _project(env, np.log(distance.clip(min=1e-6)), .05, odd=False)
    units = np.exp(size(env))
    labels = events(paths, hours)
    # At earlier deadlines use prefixes of the very same paths, with the same
    # sign labels, full-window size units and barrier. Thus cumulative touch
    # probabilities cannot decrease or exceed their final-window probability.
    checkpoints = {}
    for elapsed in CHECKPOINTS.get(hours, ()):
        prefix = panel.paths(elapsed).loc[paths.index]
        checkpoints[elapsed] = (Paths.measure(prefix[higher], units[higher], BARRIERS[hours]),
                                Paths.measure(prefix[~higher], units[~higher], BARRIERS[hours]))
    return Law(
        panel.asset, hours, iso(paths.index[0]), iso(paths.index[-1]), iso(paths.index[-1] + hours * HOUR),
        len(paths), tilt, size, Paths.measure(paths[higher], units[higher], BARRIERS[hours]),
        Paths.measure(paths[~higher], units[~higher], BARRIERS[hours]),
        float(higher.mean()), float(labels.pump.mean()), float(labels.dump.mean()),
        float((labels.pump | labels.dump).mean()), checkpoints,
    )
