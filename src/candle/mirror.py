"""Mirror, a BTC/USDT closing-price distribution learned from completed spot trades.

Each observed return votes in a grid of buyer pressure versus price response.
It also votes with the opposite sign in the opposite cell. One distribution
per horizon supplies the median, both interval limits and the odds of a rise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .core import check_time_index, utc_timestamp
from .data.validate import iso

MODEL = "mirror_v1"
_HOUR = pd.Timedelta(hours=1)
# Weights on mean hourly log ranges. Longer forecasts use slower measures.
_RANGES = (1, 6, 24, 168, 720)
_WEIGHTS = {
    1:   (0.25, 0.35, 0.20, 0.20, 0.00),
    4:   (0.10, 0.35, 0.30, 0.25, 0.00),
    24:  (0.00, 0.10, 0.35, 0.55, 0.00),
    168: (0.00, 0.00, 0.15, 0.45, 0.40),
    720: (0.00, 0.00, 0.00, 0.25, 0.75),
}
HOURS = tuple(_WEIGHTS)
_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]


def _bars(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Convert exchange open times to UTC closes. Leave outages on the grid."""
    check_time_index(raw.index, what="btc_1h index")
    if not raw.columns.is_unique or not set(_COLUMNS).issubset(raw):
        raise ValueError("Mirror needs Binance BTC/USDT volume, quote volume and taker buys.")
    bars = raw.loc[:origin - _HOUR, _COLUMNS].astype(float)
    if bars.empty or bars.index[-1] + _HOUR != origin:
        raise ValueError(f"Missing hourly close at {iso(origin)}. Run candle update --source btc_1h.")
    if (bars.index.asi8 % _HOUR.value).any():
        raise ValueError("Expected bars aligned to whole UTC hours.")
    bars.index = bars.index + _HOUR
    o, high, low, close, volume, quote, buy = bars.to_numpy().T
    valid = (
        np.isfinite(bars.to_numpy()).all(axis=1)
        & (low > 0) & (low <= np.minimum(o, close)) & (high >= np.maximum(o, close))
        & (volume > 0) & (quote > 0) & (buy >= 0) & (buy <= volume)
        & (quote >= volume * low * (1 - 1e-8)) & (quote <= volume * high * (1 + 1e-8))
    )
    return bars.where(pd.Series(valid, index=bars.index)).asfreq("h")


def _inputs(bars: pd.DataFrame, h: int) -> pd.DataFrame:
    """Information available at the end of each bar, with no forward labels."""
    span = np.log(bars.high / bars.low)
    scale = np.sqrt(h) * sum(
        weight * span.rolling(window).mean()
        for weight, window in zip(_WEIGHTS[h], _RANGES) if weight
    )
    total = bars.volume.rolling(h).sum()
    net = (2 * bars.taker_buy_volume - bars.volume).rolling(h).sum()
    # A single large hour shouldn't count like many independent hours of flow.
    pressure = np.tanh(net / (0.12 * np.sqrt(bars.volume.pow(2).rolling(h).sum())))
    vwap = bars.quote_volume.rolling(h).sum() / total
    travel = np.log(bars.close / bars.open.shift(h - 1))
    distance = np.log(bars.close / vwap)
    path = np.sqrt(span.pow(2).rolling(h).sum()).clip(lower=1e-10)
    response = np.tanh((travel + 2 * distance) / path)
    # The time slot is known at issuance, even if the window spans a weekend.
    middle = bars.index + (h / 2) * _HOUR
    if h < 24:
        slot = middle.hour + 24 * (middle.dayofweek >= 5)
    elif h == 24:
        slot = middle.dayofweek
    else:
        slot = 0
    return pd.DataFrame({
        "pressure": pressure, "response": response, "scale": scale.where(scale > 0), "slot": slot,
    }, index=bars.index)


def _outcomes(close: pd.Series, h: int) -> pd.Series:
    """A missing intermediate close invalidates the entire outcome."""
    intact = close.rolling(h + 1).count().shift(-h).eq(h + 1)
    return np.log(close.shift(-h) / close).where(intact)


def _cells(x: pd.DataFrame) -> np.ndarray:
    """Split each observation across the nearest pressure and response cells."""
    def share(v):
        return np.column_stack([np.maximum(-v, 0), 1 - np.abs(v), np.maximum(v, 0)])

    p = share(x.pressure.to_numpy())
    r = share(x.response.to_numpy())
    return (p[:, :, None] * r[:, None, :]).reshape(len(x), 9)


@dataclass(frozen=True)
class _Distribution:
    season: np.ndarray
    returns: np.ndarray
    cdf: np.ndarray

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Mix cell distributions before inverting, preserving their tail mass."""
        weights = _cells(x)
        zero = np.searchsorted(self.returns, 0, side="right") - 1
        up = (1 - weights @ self.cdf[zero]).clip(0, 1)
        # Batched inverse CDF without materialising a test rows x history matrix.
        levels = np.array([0.1, 0.5, 0.9])
        lo = np.zeros((len(x), len(levels)), dtype=int)
        hi = np.full_like(lo, len(self.returns) - 1)
        while (lo < hi).any():
            mid = (lo + hi) // 2
            below = np.einsum("ijk,ik->ij", self.cdf[mid], weights) < levels
            lo = np.where(below, mid + 1, lo)
            hi = np.where(below, hi, mid)
        unit = x.scale.to_numpy() * self.season[x.slot.to_numpy(dtype=int)]
        return np.column_stack([self.returns[lo] * unit[:, None], up])


def _fit(x: pd.DataFrame, y: np.ndarray, h: int) -> _Distribution:
    """Fit a calendar multiplier and nine paired empirical return distributions."""
    slot = x.slot.to_numpy(dtype=int)
    z = y / x.scale.to_numpy()
    # Limit outliers only when estimating the calendar effect. Keep every tail
    # observation in the return distribution. Unseen slots get a multiplier of 1.
    size = np.minimum(np.abs(z), np.quantile(np.abs(z), 0.95))
    relative = size / size.mean() if size.any() else np.ones_like(size)
    season = (np.bincount(slot, relative, minlength=48) + 48 * h) / (
        np.bincount(slot, minlength=48) + 48 * h
    )
    z = z / season[slot]
    votes = _cells(x)
    outcomes = np.concatenate([z, -z])
    # Reversing both axes of the flattened grid swaps sellers with buyers and
    # price declines with advances. Pool 64 windows of symmetric mass per cell.
    mass = np.vstack([votes, votes[:, ::-1]])
    mass += 64 * h / len(mass)
    order = np.argsort(outcomes)
    cdf = np.cumsum(mass[order], axis=0)
    cdf /= cdf[-1]
    return _Distribution(season, outcomes[order], cdf)


def _predict(
    x: pd.DataFrame, y: pd.Series, h: int, origins: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Use identical monthly fits in historical replay and at the live close."""
    valid = x.notna().all(axis=1)
    usable = valid & y.notna()
    result = pd.DataFrame(index=origins, columns=["lo", "median", "hi", "prob_up"], dtype=float)
    for month, block in result.groupby(pd.Grouper(freq="MS")):
        if block.empty:
            continue
        start = month - pd.DateOffset(years=3 if h < 24 else 6)
        # Even the last training outcome must end a full day before the month.
        train = usable.loc[start:month - (h + 24) * _HOUR]
        fit = train.index[train]
        test = block.index[valid.loc[block.index]]
        if len(fit) < max(180 * 24, 12 * h) or test.empty:
            continue
        dist = _fit(x.loc[fit], y.loc[fit].to_numpy(), h)
        result.loc[test] = dist.predict(x.loc[test])
    return result


def _skill(times: pd.DatetimeIndex, error: np.ndarray, flat: np.ndarray) -> dict[str, Any]:
    """Paired reduction in absolute error, resampling whole Monday–Sunday weeks."""
    skill = float(1 - error.sum() / flat.sum()) if flat.sum() else None
    weeks, groups = np.unique((times - utc_timestamp("1970-01-05")).days // 7, return_inverse=True)
    interval = None
    if skill is not None and len(weeks) >= 20:
        rng = np.random.default_rng(71)
        draws = rng.integers(len(weeks), size=(2000, len(weeks)))
        base = np.bincount(groups, weights=flat)[draws].sum(axis=1)
        model = np.bincount(groups, weights=error)[draws].sum(axis=1)
        valid = base > 0
        interval = np.quantile(1 - model[valid] / base[valid], [0.025, 0.975]).tolist()
    return {"mae_skill": skill, "mae_skill_95": interval}


def _score(pred: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Errors use the same completed windows and are relative to the starting price."""
    paired = pred.join(y.rename("actual")).dropna()
    if paired.empty:
        return {"n": 0, "skipped": len(pred)}
    lo, med, hi, p, actual = paired.to_numpy().T
    rising = actual > 0
    hits = np.where(p == 0.5, 0.5, (p > 0.5) == rising)
    nonflat = actual != 0
    error = np.abs(np.exp(med) - np.exp(actual))
    flat = np.abs(np.expm1(actual))
    return {
        "n": len(paired), "skipped": len(pred) - len(paired),
        "first_origin": iso(paired.index[0]), "last_origin": iso(paired.index[-1]),
        "mae": float(error.mean()), "unchanged_mae": float(flat.mean()),
        **_skill(paired.index, error, flat),
        "coverage_80": float(np.mean((lo <= actual) & (actual <= hi))),
        "width_80": float(np.mean(np.exp(hi) - np.exp(lo))),
        "brier": float(np.mean((p - rising) ** 2)),
        "hit_rate": float(hits[nonflat].mean()) if nonflat.any() else None,
        "always_up": float(rising[nonflat].mean()) if nonflat.any() else None,
        "nonflat": int(nonflat.sum()),
    }


def forecast(
    hourly: pd.DataFrame, *, as_of: Any, backtest_from: Any = None,
) -> dict[str, Any]:
    """Predict from the latest completed hour. Optionally score disjoint earlier windows."""
    origin = utc_timestamp(as_of).floor("h")
    if pd.isna(origin):
        raise ValueError("Invalid forecast time.")
    start = utc_timestamp(backtest_from) if backtest_from is not None else None
    if start is not None and (pd.isna(start) or start != start.floor("h") or start >= origin):
        raise ValueError("Backtest start must be a whole UTC hour before the forecast close.")
    bars = _bars(hourly, origin)
    price = float(bars.close.iloc[-1])
    rows = []
    for h in HOURS:
        x = _inputs(bars, h)
        y = _outcomes(bars.close, h)
        if x.iloc[-1].isna().any():
            raise ValueError(f"Incomplete {h}h inputs. Check recent Binance prices, volume and taker data.")
        origins = bars.index[-1:]
        if start is not None:
            if start < bars.index[0]:
                raise ValueError("Backtest start precedes the first cached close.")
            past = pd.date_range(start, origin - h * _HOUR, freq=h * _HOUR)
            origins = past.append(origins)
        pred = _predict(x, y, h, origins)
        if pred.iloc[-1].isna().any():
            raise ValueError(f"Insufficient completed training windows for the {h}h forecast.")
        lo, median, hi, prob = pred.iloc[-1].to_numpy()
        row = {
            "hours": h, "target_time": iso(origin + h * _HOUR),
            "median": float(price * np.exp(median)), "prob_up": float(prob),
            "lo_80": float(price * np.exp(lo)), "hi_80": float(price * np.exp(hi)),
        }
        if start is not None:
            row["backtest"] = _score(pred.iloc[:-1], y)
        rows.append(row)
    return {
        "model": MODEL, "market": "Binance BTC/USDT", "origin": iso(origin),
        "origin_price": price, "backtest_from": iso(start), "horizons": rows,
    }
