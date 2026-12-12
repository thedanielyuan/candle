"""Shared test utilities: a synthetic Dataset, a reference forecaster, and contract checks.

Every model's tests use :func:`make_synthetic_dataset` and must pass
:func:`assert_no_lookahead` and :func:`assert_forecast_contract`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .core import (
    HORIZONS,
    N_LEVELS,
    QUANTILE_LEVELS,
    Dataset,
    Forecaster,
    ForecastSet,
    InsufficientData,
    utc_index,
    utc_timestamp,
    variance_proxy,
)

__all__ = [
    "make_synthetic_dataset",
    "corrupt_after",
    "NaiveForecaster",
    "assert_no_lookahead",
    "assert_forecast_contract",
]


def make_synthetic_dataset(n: int = 2200, seed: int = 0, start: str = "2019-01-01") -> Dataset:
    """A realistic-looking daily Dataset with known structure.

    Returns follow a GJR-GARCH(1,1) process with Student-t shocks (daily volatility around
    3.5%, clustering, leverage effect).  A weak but real directional signal exists: the
    feature ``x_signal`` at row ``t`` has a correlation of roughly 0.1 with the standardized
    return of the next bar.  ``x_noise_*`` carry no information.

    Deliberate imperfections that real data also has:

    * ``bars.rv`` is NaN for the first 15% of rows (no hourly data yet); ``gk_var`` is not.
    * ``drv_dvol`` is NaN for the first 40% of rows; ``x_patchy`` has scattered NaNs.

    ``meta["true_sigma"]`` holds the true conditional daily volatility of each bar's return
    and ``meta["true_sigma_next"]`` the true volatility of the *next* bar's return (which is
    known at ``t`` in a GARCH process), both as numpy arrays aligned with the rows.
    """
    rng = np.random.default_rng(seed)
    alpha, gamma, beta = 0.06, 0.04, 0.90
    uncond_var = 0.035**2
    omega = uncond_var * (1.0 - alpha - gamma / 2.0 - beta)
    dof = 5.0
    shocks = rng.standard_t(dof, size=n) * np.sqrt((dof - 2.0) / dof)

    signal = np.zeros(n)
    for i in range(1, n):
        signal[i] = 0.9 * signal[i - 1] + np.sqrt(1.0 - 0.81) * rng.standard_normal()

    ret = np.zeros(n)
    sigma = np.zeros(n)
    var = uncond_var
    for i in range(n):
        if i > 0:
            var = omega + (alpha + gamma * (ret[i - 1] < 0)) * ret[i - 1] ** 2 + beta * var
        sigma[i] = np.sqrt(var)
        drift = 0.10 * sigma[i] * signal[i - 1] if i > 0 else 0.0
        ret[i] = drift + sigma[i] * shocks[i]
    sigma_next = np.sqrt(omega + (alpha + gamma * (ret < 0)) * ret**2 + beta * sigma**2)

    close = 20_000.0 * np.exp(np.cumsum(ret))
    open_ = np.r_[20_000.0, close[:-1]]
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.5 * sigma)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.5 * sigma)))
    volume = np.exp(rng.normal(10.0, 0.3, size=n) + 5.0 * np.abs(ret))
    rv = sigma**2 * np.exp(rng.normal(-0.02, 0.2, size=n))
    rv[: int(0.15 * n)] = np.nan
    gk_var = np.maximum(
        0.5 * np.log(high / low) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(close / open_) ** 2, 1e-12
    )

    index = utc_index(pd.date_range(start, periods=n, freq="D", tz="UTC"))
    bars = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume, "rv": rv, "gk_var": gk_var},
        index=index,
    )

    c = bars["close"]
    r1 = np.log(c / c.shift(1))
    proxy = variance_proxy(bars)
    cc90 = r1.rolling(90, min_periods=30).std()
    cc365 = r1.rolling(365, min_periods=120).std()
    feats = pd.DataFrame(index=index)
    feats["px_ret_1d"] = r1
    for k in (7, 30, 90):
        feats[f"px_ret_{k}d"] = np.log(c / c.shift(k))
    feats["px_mom_z_7d"] = feats["px_ret_7d"] / (cc90 * np.sqrt(7))
    feats["px_mom_z_30d"] = feats["px_ret_30d"] / (cc90 * np.sqrt(30))
    feats["px_mom_z_90d"] = feats["px_ret_90d"] / (cc365 * np.sqrt(90))
    feats["px_ma200_dist"] = np.log(c / c.rolling(200, min_periods=200).mean())
    feats["vol_rv_1d"] = np.sqrt(proxy)
    feats["vol_rv_7d"] = np.sqrt(proxy.rolling(7, min_periods=7).mean())
    feats["vol_rv_30d"] = np.sqrt(proxy.rolling(30, min_periods=30).mean())
    dvol = sigma_next * 1.1 * np.exp(rng.normal(0.0, 0.05, size=n))
    dvol[: int(0.40 * n)] = np.nan
    feats["drv_dvol"] = dvol
    feats["x_signal"] = signal
    for j in range(1, 5):
        feats[f"x_noise_{j}"] = rng.standard_normal(n)
    patchy = rng.standard_normal(n)
    patchy[rng.random(n) < 0.2] = np.nan
    feats["x_patchy"] = patchy

    meta = {"synthetic": True, "anchor_hour": 0, "true_sigma": sigma, "true_sigma_next": sigma_next}
    return Dataset(bars, feats.astype("float64"), meta)


def corrupt_after(ds: Dataset, t, seed: int = 0) -> Dataset:
    """A copy of ``ds`` in which every row after ``t`` is replaced by wild garbage.

    Rows with index ``<= t`` are bit-for-bit unchanged.  Anything computed for an origin
    ``<= t`` that changes between ``ds`` and the corrupted copy has looked into the future.
    """
    t = utc_timestamp(t)
    rng = np.random.default_rng(seed + 9173)
    bars = ds.bars.copy()
    feats = ds.features.copy()
    later = np.asarray(bars.index > t)
    k = int(later.sum())
    if k == 0:
        return Dataset(bars, feats, dict(ds.meta))
    first = int(np.argmax(later))
    base = float(bars["close"].iloc[first - 1]) if first > 0 else 1_000.0
    close = base * np.exp(np.cumsum(rng.normal(0.3, 0.6, size=k)))
    open_ = np.r_[base, close[:-1]]
    cols = {
        "open": open_,
        "high": np.maximum(open_, close) * 1.07,
        "low": np.minimum(open_, close) * 0.93,
        "close": close,
        "volume": np.exp(rng.normal(3.0, 2.0, size=k)),
        "rv": rng.uniform(0.01, 0.5, size=k) ** 2,
        "gk_var": rng.uniform(0.01, 0.5, size=k) ** 2,
    }
    for name, values in cols.items():
        col = bars[name].to_numpy(dtype=float).copy()
        col[later] = values
        bars[name] = col
    garbage = rng.normal(0.0, 25.0, size=(k, feats.shape[1]))
    block = feats.to_numpy(dtype=float).copy()
    block[later] = garbage
    feats = pd.DataFrame(block, index=feats.index, columns=feats.columns)
    return Dataset(bars, feats, dict(ds.meta))


class NaiveForecaster:
    """Reference implementation of the Forecaster protocol: zero mean, EWMA volatility, normal shape.

    Useful as a stand-in when testing the backtest engine, metrics and ensemble.  ``vol_mult``
    deliberately mis-scales the volatility (0.6 gives intervals that are too narrow, 1.6 too
    wide) and ``shift`` adds a constant bias in units of the forecast volatility, so tests can
    build forecasters with known defects.
    """

    version = "1"

    def __init__(self, name: str = "naive", vol_mult: float = 1.0, shift: float = 0.0, lam: float = 0.94):
        self.name = name
        self.vol_mult = float(vol_mult)
        self.shift = float(shift)
        self.lam = float(lam)
        self._fitted = False

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> "NaiveForecaster":
        if ds.pos(train_end) < 60:
            raise InsufficientData("need at least 60 bars")
        self._fitted = True
        return self

    def _ewma_vol(self, ds: Dataset) -> np.ndarray:
        r2 = np.nan_to_num(ds.log_returns().to_numpy(dtype=float) ** 2, nan=0.0)
        var = np.empty(len(r2))
        acc = float(np.mean(r2[1:61])) if len(r2) > 61 else float(np.mean(r2[1:]) if len(r2) > 1 else 1e-4)
        for i, x in enumerate(r2):
            if i > 0:
                acc = self.lam * acc + (1.0 - self.lam) * x
            var[i] = acc
        return np.sqrt(var)

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet:
        if not self._fitted:
            raise RuntimeError("fit must be called before predict")
        vol = self._ewma_vol(ds)
        pos = ds.index.get_indexer(origins)
        if (pos < 0).any():
            raise KeyError("every origin must be a row of the dataset")
        z = ndtri(QUANTILE_LEVELS)
        q = np.full((len(origins), len(HORIZONS), N_LEVELS), np.nan)
        for j, h in enumerate(HORIZONS):
            scale = self.vol_mult * vol[pos] * np.sqrt(h)
            q[:, j, :] = scale[:, None] * (z[None, :] + self.shift)
        q[pos < 60] = np.nan
        return ForecastSet(self.name, origins, q)


def assert_forecast_contract(fs: ForecastSet, origins: pd.DatetimeIndex, *, min_finite: float = 0.99) -> None:
    """Check that a forecaster's output is well formed and numerically sane.

    Structural rules are enforced by :class:`ForecastSet` itself; this adds: the right
    origins, mostly finite, medians and widths of a plausible magnitude for daily log
    returns, and intervals that widen with the horizon.
    """
    assert isinstance(fs, ForecastSet), "predict must return a ForecastSet"
    assert fs.horizons == HORIZONS, f"horizons must be {HORIZONS}"
    assert fs.origins.equals(origins), "forecast origins must equal the requested origins, in order"
    finite = np.isfinite(fs.q).all(axis=-1)
    assert finite.mean() >= min_finite, f"only {finite.mean():.1%} of (origin, horizon) slices are finite"
    widths = []
    for h in HORIZONS:
        sl = fs.hslice(h)[finite[:, fs.hpos(h)]]
        med = sl[:, N_LEVELS // 2]
        width = sl[:, -1] - sl[:, 0]
        assert np.all(np.abs(med) < 1.0), f"h={h}: implausible median log return (|median| >= 1)"
        assert np.all(width > 0), f"h={h}: zero-width forecast distribution"
        assert np.all(width < 6.0 * np.sqrt(h)), f"h={h}: implausibly wide forecast distribution"
        widths.append(float(np.mean(width)))
    assert widths == sorted(widths), f"average interval width must grow with the horizon, got {widths}"


def assert_no_lookahead(
    factory: Callable[[], Forecaster],
    ds: Dataset | None = None,
    *,
    train_frac: float = 0.7,
    n_origins: int = 45,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    """Fail if a forecaster's fit or predict depends on data from the future.

    The forecaster is fitted at ``train_end`` and asked to predict a run of origins starting
    there.  The same is then repeated on copies of the dataset in which everything after a
    cut point has been (a) replaced by garbage and (b) removed.  Forecasts for origins up to
    the cut must not change.  The first cut is ``train_end`` itself, which also catches a fit
    that uses labels not yet realized at ``train_end``.  A repeat run on the untouched data
    checks determinism.

    ``factory`` must return a fresh, unfitted forecaster each time it is called.
    """
    ds = make_synthetic_dataset() if ds is None else ds
    n = len(ds)
    p_train = int(n * train_frac)
    assert p_train + n_origins < n, "dataset too short for the requested origins"
    train_end = ds.index[p_train]
    origins = ds.index[p_train : p_train + n_origins]

    base = factory().fit(ds, train_end).predict(ds, origins)
    assert np.isfinite(base.q).any(), "forecaster produced no finite forecasts; nothing to check"

    again = factory().fit(ds, train_end).predict(ds, origins)
    np.testing.assert_allclose(
        again.q, base.q, rtol=rtol, atol=atol, equal_nan=True,
        err_msg="forecaster is not deterministic: two identical runs disagree",
    )

    for cut in (origins[0], origins[n_origins // 2], origins[-1]):
        sub = origins[origins <= cut]
        expected = base.select(sub).q
        for label, variant in (("corrupted", corrupt_after(ds, cut)), ("truncated", ds.truncate(cut))):
            got = factory().fit(variant, train_end).predict(variant, sub)
            np.testing.assert_allclose(
                got.q, expected, rtol=rtol, atol=atol, equal_nan=True,
                err_msg=(
                    f"LOOK-AHEAD: forecasts for origins <= {cut} changed when rows after {cut} "
                    f"were {label} (train_end={train_end})"
                ),
            )
