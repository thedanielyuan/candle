"""Realistic fake report input, for previews and tests.

The numbers are not invented one by one: a GJR-GARCH price path is simulated, toy
forecasters named like the real models and playing the same roles (benchmarks, ensemble
members, challengers, two intermediate ensembles and a recalibrated final forecast) forecast
it, and every backtest figure (coverage, reliability, hit rates, CRPS skill, rolling
calibration, the recent strip) is computed from those forecasts against the simulated
outcomes.  So the sample's numbers
agree with each other the way real ones would.  The p-values and confidence intervals use a
crude overlap correction (effective sample size n / horizon) that is good enough for a
preview and nothing more.  The output carries a ``notice`` saying it is synthetic.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from ..core import HORIZONS, QUANTILE_LEVELS, cdf_from_quantiles, pinball_loss
from .fmt import iso
from .schema import SCHEMA_VERSION

_UTC = timezone.utc
_ORIGIN = datetime(2026, 12, 11, tzinfo=_UTC)
_SIM_START = datetime(2015, 1, 1, tzinfo=_UTC)
_BACKTEST_START = datetime(2016, 1, 1, tzinfo=_UTC)
_START_PRICE, _END_PRICE = 315.0, 92_400.0
_RELIABILITY_LEVELS = (0.025, 0.05, *np.round(np.arange(0.1, 0.95, 0.1), 2), 0.95, 0.975)
_COVERAGES = (0.5, 0.8, 0.9, 0.95)
_ROLLING_WINDOW = 365
_BENCHMARK = "rw_ewma"
_SECOND_BENCHMARK = "rw_hist"
_FINAL = "final"
#: Ensemble members and their (fixed) sample weights in ens_weighted.
_WEIGHTS = {"garch": 0.30, "har": 0.20, "gbm_vol": 0.30, "gbm_q": 0.20}
#: Every sample model and its role, in the order they are built.
_ROLES = {
    "rw_hist": "benchmark", "rw_ewma": "benchmark",
    **{m: "member" for m in _WEIGHTS},
    "gbm_ridge": "challenger", "gbm_tilt": "challenger", "chronos": "challenger",
    "ens_equal": "ensemble", "ens_weighted": "ensemble",
    _FINAL: "final",
}
#: Share of the long-run drift the toy models build into their centre (real models lean up too).
_DRIFT_SHARE = 0.35

NOTICE = (
    "Sample data for previewing the layout. Every number on this page comes from a simulated "
    "price path; it is not a forecast of Bitcoin."
)


def _simulate(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Daily log returns from a GJR-GARCH(1,1) with Student-t shocks; also the variance path."""
    alpha, gamma, beta, uncond = 0.07, 0.04, 0.89, 0.034**2
    omega = uncond * (1.0 - alpha - gamma / 2.0 - beta)
    shocks = rng.standard_t(5.0, size=n) * np.sqrt(3.0 / 5.0)
    ret, var = np.zeros(n), np.zeros(n)
    v = uncond
    for i in range(n):
        if i:
            v = omega + (alpha + gamma * (ret[i - 1] < 0)) * ret[i - 1] ** 2 + beta * v
        var[i] = v
        ret[i] = np.sqrt(v) * shocks[i]
    return ret, var, (omega, alpha, gamma, beta, uncond)


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over ``window`` values (shorter at the start), causal."""
    c = np.cumsum(np.r_[0.0, x])
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - window, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def _shape(h: int) -> np.ndarray:
    """Standardized quantiles on the grid: Student-t(5) for one day, closer to normal for longer."""
    z_t = student_t.ppf(QUANTILE_LEVELS, 5.0) * np.sqrt(3.0 / 5.0)
    z_n = norm.ppf(QUANTILE_LEVELS)
    w = 1.0 / np.sqrt(h)
    return w * z_t + (1.0 - w) * z_n


def _recalibrate(q: np.ndarray, y: np.ndarray, h: int) -> np.ndarray:
    """Widen or narrow the ranges around the median so that the trailing 80% coverage, as known
    at each origin (outcomes matured ``h`` days earlier), would have been 80%."""
    lo, mid, hi = np.searchsorted(QUANTILE_LEVELS, [0.1, 0.5, 0.9])
    known = np.isfinite(y)
    inside = np.where(known, (q[:, lo] <= y) & (y <= q[:, hi]), 0.0).astype(float)
    trailing = _rolling_mean(inside, _ROLLING_WINDOW)
    coverage = np.full(len(y), 0.8)
    start = h + 180  # wait for half a year of matured outcomes before adjusting
    coverage[start:] = trailing[start - h:len(y) - h]
    factor = norm.ppf(0.9) / norm.ppf((1.0 + np.clip(coverage, 0.5, 0.97)) / 2.0)
    factor = np.clip(factor, 0.8, 1.3)[:, None]
    centre = q[:, mid:mid + 1]
    return centre + factor * (q - centre)


def _forecasts(ret: np.ndarray, params: tuple[float, ...], rng: np.random.Generator) -> dict[str, dict[int, np.ndarray]]:
    """Quantile forecasts ``q[model][h]`` of shape (n, levels), made at each row with data up to it."""
    omega, alpha, gamma, beta, uncond = params
    n = len(ret)
    r2 = ret**2
    log_price = np.cumsum(ret)
    drift = log_price / np.arange(1, n + 1)  # expanding mean daily log return, known at each row
    persistence = alpha + gamma / 2.0 + beta

    ewma = np.empty(n)
    acc = uncond
    for i in range(n):
        acc = 0.94 * acc + 0.06 * r2[i]
        ewma[i] = acc
    garch1 = np.empty(n)
    v = uncond
    for i in range(n):
        v = omega + (alpha + gamma * (ret[i] < 0)) * r2[i] + beta * v
        garch1[i] = v
    hist = np.maximum(_rolling_mean(r2, 365), 1e-6)
    har1 = 0.25 * r2 + 0.40 * _rolling_mean(r2, 7) + 0.35 * _rolling_mean(r2, 30)
    gbm1 = har1 * np.exp(rng.normal(0.0, 0.08, size=n))
    gbmq1 = 0.5 * (har1 + garch1) * np.exp(rng.normal(0.0, 0.10, size=n))
    chronos1 = _rolling_mean(r2, 90) * np.exp(rng.normal(0.0, 0.15, size=n))
    momentum = np.tanh(_rolling_mean(ret, 30) / np.sqrt(np.maximum(_rolling_mean(r2, 90), 1e-8)) * np.sqrt(30))

    def term(var1: np.ndarray, h: int, phi: float) -> np.ndarray:
        """Variance of the h-day return when the daily variance mean-reverts at rate phi."""
        return h * uncond + (var1 - uncond) * (1.0 - phi**h) / (1.0 - phi)

    out: dict[str, dict[int, np.ndarray]] = {name: {} for name in _ROLES}
    for h in HORIZONS:
        z = _shape(h)
        z_normal = norm.ppf(QUANTILE_LEVELS)
        lean = _DRIFT_SHARE * h * drift
        vol = np.sqrt(term(gbm1, h, 0.97))
        q_scale = np.sqrt(term(gbmq1, h, 0.97))
        y = np.full(n, np.nan)
        y[: n - h] = log_price[h:] - log_price[:-h]

        def quantiles(centre: np.ndarray, scale: np.ndarray, shape: np.ndarray = z) -> np.ndarray:
            return centre[:, None] + scale[:, None] * shape

        out["rw_hist"][h] = quantiles(h * drift, np.sqrt(h * hist), z_normal)
        out["rw_ewma"][h] = quantiles(np.zeros(n), np.sqrt(h * ewma), z_normal)
        out["garch"][h] = quantiles(lean, np.sqrt(term(garch1, h, persistence)))
        out["har"][h] = quantiles(lean, np.sqrt(term(har1, h, 0.97)))
        out["gbm_vol"][h] = quantiles(lean, vol)
        out["gbm_q"][h] = quantiles(lean + 0.04 * momentum * q_scale, q_scale, z * np.where(z < 0, 1.04, 0.96))
        out["gbm_ridge"][h] = quantiles(lean + 0.10 * momentum * vol, vol)
        out["gbm_tilt"][h] = quantiles(lean + 0.15 * np.sign(momentum) * (np.abs(momentum) > 0.5) * vol, vol)
        out["chronos"][h] = quantiles(np.zeros(n), 1.05 * np.sqrt(h * chronos1))
        out["ens_equal"][h] = sum(out[m][h] for m in _WEIGHTS) / len(_WEIGHTS)
        out["ens_weighted"][h] = sum(w * out[m][h] for m, w in _WEIGHTS.items())
        out[_FINAL][h] = _recalibrate(out["ens_weighted"][h], y, h)
    return out


def _p_two_sided(z: float) -> float:
    return float(2.0 * norm.sf(abs(z)))


def _score(q: np.ndarray, y: np.ndarray, h: int) -> dict:
    """Backtest metrics of one model at one horizon (y is the realized h-day log return)."""
    n = len(y)
    n_eff = max(n / h, 2.0)
    crps = 2.0 * pinball_loss(q, y).mean(axis=-1)
    median = q[:, len(QUANTILE_LEVELS) // 2]
    called = median != 0
    hit = None
    if called.any():
        hit = float(np.mean(np.sign(median[called]) == np.sign(y[called])))
    lo, hi = np.searchsorted(QUANTILE_LEVELS, [0.1, 0.9])
    return {
        "n": n,
        "n_eff": n_eff,
        "crps_series": crps,
        "crps": float(crps.mean()),
        "coverage_80": float(np.mean((q[:, lo] <= y) & (y <= q[:, hi]))),
        "hit_rate": hit,
        "median": median,
    }


def _mean_test(d: np.ndarray, n_eff: float) -> float:
    """A crude test that ``d`` has mean zero, with ``n_eff`` independent observations."""
    se = d.std(ddof=1) / np.sqrt(n_eff)
    return _p_two_sided(d.mean() / se) if se > 0 else 1.0


def _skill(model: dict, bench: dict) -> tuple[float, float | None]:
    """CRPS skill against a benchmark and a crude Diebold-Mariano p-value (none for itself)."""
    if model is bench:
        return 0.0, None
    return 1.0 - model["crps"] / bench["crps"], _mean_test(bench["crps_series"] - model["crps_series"], model["n_eff"])


def _backtest(
    times: list[datetime], close: np.ndarray, fc: dict[str, dict[int, np.ndarray]], start: int
) -> dict:
    n = len(close)
    log_close = np.log(close)
    horizons = []
    for h in HORIZONS:
        origins = np.arange(start, n - h)
        y = log_close[origins + h] - log_close[origins]
        scores = {m: _score(fc[m][h][origins], y, h) for m in fc}
        final, bench, second = scores[_FINAL], scores[_BENCHMARK], scores[_SECOND_BENCHMARK]
        q = fc[_FINAL][h][origins]

        leaderboard = []
        for model, s in scores.items():
            skill, p = _skill(s, bench)
            skill2, p2 = _skill(s, second)
            leaderboard.append(
                {
                    "model": model, "role": _ROLES[model], "n": s["n"], "crps": s["crps"], "crps_skill": skill,
                    "coverage_80": s["coverage_80"], "hit_rate": s["hit_rate"], "p_value": p,
                    "second_crps_skill": skill2, "second_p_value": p2,
                }
            )

        coverage = []
        for c in _COVERAGES:
            lo, hi = np.searchsorted(QUANTILE_LEVELS, [round((1 - c) / 2, 3), round((1 + c) / 2, 3)])
            coverage.append({"nominal": c, "observed": float(np.mean((q[:, lo] <= y) & (y <= q[:, hi])))})
        reliability = [
            {"level": float(lv), "observed": float(np.mean(y <= q[:, int(np.searchsorted(QUANTILE_LEVELS, lv))]))}
            for lv in _RELIABILITY_LEVELS
        ]

        hit = final["hit_rate"]
        se_hit = np.sqrt(0.25 / final["n_eff"])
        up_rate = float(np.mean(y > 0))
        skill, p_skill = _skill(final, bench)
        skill2, p_skill2 = _skill(final, second)
        miss = np.abs(y - final["median"]) - np.abs(y)
        lo80, hi80 = np.searchsorted(QUANTILE_LEVELS, [0.1, 0.9])
        inside = ((q[:, lo80] <= y) & (y <= q[:, hi80])).astype(float)
        rolling = _rolling_mean(inside, _ROLLING_WINDOW)
        keep = np.arange(_ROLLING_WINDOW - 1, len(origins), 7)
        horizons.append(
            {
                "days": h,
                "n": final["n"],
                "coverage": coverage,
                "reliability": reliability,
                "direction": {
                    "hit_rate": hit,
                    "ci_low": float(hit - 1.96 * se_hit),
                    "ci_high": float(hit + 1.96 * se_hit),
                    "p_value": _p_two_sided((hit - 0.5) / se_hit),
                    "always_up_hit_rate": up_rate,
                    "p_value_vs_always_up": _p_two_sided((hit - up_rate) / (np.sqrt(2.0) * se_hit)),
                },
                "accuracy": {
                    "crps": final["crps"],
                    "benchmark_crps": bench["crps"],
                    "crps_skill": skill,
                    "crps_skill_p_value": p_skill,
                    "second_benchmark_crps": second["crps"],
                    "second_crps_skill": skill2,
                    "second_crps_skill_p_value": p_skill2,
                    "median_mae": float(np.mean(np.abs(y - final["median"]))),
                    "no_change_mae": float(np.mean(np.abs(y))),
                    "median_mae_p_value": _mean_test(miss, final["n_eff"]),
                },
                "leaderboard": leaderboard,
                "rolling_coverage": [
                    {"time": iso(times[origins[i] + h]), "observed": float(rolling[i])} for i in keep
                ],
            }
        )

    q1 = fc[_FINAL][1]
    lo80, mid, hi80 = np.searchsorted(QUANTILE_LEVELS, [0.1, 0.5, 0.9])
    recent = [
        {
            "target_time": iso(times[t + 1]),
            "lo_80": float(close[t] * np.exp(q1[t, lo80])),
            "median": float(close[t] * np.exp(q1[t, mid])),
            "hi_80": float(close[t] * np.exp(q1[t, hi80])),
            "realized": float(close[t + 1]),
        }
        for t in range(n - 121, n - 1)
    ]
    return {
        "model": _FINAL,
        "benchmark": _BENCHMARK,
        "second_benchmark": _SECOND_BENCHMARK,
        "start": iso(times[start]),
        "end": iso(times[n - 2]),
        "rolling_window_days": _ROLLING_WINDOW,
        "rolling_nominal": 0.8,
        "horizons": horizons,
        "recent": recent,
    }


def _percentile(history: np.ndarray, value: float) -> float:
    return float(np.mean(history[np.isfinite(history)] < value))


def _drivers(close: np.ndarray, ret: np.ndarray, fc: dict, rng: np.random.Generator) -> dict:
    last = len(close) - 1
    lo80, mid, hi80 = np.searchsorted(QUANTILE_LEVELS, [0.1, 0.5, 0.9])
    members = []
    for h in HORIZONS:
        rows = []
        for model in (m for m in _ROLES if m != _FINAL):
            q = fc[model][h][last]
            rows.append(
                {
                    "model": model,
                    "role": _ROLES[model],
                    "weight": _WEIGHTS.get(model),
                    "median": float(q[mid]),
                    "lo_80": float(q[lo80]),
                    "hi_80": float(q[hi80]),
                }
            )
        members.append({"days": h, "members": rows})

    q1 = fc[_FINAL][1]
    vol_hist = (q1[:, hi80] - q1[:, lo80]) / (2.0 * norm.ppf(0.9))
    log_close = np.log(close)
    mom30 = log_close[30:] - log_close[:-30]
    ma200 = np.convolve(close, np.ones(200) / 200.0, mode="valid")
    ma_dist = log_close[199:] - np.log(ma200)
    rv30 = np.sqrt(_rolling_mean(ret**2, 30))
    since = iso(_SIM_START + timedelta(days=200))
    fng = float(np.clip(48 + 30 * np.tanh(mom30[-1] * 4) + rng.normal(0, 4), 2, 98))
    indicators = [
        {"name": "Momentum, 30 days", "value": float(mom30[-1]), "kind": "signed_percent",
         "percentile": _percentile(mom30, mom30[-1]), "since": since,
         "meaning": "Price change over the last 30 days; trends persist only weakly in Bitcoin."},
        {"name": "Distance from 200-day average", "value": float(ma_dist[-1]), "kind": "signed_percent",
         "percentile": _percentile(ma_dist, ma_dist[-1]), "since": since,
         "meaning": "How far the price sits above or below its long-run trend line."},
        {"name": "Realized volatility, 30 days", "value": float(rv30[-1]), "kind": "percent",
         "percentile": _percentile(rv30[30:], rv30[-1]), "since": since,
         "meaning": "Typical daily move over the last month; the best single guide to the coming range."},
        {"name": "Implied volatility (Deribit DVOL)", "value": float(rv30[-1] * rng.uniform(1.05, 1.2)),
         "kind": "percent", "percentile": float(rng.uniform(0.2, 0.6)), "since": "2021-03-24T00:00:00Z",
         "meaning": "Daily move the options market is pricing in for the next 30 days."},
        {"name": "Funding rate, 7-day mean", "value": float(rng.normal(0.0001, 0.00004)), "kind": "percent",
         "percentile": float(rng.uniform(0.4, 0.8)), "since": "2019-09-10T00:00:00Z",
         "meaning": "What leveraged long positions pay short ones every 8 hours; high means crowded longs."},
        {"name": "Fear & Greed index", "value": round(fng), "kind": "number",
         "percentile": float(rng.uniform(0.3, 0.7)), "since": "2018-02-01T00:00:00Z",
         "meaning": "A 0-100 sentiment gauge; extremes have preceded reversals, weakly."},
        {"name": "MVRV z-score", "value": None, "kind": "number", "percentile": None,
         "meaning": "Market value against realized value; not available in this sample."},
    ]
    return {
        "volatility": {
            "daily": float(vol_hist[last]),
            "percentile": _percentile(vol_hist[365:last], vol_hist[last]),
            "history_start": iso(_SIM_START + timedelta(days=365)),
        },
        "members": members,
        "indicators": indicators,
    }


def _live(times: list[datetime], close: np.ndarray, fc: dict) -> list[dict]:
    """A short track record of 'previously issued' forecasts, some matured, some pending."""
    last = len(close) - 1
    lo80, mid, hi80 = np.searchsorted(QUANTILE_LEVELS, [0.1, 0.5, 0.9])
    issued = [(1, last - k) for k in range(8, 0, -1)] + [(7, last - 21), (7, last - 14), (7, last - 7), (7, last - 1)]
    issued += [(30, last - 21), (30, last - 7)]
    rows = []
    for h, t in sorted(issued, key=lambda x: (x[1], x[0])):
        q = fc[_FINAL][h][t]
        target = t + h
        rows.append(
            {
                "issued_at": iso(times[t] + timedelta(minutes=12)),
                "origin": iso(times[t]),
                "days": h,
                "origin_price": float(close[t]),
                "median": float(close[t] * np.exp(q[mid])),
                "lo_80": float(close[t] * np.exp(q[lo80])),
                "hi_80": float(close[t] * np.exp(q[hi80])),
                "prob_up": float(1.0 - cdf_from_quantiles(q, 0.0)),
                "realized": float(close[target]) if target <= last else None,
            }
        )
    return rows


def sample_report_data(seed: int = 0) -> dict:
    """A complete, valid, JSON-serialisable report input built from a simulated price path.

    Deterministic for a given ``seed``.  The forecast origin is 2026-12-11 00:00 UTC.
    """
    rng = np.random.default_rng(seed)
    n = (_ORIGIN - _SIM_START).days + 1
    times = [_SIM_START + timedelta(days=i) for i in range(n)]
    ret, _, params = _simulate(rng, n)
    ret[0] = 0.0
    ret[1:] += (np.log(_END_PRICE / _START_PRICE) - ret[1:].sum()) / (n - 1)
    close = np.round(_START_PRICE * np.exp(np.cumsum(ret)), 2)
    fc = _forecasts(ret, params, rng)
    last = n - 1

    q_today = {h: fc[_FINAL][h][last] for h in HORIZONS}
    spot_price = round(float(close[last] * np.exp(rng.normal(0.0, 0.003))), 2)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": iso(_ORIGIN + timedelta(hours=1, minutes=5)),
        "tool_version": "0.1.0",
        "notice": NOTICE,
        "spot": {"price": spot_price, "time": iso(_ORIGIN + timedelta(hours=1)), "source": "Binance BTC/USDT, last hourly close"},
        "forecast": {
            "origin": iso(_ORIGIN),
            "origin_price": float(close[last]),
            "model": _FINAL,
            "levels": [float(x) for x in QUANTILE_LEVELS],
            "horizons": [
                {
                    "days": h,
                    "log_return_quantiles": [float(x) for x in q_today[h]],
                    "prob_up": float(1.0 - cdf_from_quantiles(q_today[h], 0.0)),
                }
                for h in HORIZONS
            ],
        },
        "history": [{"time": iso(times[i]), "close": float(close[i])} for i in range(n - 200, n)],
        "backtest": _backtest(times, close, fc, (_BACKTEST_START - _SIM_START).days),
        "drivers": _drivers(close, ret, fc, rng),
        "live": _live(times, close, fc),
        "sources": [
            {"name": "Binance BTC/USDT hourly candles", "last_time": iso(_ORIGIN + timedelta(hours=1)),
             "max_age_hours": 3.0, "required": True},
            {"name": "Bitstamp BTC/USD daily history", "last_time": iso(_ORIGIN), "max_age_hours": 30.0,
             "required": True},
            {"name": "Deribit DVOL implied volatility", "last_time": iso(_ORIGIN + timedelta(hours=1)),
             "max_age_hours": 6.0, "required": False},
            {"name": "Binance perpetual funding rates", "last_time": iso(_ORIGIN), "max_age_hours": 12.0,
             "required": False},
            {"name": "Fear & Greed index", "last_time": iso(_ORIGIN - timedelta(days=3)), "max_age_hours": 30.0,
             "required": False, "note": "Last three fetches failed (HTTP 503); using the value from 8 Dec."},
            {"name": "On-chain valuation (MVRV)", "last_time": None, "max_age_hours": 48.0, "required": False,
             "note": "No free source configured."},
        ],
    }
