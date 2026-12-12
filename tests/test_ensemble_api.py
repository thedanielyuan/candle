"""Ensemble: combination arithmetic, state persistence, missing data, live use and errors."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from candle.backtest.ensemble import (
    ENS_EQUAL,
    ENS_WEIGHTED,
    FINAL,
    EnsembleConfig,
    EnsembleRun,
    EnsembleState,
    HorizonState,
    apply_state,
    fit_state,
    history_frame,
    member_weights,
    run,
)
from candle.core import CHALLENGERS, HORIZONS, QUANTILE_LEVELS, ContractError, ForecastSet, level_index
from candle.testing import assert_forecast_contract, make_synthetic_dataset

from .helpers_ensemble import FIRST, naive_member, naive_members, with_nan

SPECS = {"a": {}, "b": {"lam": 0.97}, "c": {"vol_mult": 1.3}}


@pytest.fixture(scope="module")
def ds():
    return make_synthetic_dataset(n=900, seed=1)


@pytest.fixture(scope="module")
def members(ds):
    return naive_members(ds, SPECS)


@pytest.fixture(scope="module")
def result(ds, members):
    return run(members, ds)


def _normal_set(model, origins, sigmas):
    """Normal forecasts with per-origin daily vol ``sigmas`` (scaled by sqrt(h))."""
    z = ndtri(QUANTILE_LEVELS)
    q = np.stack([np.outer(np.asarray(sigmas) * np.sqrt(h), z) for h in HORIZONS], axis=1)
    return ForecastSet(model, origins, q)


def _state(as_of, weights, spreads=None, members=None):
    """A hand-made state with the given per-horizon weights and spread factors."""
    members = tuple(members or weights)
    spreads = spreads or {h: (1.0, 1.0) for h in HORIZONS}
    by_h = {
        h: HorizonState(
            weights=dict(weights), crps={m: None for m in members}, n_scored={m: 0 for m in members},
            n_window=0, s_lo=spreads[h][0], s_hi=spreads[h][1], s_lo_raw=spreads[h][0],
            s_hi_raw=spreads[h][1], n_calib=0,
        )
        for h in HORIZONS
    }
    return EnsembleState(as_of=as_of, members=members, by_horizon=by_h, config=EnsembleConfig())


# ---------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------


def test_config_defaults_match_the_brief():
    cfg = EnsembleConfig()
    assert cfg.weight_window == 730 and cfg.min_scored == 180 and cfg.calib_window == 1460
    assert cfg.calib_bounds == (0.5, 2.0)
    assert cfg.update_every >= 1 and cfg.eta > 0 and 0 < cfg.shrink < 1 and cfg.calib_prior_n >= 0
    assert cfg.calib_prior_n == 60.0  # strengthened from 15 after the first real backtest (audit M6)


@pytest.mark.parametrize(
    "bad",
    [
        {"update_every": 0},
        {"weight_window": -5},
        {"min_scored": 1000},  # more than weight_window: nobody could ever be scored
        {"eta": -1.0},
        {"eta": float("nan")},
        {"shrink": 1.5},
        {"calib_bounds": (1.2, 2.0)},
        {"calib_bounds": (0.5, 0.9)},
        {"calib_prior_n": -1.0},
        {"update_every": 2.5},
    ],
)
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        EnsembleConfig(**bad)


# ---------------------------------------------------------------------------------------
# combination arithmetic
# ---------------------------------------------------------------------------------------


def test_combination_is_a_weighted_quantile_average(ds):
    origins = ds.index[100:110]
    a = _normal_set("a", origins, np.full(10, 0.02))
    b = _normal_set("b", origins, np.full(10, 0.04))
    state = _state(origins[0], {"a": 0.75, "b": 0.25}, spreads={h: (1.0, 1.0) for h in HORIZONS})
    out = apply_state(state, {"a": a, "b": b})
    assert set(out) == {ENS_EQUAL, ENS_WEIGHTED, FINAL}
    np.testing.assert_allclose(out[ENS_EQUAL].q, 0.5 * (a.q + b.q), rtol=1e-12)
    np.testing.assert_allclose(out[ENS_WEIGHTED].q, 0.75 * a.q + 0.25 * b.q, rtol=1e-12)
    np.testing.assert_allclose(out[FINAL].q, out[ENS_WEIGHTED].q, rtol=1e-12)
    for name, fs in out.items():
        assert fs.model == name and fs.origins.equals(origins) and fs.horizons == HORIZONS


def test_spread_calibration_scales_each_side_about_the_median(ds):
    origins = ds.index[100:105]
    shift = np.linspace(-0.01, 0.01, 5)
    base = _normal_set("a", origins, np.full(5, 0.03))
    m = ForecastSet("a", origins, base.q + shift[:, None, None])
    state = _state(origins[0], {"a": 1.0}, spreads={1: (1.5, 0.8), 7: (1.0, 1.0), 30: (0.5, 2.0)})
    out = apply_state(state, {"a": m})
    med = level_index(0.5)
    for h, (s_lo, s_hi) in {1: (1.5, 0.8), 7: (1.0, 1.0), 30: (0.5, 2.0)}.items():
        q, f = m.hslice(h), out[FINAL].hslice(h)
        d = q - q[:, med : med + 1]
        np.testing.assert_allclose(f[:, med], q[:, med], rtol=1e-12)
        np.testing.assert_allclose(f[:, :med], q[:, med : med + 1] + s_lo * d[:, :med], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(f[:, med + 1 :], q[:, med : med + 1] + s_hi * d[:, med + 1 :], rtol=1e-12, atol=1e-15)
        assert (np.diff(f, axis=-1) >= 0).all()


def test_benchmarks_and_ensemble_outputs_are_never_members(ds, members, result):
    with_bench = dict(members, rw_hist=naive_member(ds, "rw_hist", vol_mult=5.0), rw_ewma=members["a"])
    # the ensemble's own outputs fed back in (e.g. one dict of every forecast set) are ignored too
    with_bench.update({name: fs.renamed(name) for name, fs in result.forecasts.items()})
    state = fit_state(with_bench, ds, ds.index[700])
    assert state.members == ("a", "b", "c")
    again = run(with_bench, ds)
    for name in (ENS_EQUAL, ENS_WEIGHTED, FINAL):
        np.testing.assert_array_equal(again.forecasts[name].q, result.forecasts[name].q)


def test_challengers_passed_by_mistake_are_ignored_like_benchmarks(ds, members, result):
    with_challengers = dict(members)
    with_challengers.update({name: naive_member(ds, name, vol_mult=4.0) for name in CHALLENGERS})
    state = fit_state(with_challengers, ds, ds.index[700])
    assert state.members == ("a", "b", "c")
    assert member_weights(state, 1, [*members, *CHALLENGERS]).keys() == set(members)
    again = run(with_challengers, ds)
    for name in (ENS_EQUAL, ENS_WEIGHTED, FINAL):
        np.testing.assert_array_equal(again.forecasts[name].q, result.forecasts[name].q)
    applied = apply_state(state, with_challengers)
    np.testing.assert_array_equal(applied[FINAL].q, apply_state(state, members)[FINAL].q)


# ---------------------------------------------------------------------------------------
# run: outputs, states, history
# ---------------------------------------------------------------------------------------


def test_run_outputs_satisfy_the_forecast_contract(ds, members, result):
    assert isinstance(result, EnsembleRun)
    origins = members["a"].origins
    for name in (ENS_EQUAL, ENS_WEIGHTED, FINAL):
        fs = result.forecasts[name]
        assert fs.model == name
        assert_forecast_contract(fs, origins)


def test_run_states_follow_the_refresh_schedule(ds, members, result):
    cfg = EnsembleConfig()
    origins = members["a"].origins
    expected = origins[:: cfg.update_every]
    assert pd.DatetimeIndex([s.as_of for s in result.states]).equals(pd.DatetimeIndex(expected))
    assert result.latest is result.states[-1]
    for st in result.states:
        for h in HORIZONS:
            hs = st.by_horizon[h]
            assert sum(hs.weights.values()) == pytest.approx(1.0, abs=1e-12)
            assert 0.5 <= hs.s_lo <= 2.0 and 0.5 <= hs.s_hi <= 2.0


def test_run_state_equals_fit_state_and_apply_state_reproduces_run(ds, members, result):
    for r in (0, 30, 60, len(result.states) - 1):
        st = result.states[r]
        alone = fit_state(members, ds, st.as_of)
        assert _states_close(alone, st)
        # the forecasts run issued in this state's block are exactly what apply_state gives
        nxt = result.states[r + 1].as_of if r + 1 < len(result.states) else ds.index[-1] + pd.Timedelta(days=1)
        block = members["a"].origins[(members["a"].origins >= st.as_of) & (members["a"].origins < nxt)]
        live = apply_state(alone, {m: fs.select(block) for m, fs in members.items()})
        for name in (ENS_EQUAL, ENS_WEIGHTED, FINAL):
            np.testing.assert_allclose(live[name].q, result.forecasts[name].select(block).q, rtol=1e-12, atol=1e-15)


def _states_close(a: EnsembleState, b: EnsembleState) -> bool:
    assert a.as_of == b.as_of and a.members == b.members and a.config == b.config
    for h in HORIZONS:
        x, y = a.by_horizon[h], b.by_horizon[h]
        assert x.n_scored == y.n_scored and x.n_window == y.n_window and x.n_calib == y.n_calib
        for m in a.members:
            assert x.weights[m] == pytest.approx(y.weights[m], rel=1e-12, abs=1e-15)
            assert (x.crps[m] is None) == (y.crps[m] is None)
            if x.crps[m] is not None:
                assert x.crps[m] == pytest.approx(y.crps[m], rel=1e-12)
        for f in ("s_lo", "s_hi", "s_lo_raw", "s_hi_raw"):
            assert getattr(x, f) == pytest.approx(getattr(y, f), rel=1e-12)
    return True


def test_history_frame_is_tidy(result):
    hist = result.history
    assert list(hist.columns) == ["as_of", "horizon", "member", "parameter", "value"]
    assert str(hist["as_of"].dtype) == "datetime64[ns, UTC]"
    w = hist[(hist.parameter == "weight") & (hist.horizon == 7)].pivot(index="as_of", columns="member", values="value")
    assert list(w.columns) == ["a", "b", "c"] and len(w) == len(result.states)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-12)
    s = hist[(hist.parameter == "s_lo") & (hist.horizon == 1)]
    assert (s.member == "").all() and len(s) == len(result.states)
    pd.testing.assert_frame_equal(history_frame(result.states), hist)


# ---------------------------------------------------------------------------------------
# state persistence
# ---------------------------------------------------------------------------------------


def test_state_round_trips_through_json(ds, members):
    state = fit_state(members, ds, ds.index[-1])
    text = json.dumps(state.to_dict())
    back = EnsembleState.from_dict(json.loads(text))
    assert back == state
    assert back.as_of == ds.index[-1] and back.as_of.unit == "ns"
    # a member never scored keeps None diagnostics through the round trip
    late = dict(members, d=naive_member(ds, "d", first=len(ds) - 50))
    st2 = fit_state(late, ds, ds.index[-1])
    assert st2.by_horizon[1].crps["d"] is None
    assert EnsembleState.from_dict(json.loads(json.dumps(st2.to_dict()))) == st2


def test_state_from_dict_rejects_an_unknown_format(ds, members):
    d = fit_state(members, ds, ds.index[-1]).to_dict()
    d["format"] = 999
    with pytest.raises(ContractError, match="format"):
        EnsembleState.from_dict(d)


# ---------------------------------------------------------------------------------------
# missing data
# ---------------------------------------------------------------------------------------


def test_missing_members_are_dropped_and_weights_renormalised(ds):
    late_start = 400
    a = naive_member(ds, "a")
    b = naive_member(ds, "b", first=late_start, lam=0.97)  # starts late
    hole = ds.index[500:540]
    c = with_nan(naive_member(ds, "c", vol_mult=1.3), hole)  # NaN block
    nobody = ds.index[600]
    a, b, c = (with_nan(x, pd.DatetimeIndex([nobody])) for x in (a, b, c))
    res = run({"a": a, "b": b, "c": c}, ds)
    eq, wt, fin = (res.forecasts[k] for k in (ENS_EQUAL, ENS_WEIGHTED, FINAL))
    assert eq.origins.equals(a.origins)
    # an origin where no member has a forecast is NaN everywhere
    for fs in (eq, wt, fin):
        assert np.isnan(fs.select([nobody]).q).all()
        assert np.isfinite(fs.select(a.origins[a.origins != nobody]).q).all()
    # before b starts, the equal ensemble is the mean of a and c
    early = ds.index[FIRST:late_start]
    np.testing.assert_allclose(eq.select(early).q, 0.5 * (a.select(early).q + c.select(early).q), rtol=1e-12)
    # inside c's hole: weighted = state weights of a and b renormalised
    t = hole[10]
    st = [s for s in res.states if s.as_of <= t][-1]
    for h in HORIZONS:
        wa, wb = st.by_horizon[h].weights["a"], st.by_horizon[h].weights["b"]
        expect = (wa * a.select([t]).hslice(h) + wb * b.select([t]).hslice(h)) / (wa + wb)
        np.testing.assert_allclose(wt.select([t]).hslice(h), expect, rtol=1e-12)
        np.testing.assert_allclose(eq.select([t]).hslice(h), 0.5 * (a.select([t]).hslice(h) + b.select([t]).hslice(h)), rtol=1e-12)


def test_members_on_different_origins_are_aligned_on_the_union(ds):
    a = naive_member(ds, "a").select(ds.index[FIRST:500])
    b = naive_member(ds, "b", lam=0.97).select(ds.index[300:800])
    res = run({"a": a, "b": b}, ds)
    union = ds.index[FIRST:800]
    assert res.forecasts[FINAL].origins.equals(union)
    np.testing.assert_allclose(res.forecasts[ENS_EQUAL].select(ds.index[600:610]).q, b.select(ds.index[600:610]).q)


def test_a_horizon_only_slice_missing_is_handled(ds):
    a = naive_member(ds, "a")
    b = with_nan(naive_member(ds, "b", lam=0.97), ds.index[FIRST:], horizons=(30,))  # b never forecasts 30d
    res = run({"a": a, "b": b}, ds)
    np.testing.assert_allclose(res.forecasts[ENS_WEIGHTED].hslice(30), a.hslice(30), rtol=1e-12)
    assert res.latest.by_horizon[30].crps["b"] is None
    assert res.latest.by_horizon[30].n_scored["b"] == 0


# ---------------------------------------------------------------------------------------
# live use
# ---------------------------------------------------------------------------------------


def test_live_forecast_for_a_brand_new_origin(ds):
    history = ds.truncate(ds.index[-2])
    new_origin = ds.index[-1]  # a bar the history does not contain yet
    past = naive_members(history, SPECS)
    state = fit_state(past, history, history.index[-1])
    assert state.as_of == history.index[-1]

    today = {m: naive_member(ds, m, **SPECS[m]).select([new_origin]) for m in SPECS}
    out = apply_state(state, today)
    for name in (ENS_EQUAL, ENS_WEIGHTED, FINAL):
        assert out[name].origins.equals(pd.DatetimeIndex([new_origin]))
        assert np.isfinite(out[name].q).all()

    # one member absent: the others' weights are renormalised
    partial = {m: today[m] for m in ("a", "c")}
    out2 = apply_state(state, partial)
    for h in HORIZONS:
        w = state.by_horizon[h].weights
        expect = (w["a"] * today["a"].hslice(h) + w["c"] * today["c"].hslice(h)) / (w["a"] + w["c"])
        np.testing.assert_allclose(out2[ENS_WEIGHTED].hslice(h), expect, rtol=1e-12)
        # member_weights reports exactly the weights used (what the report should show today)
        used = member_weights(state, h, ["a", "c", "rw_hist"])
        assert used == pytest.approx({"a": w["a"] / (w["a"] + w["c"]), "c": w["c"] / (w["a"] + w["c"])}, rel=1e-12)
        np.testing.assert_allclose(
            out2[ENS_WEIGHTED].hslice(h), used["a"] * today["a"].hslice(h) + used["c"] * today["c"].hslice(h), rtol=1e-12
        )
        np.testing.assert_allclose(out2[ENS_EQUAL].hslice(h), 0.5 * (today["a"].hslice(h) + today["c"].hslice(h)), rtol=1e-12)
        assert (np.diff(out2[FINAL].hslice(h), axis=-1) >= 0).all()


def test_member_unknown_to_the_state_gets_the_equal_share(ds, members):
    state = _state(ds.index[500], {"a": 0.6, "b": 0.4})
    t = ds.index[[500]]
    new = {"a": members["a"].select(t), "b": members["b"].select(t), "c": members["c"].select(t)}
    out = apply_state(state, new)
    w = {"a": 0.6 * 2 / 3, "b": 0.4 * 2 / 3, "c": 1 / 3}
    expect = sum(w[m] * new[m].q for m in w)
    np.testing.assert_allclose(out[ENS_WEIGHTED].q, expect, rtol=1e-12)
    assert member_weights(state, 7, ["a", "b", "c"]) == pytest.approx(w, rel=1e-12)
    assert member_weights(state, 7, ["rw_hist"]) == {}
    with pytest.raises(ContractError, match="horizon"):
        member_weights(state, 2, ["a"])


def test_fit_state_before_any_realized_outcome_is_neutral(ds, members):
    st = fit_state(members, ds, ds.index[FIRST + 3])
    for h in HORIZONS:
        hs = st.by_horizon[h]
        assert hs.weights == pytest.approx({m: 1 / 3 for m in members})
        # origins FIRST..FIRST+3 exist; those with pos + h <= FIRST + 3 are realized
        assert hs.n_calib == max(0, 4 - h) and hs.n_window == 0
        assert (hs.s_lo, hs.s_hi, hs.s_lo_raw, hs.s_hi_raw) == (1.0, 1.0, 1.0, 1.0)
    # as_of before the first member origin: still a valid, neutral state
    st0 = fit_state(members, ds, ds.index[10])
    assert st0.by_horizon[1].weights == pytest.approx({m: 1 / 3 for m in members})


# ---------------------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------------------


def test_errors_are_precise(ds, members):
    with pytest.raises(ContractError, match="member"):
        run({}, ds)
    with pytest.raises(ContractError, match="member"):
        run({"rw_hist": members["a"]}, ds)
    short = ForecastSet("x", members["a"].origins[:5], members["a"].q[:5, :2], horizons=(1, 7))
    with pytest.raises(ContractError, match="horizons"):
        run({"a": members["a"], "x": short}, ds)
    with pytest.raises(ContractError, match="not rows of the dataset"):
        run(members, ds.truncate(ds.index[500]))
    with pytest.raises(ContractError, match="as_of"):
        fit_state(members, ds, ds.index[-1] + pd.Timedelta(hours=1))
    with pytest.raises(TypeError, match="ForecastSet"):
        run({"a": members["a"].q}, ds)
    state = fit_state(members, ds, ds.index[-1])
    with pytest.raises(ContractError, match="horizons"):
        apply_state(state, {"x": short})
