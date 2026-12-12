"""Ensemble quality: performance weights and spread calibration do what they are designed for.

Tolerances are set from the statistical noise of each check, not tuned to pass: a spread
factor estimated from ``n_eff`` independent outcomes has a standard error of roughly
``1.15 / sqrt(n_eff)`` in log terms, and at 30 days four years hold only ~49 of them.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from candle.backtest.ensemble import ENS_EQUAL, ENS_WEIGHTED, FINAL, OUTPUTS, EnsembleConfig, _fit_weights, run
from candle.core import HORIZONS

from .helpers_ensemble import coverage, make_iid_normal_dataset, mean_crps, naive_member, naive_members, scored_origins

#: Quality is scored on origins from this row on: before it the ensemble has had little
#: history to learn from (no weights or factors are fitted before 180 realized pairs).
EVAL_FROM = 400
#: Coverage after calibration is checked from this row on, when ~1,000 pairs are realized.
LATE_FROM = 1100


@pytest.fixture(scope="module")
def iid_ds():
    return make_iid_normal_dataset(seed=0)


def _crps(res, ds, h, start=EVAL_FROM):
    origins = scored_origins(res.forecasts[ENS_WEIGHTED], ds, h, ds.index[start])
    return {name: mean_crps(res.forecasts[name], ds, h, origins) for name in OUTPUTS}


def _coverage(res, ds, h, cov, start):
    origins = scored_origins(res.forecasts[ENS_WEIGHTED], ds, h, ds.index[start])
    return {name: coverage(res.forecasts[name], ds, h, cov, origins) for name in (ENS_WEIGHTED, FINAL)}


def _compared(res, h):
    return [s.by_horizon[h] for s in res.states if s.by_horizon[h].n_window > 0]


# ---------------------------------------------------------------------------------------
# performance weights
# ---------------------------------------------------------------------------------------


def test_default_weights_meet_the_stated_criteria():
    """Two members compared on a full window of 730 origins with a fixed CRPS gap."""
    n = 730
    realize = np.arange(n) + 30  # every outcome known by row n + 29

    def worse_weight(gap, h):
        loss = np.vstack([np.full(n, 0.01), np.full(n, 0.01 * (1.0 + gap))])
        fit = _fit_weights(loss, realize, n + 29, h, EnsembleConfig())
        assert fit.n_window == n and fit.weights.sum() == pytest.approx(1.0)
        return fit.weights[1]

    assert worse_weight(0.05, 1) < 0.1  # 5% worse at one day: little weight
    assert 0.44 < worse_weight(0.003, 1) < 0.5  # 0.3% apart: close to equal
    assert worse_weight(0.0, 1) == pytest.approx(0.5)
    # the same 5% gap on 730 overlapping 30-day outcomes (~24 independent ones) is weak
    # evidence, so the weight moves much less
    assert 0.3 < worse_weight(0.05, 30) < 0.45


@pytest.mark.parametrize(
    "defect, horizons",
    [
        ({"vol_mult": 3.0}, HORIZONS),
        # a directional bias is only asserted at 1 and 7 days: over a 730-origin window of
        # 30-day outcomes (~24 independent ones) a biased member can genuinely score better
        # in a trending stretch, so its 30-day weight is legitimately unstable
        ({"shift": 1.0}, (1, 7)),
    ],
    ids=["scale_x3", "shift"],
)
def test_a_clearly_bad_member_ends_with_little_weight(synth_ds, defect, horizons):
    res = run(naive_members(synth_ds, {"a": {}, "b": {"lam": 0.95}, "bad": defect}), synth_ds)
    floor = EnsembleConfig().shrink / 3
    for h in horizons:
        compared = _compared(res, h)
        assert len(compared) > 200
        w_bad = np.array([hs.weights["bad"] for hs in compared])
        assert w_bad.max() < (0.05 if h < 30 else 0.12), f"h={h}: bad member weight up to {w_bad.max():.3f}"
        if h == 1:
            np.testing.assert_allclose(w_bad, floor, atol=2e-3)
        s = _crps(res, synth_ds, h)
        assert s[ENS_WEIGHTED] < 0.97 * s[ENS_EQUAL], f"h={h}: weighting gained only {s[ENS_WEIGHTED] / s[ENS_EQUAL] - 1:+.2%}"


def test_members_of_equal_quality_keep_near_equal_weights(synth_ds):
    res = run(naive_members(synth_ds, {"a": {}, "b": {"lam": 0.95}, "c": {"lam": 0.93}}), synth_ds)
    for h in HORIZONS:
        compared = _compared(res, h)
        assert len(compared) > 200
        deviation = max(abs(w - 1 / 3) for hs in compared for w in hs.weights.values())
        assert deviation < 0.04, f"h={h}: a weight strayed {deviation:.3f} from 1/3"
        s = _crps(res, synth_ds, h)
        assert abs(s[ENS_WEIGHTED] / s[ENS_EQUAL] - 1) < 1e-3


def test_a_member_with_too_little_history_gets_the_equal_share(synth_ds):
    late_start = 1500
    members = dict(
        naive_members(synth_ds, {"a": {}, "b": {"lam": 0.95}}),
        late=naive_member(synth_ds, "late", first=late_start, vol_mult=3.0),
    )
    res = run(members, synth_ds)
    cfg = EnsembleConfig()
    for h in HORIZONS:
        n_equal = n_compared = 0
        for st in res.states:
            hs = st.by_horizon[h]
            p = synth_ds.pos(st.as_of)
            assert hs.n_scored["late"] == min(max(0, p - h - late_start + 1), cfg.weight_window)
            if hs.n_scored["late"] < cfg.min_scored:
                n_equal += 1
                assert hs.weights["late"] == pytest.approx(1 / 3, abs=1e-12)
                assert hs.crps["late"] is None
            else:
                # compared from now on: the 3x member is penalised at once, and its weight is
                # small after a year (early 30-day comparisons rest on ~6 independent outcomes
                # and are deliberately soft)
                n_compared += 1
                assert hs.crps["late"] is not None and hs.weights["late"] < 0.25
                if hs.n_scored["late"] >= 365:
                    assert hs.weights["late"] < 0.12
        assert n_equal > 0 and n_compared > 0
        assert res.latest.by_horizon[h].weights["late"] < 0.07


# ---------------------------------------------------------------------------------------
# spread calibration
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("vol_mult", [0.6, 1.6], ids=["too_narrow", "too_wide"])
def test_calibration_repairs_a_wrong_width(iid_ds, vol_mult):
    res = run(naive_members(iid_ds, {"a": {"vol_mult": vol_mult}, "b": {"vol_mult": vol_mult, "lam": 0.97}}), iid_ds)
    for h in HORIZONS:
        # at 30 days (~49 independent outcomes) calib_prior_n keeps under half of the correction
        gain, narrow, wide = (0.97, 1.3, 0.9) if h < 30 else (0.98, 1.15, 0.95)
        s = _crps(res, iid_ds, h)
        assert s[FINAL] < gain * s[ENS_WEIGHTED], f"h={h}: calibration gained only {s[FINAL] / s[ENS_WEIGHTED] - 1:+.2%}"
        hs = res.latest.by_horizon[h]
        if vol_mult < 1:
            assert hs.s_lo > narrow and hs.s_hi > narrow
        else:
            assert hs.s_lo < wide and hs.s_hi < wide
        for cov, tol in ((0.8, 0.03), (0.95, 0.015)):
            c = _coverage(res, iid_ds, h, cov, LATE_FROM)
            if vol_mult < 1:
                assert c[ENS_WEIGHTED] < cov - 0.15  # the members really under-cover
            else:
                assert c[ENS_WEIGHTED] > cov + 0.04  # ... or over-cover
            assert abs(c[FINAL] - cov) <= abs(c[ENS_WEIGHTED] - cov)  # equal only when both cover every outcome
            if h == 1:  # at 7 and 30 days the shrunk correction is deliberately partial (calib_prior_n)
                assert abs(c[FINAL] - cov) < tol, f"h={h}: {cov:.0%} coverage {c[FINAL]:.3f} after calibration"


def test_calibration_leaves_well_scaled_members_almost_alone(iid_ds):
    res = run(naive_members(iid_ds, {"a": {}, "b": {"lam": 0.97}}), iid_ds)
    cfg = EnsembleConfig()
    # (bounds on the last state's factors, allowed CRPS cost): about 2-3 standard errors
    tolerance = {1: ((0.93, 1.07), 0.002), 7: ((0.85, 1.15), 0.005), 30: ((0.75, 1.3), 0.01)}
    for h in HORIZONS:
        (lo, hi), cost = tolerance[h]
        last = res.latest.by_horizon[h]
        assert lo < last.s_lo < hi and lo < last.s_hi < hi, f"h={h}: factors {last.s_lo:.3f}, {last.s_hi:.3f}"
        s = _crps(res, iid_ds, h)
        assert s[FINAL] <= (1.0 + cost) * s[ENS_WEIGHTED], f"h={h}: calibration cost {s[FINAL] / s[ENS_WEIGHTED] - 1:+.2%}"
        # at every state the factors stay within the noise of their own evidence: 3.5 standard
        # errors (a systematic bias of 20% would sit ~6 standard errors out at the end)
        fitted = [st.by_horizon[h] for st in res.states if st.by_horizon[h].n_calib >= cfg.min_scored]
        assert len(fitted) > 1000
        for hs in fitted:
            se = 1.15 / np.sqrt(hs.n_calib / h)
            assert max(abs(np.log(hs.s_lo)), abs(np.log(hs.s_hi))) < 3.5 * se, (h, hs.s_lo, hs.s_hi, hs.n_calib)


def test_a_one_sided_defect_moves_the_two_factors_apart(iid_ds):
    # forecasts centred half a standard deviation too high: outcomes fall below the median
    # too often, so the lower side must widen and the upper side narrow
    res = run(naive_members(iid_ds, {"a": {"shift": 0.5}, "b": {"shift": 0.5, "lam": 0.97}}), iid_ds)
    for h in HORIZONS:
        hs = res.latest.by_horizon[h]
        assert hs.s_lo > 1.3 and hs.s_hi < 0.75, f"h={h}: factors {hs.s_lo:.3f}, {hs.s_hi:.3f}"
        s = _crps(res, iid_ds, h)
        assert s[FINAL] < 0.95 * s[ENS_WEIGHTED]


def test_calibration_also_helps_on_fat_tailed_data(synth_ds):
    # GARCH returns with Student-t shocks: a normal-shaped forecast is mis-shaped there, so
    # two factors cannot make every interval exact, but they must still help
    res = run(naive_members(synth_ds, {"a": {"vol_mult": 0.6}, "b": {"vol_mult": 0.6, "lam": 0.97}}), synth_ds)
    for h in HORIZONS:
        s = _crps(res, synth_ds, h)
        assert s[FINAL] < 0.98 * s[ENS_WEIGHTED]
        for cov in (0.8, 0.95):
            c = _coverage(res, synth_ds, h, cov, EVAL_FROM)
            assert abs(c[FINAL] - cov) < abs(c[ENS_WEIGHTED] - cov)


# ---------------------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------------------


def test_run_on_2000_origins_with_6_members_is_fast(synth_ds):
    specs = {
        "m1": {},
        "m2": {"lam": 0.97},
        "m3": {"lam": 0.90},
        "m4": {"vol_mult": 0.8},
        "m5": {"vol_mult": 1.25},
        "m6": {"shift": 0.2},
    }
    members = naive_members(synth_ds, specs, first=200)
    assert len(members["m1"]) == 2000
    started = time.perf_counter()
    res = run(members, synth_ds)
    elapsed = time.perf_counter() - started
    assert len(res.forecasts[FINAL]) == 2000
    assert len(res.states) == len(range(0, 2000, EnsembleConfig().update_every))
    assert elapsed < 10.0, f"run took {elapsed:.1f}s for 2000 origins x 6 members"
