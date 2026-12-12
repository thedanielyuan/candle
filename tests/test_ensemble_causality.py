"""Ensemble causality: nothing realized after time T may change what the ensemble does up to T.

The rule under test: a state fitted ``as_of = T`` uses the pair (origin ``s``, horizon ``h``)
only if ``ds.pos(s) + h <= ds.pos(T)``, and the forecast ``run`` issues for origin ``t`` comes
from the latest state with ``as_of <= t``.
"""

from __future__ import annotations

import numpy as np
import pytest

from candle.backtest.ensemble import OUTPUTS, EnsembleConfig, fit_state, run
from candle.core import HORIZONS
from candle.testing import corrupt_after, make_synthetic_dataset

from .helpers_ensemble import FIRST, naive_members, perturbed

SPECS = {"a": {}, "b": {"lam": 0.97, "vol_mult": 0.8}, "c": {"shift": 0.3}}


@pytest.fixture(scope="module")
def ds():
    return make_synthetic_dataset(n=1300, seed=3)


@pytest.fixture(scope="module")
def members(ds):
    return naive_members(ds, SPECS)


@pytest.mark.parametrize(
    "update_every, cut",
    [
        (1, 1001),  # the default daily refresh: every origin is a refresh date
        (7, FIRST + 7 * 91),  # weekly, cut on a refresh date: a leak of even one bar shows here
        (7, FIRST + 7 * 91 + 3),  # weekly, cut between two refreshes
    ],
    ids=["daily", "weekly-on-refresh", "weekly-between-refreshes"],
)
def test_run_up_to_T_is_unchanged_when_everything_after_T_changes(ds, members, update_every, cut):
    cfg = EnsembleConfig(update_every=update_every)
    base_run = run(members, ds, cfg)
    T = ds.index[cut]
    bad_ds = corrupt_after(ds, T)
    bad_members = naive_members(bad_ds, SPECS)
    later = ds.index[cut + 1 :]
    # the corruption is real: member forecasts and outcomes after T differ wildly
    assert not np.allclose(bad_members["a"].select(later).q, members["a"].select(later).q)
    assert not np.allclose(bad_ds.target(1).loc[later].iloc[:-1], ds.target(1).loc[later].iloc[:-1])

    bad = run(bad_members, bad_ds, cfg)
    cut_short = run({m: fs.select(fs.origins[fs.origins <= T]) for m, fs in members.items()}, ds.truncate(T), cfg)
    for name in OUTPUTS:
        ref = base_run.forecasts[name]
        keep = ref.origins[ref.origins <= T]
        np.testing.assert_array_equal(bad.forecasts[name].select(keep).q, ref.select(keep).q)
        np.testing.assert_array_equal(cut_short.forecasts[name].q, ref.select(keep).q)
        assert not np.allclose(bad.forecasts[name].select(later).q, ref.select(later).q)
    ref_states = [s for s in base_run.states if s.as_of <= T]
    assert [s for s in bad.states if s.as_of <= T] == ref_states
    assert list(cut_short.states) == ref_states


@pytest.mark.parametrize("h", HORIZONS)
def test_a_pair_is_used_exactly_when_it_is_realized(ds, members, h):
    p_t = 1000
    T = ds.index[p_t]
    base = fit_state(members, ds, T)
    edge = ds.index[p_t - h]  # pos(edge) + h == pos(T): realized exactly at T
    open_ = ds.index[p_t - h + 1]  # realized one bar after T

    # a forecast whose outcome is not known at T cannot influence the state
    assert fit_state(dict(members, a=perturbed(members["a"], open_, h, 3.0)), ds, T) == base

    # the same change on the pair realized exactly at T is used, for that horizon only
    moved = fit_state(dict(members, a=perturbed(members["a"], edge, h, 3.0)), ds, T)
    assert moved.by_horizon[h].crps["a"] > base.by_horizon[h].crps["a"]
    for other in HORIZONS:
        if other != h:
            assert moved.by_horizon[other] == base.by_horizon[other]

    # and the counts are exactly the realized pairs (capped by the windows)
    cfg = EnsembleConfig()
    realized = p_t - h - FIRST + 1
    hs = base.by_horizon[h]
    assert hs.n_calib == min(realized, cfg.calib_window)
    assert hs.n_scored == {m: min(realized, cfg.weight_window) for m in SPECS}
    assert hs.n_window == min(realized, cfg.weight_window)


def test_state_at_T_uses_the_close_at_T_and_nothing_later(ds, members):
    p_t = 1000
    T = ds.index[p_t]
    base = fit_state(members, ds, T)
    after = corrupt_after(ds, T)
    assert fit_state(naive_members(after, SPECS), after, T) == base
    # rewrite the close at T as well: the pairs realized exactly at T now differ
    at = corrupt_after(ds, ds.index[p_t - 1])
    moved = fit_state(naive_members(at, SPECS), at, T)
    for h in HORIZONS:
        assert moved.by_horizon[h] != base.by_horizon[h]
