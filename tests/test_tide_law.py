"""Tide's conditioning, path semantics and held-out replay on synthetic bars."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from candle.tide.feeds import START, SYMBOLS
from candle.tide.frame import BARRIERS, HOUR, calendar, panels
from candle.tide.law import EITHER, WARNING, Paths, design, events, fit
from candle.tide.replay import fingerprint, learn, verify

SPLIT = START + 12_000 * HOUR
END = SPLIT + pd.Timedelta(days=45)
SIDES = ("pump", "dump", "either")


@pytest.fixture(scope="module")
def raw():
    # An extra open at END is deliberately unfinished.
    idx = pd.date_range(START, END, freq="h", name="time")
    rng = np.random.default_rng(719)
    common = rng.normal(0, 0.005, len(idx))

    def bars(start):
        change = common + rng.normal(0, 0.003, len(idx))
        close = start * np.exp(change.cumsum())
        opening = np.r_[start, close[:-1]]
        volume = rng.lognormal(8, 0.8, len(idx))
        return pd.DataFrame({
            "open": opening, "close": close,
            "high": np.maximum(close, opening) * rng.uniform(1.001, 1.008, len(idx)),
            "low": np.minimum(close, opening) * rng.uniform(.992, .999, len(idx)),
            "volume": volume, "quote_volume": volume * (opening + close) / 2,
            "trades": rng.integers(10, 1000, len(idx)).astype(float),
            "taker_buy_volume": volume * rng.uniform(.25, .75, len(idx)),
        }, index=idx)

    return bars(20_000), {symbol: bars(10 + i) for i, symbol in enumerate(SYMBOLS)}


@pytest.fixture(scope="module")
def history(raw):
    return panels(*raw, through=END)


@pytest.fixture(scope="module")
def laws(raw):
    return learn(*raw, cutoff=SPLIT)


def test_close_grid_reference_bar_and_synchronous_rebalanced_basket(raw):
    btc, _ = raw
    flat = btc.iloc[:7].copy()
    flat[["open", "high", "low", "close"]] = 100.
    flat["quote_volume"] = flat.volume * 100
    coin, eth = flat.copy(), flat.copy()
    coin.loc[START + HOUR, ["high", "low"]] = [200., 10.]  # Origin bar never counts.
    coin.loc[START + 2 * HOUR, "high"] = 102.
    coin.loc[START + 5 * HOUR, "low"] = 98.
    coin.loc[START + 6 * HOUR, "high"] = 500.  # Forming at the supplied cutoff.
    eth.loc[START + 2 * HOUR, ["close", "high"]] = [108., 900.]
    eth.loc[START + 3 * HOUR, ["close", "low"]] = [108 * .92, 1.]
    bucket = dict.fromkeys(SYMBOLS, flat) | {"ETH": eth}
    view = panels(coin, bucket, through=START + 6 * HOUR + pd.Timedelta(minutes=59))
    origin = START + 2 * HOUR
    assert list(view["btc"].price.index) == list(flat.index[1:])
    path = view["btc"].paths(4)
    assert path.at[origin, "peak"] == pytest.approx(np.log(1.02))
    assert path.at[origin, "trough"] == pytest.approx(np.log(.98))
    assert events(path, 4).loc[origin].all()
    assert path.loc[origin + HOUR].isna().all()
    basket = view["market"].paths(2).loc[origin]
    assert basket.price == 100
    assert basket.actual == pytest.approx(100 * 1.01 * .99)
    assert basket.peak == pytest.approx(np.log(1.01))
    assert basket.trough == pytest.approx(np.log(1.01 * .99))


def test_bad_bars_and_missing_constituent_do_not_create_paths_or_change_weights(raw):
    btc, basket = raw
    t = START + 20 * HOUR
    bad = btc.iloc[:36].copy()
    bad.loc[t, "taker_buy_volume"] = -1.
    broken = basket | {"SOL": basket["SOL"].drop(index=t)}
    view = panels(bad, broken, through=t + 10 * HOUR)
    for panel in view.values():
        assert pd.isna(panel.price.at[t + HOUR])
        assert pd.notna(panel.price.at[t + 4 * HOUR])
        assert panel.paths(4).loc[t].isna().all()
        assert panel.paths(4).loc[t + 4 * HOUR].notna().all()
    assert pd.isna(view["market"].price.at[t + 2 * HOUR])
    with pytest.raises(ValueError, match="eight"):
        panels(btc, {"ETH": basket["ETH"]}, through=t)


def test_calendar_respects_new_york_dst_and_future_window_exposure():
    times = pd.to_datetime(["2021-03-12 14:00", "2021-03-15 13:00"], utc=True)
    assert calendar(times, 1).us_open.tolist() == [1., 1.]
    friday = pd.to_datetime(["2021-03-12 22:00"], utc=True)
    assert calendar(friday, 4).weekend.item() == .5


@pytest.mark.parametrize("hours,barrier", BARRIERS.items())
def test_exact_touch_roundoff_and_just_inside(hours, barrier):
    up, down = np.log1p(barrier), np.log1p(-barrier)
    frame = pd.DataFrame({
        "end": [0.] * 3, "peak": [up, np.nextafter(up, 0), up - 1e-7],
        "trough": [down, np.nextafter(down, 0), down + 1e-7],
    })
    assert events(frame, hours).to_numpy().tolist() == [[True, True], [True, True], [False, False]]
    law = Paths.measure(frame, np.ones(3), barrier)
    for side, level in zip(SIDES, (up, -down, 1.)):
        assert law.touch(np.array([level]), side).item() == pytest.approx(2 / 3)


def test_conditional_masses_keep_whipsaws_paired_before_sorting(history, laws):
    # Positive-close paths touch both, upper, lower, neither. Negative ones touch only lower.
    model = laws["btc", 1]
    up, down = np.log1p(.01), np.log1p(-.01)
    pos = pd.DataFrame({"end": [.001] * 4, "peak": [up, up, .002, .002], "trough": [down, 0, down, 0]})
    neg = pd.DataFrame({"end": [-.002], "peak": [0.], "trough": [down]})
    weights = np.array([.5, 1., 1.5, 2.])
    model = replace(
        model,
        tilt=replace(model.tilt, beta=np.zeros_like(model.tilt.beta), intercept=np.log(3.) / 2),
        size=replace(model.size, beta=np.zeros_like(model.size.beta), intercept=0.),
        positive=Paths.measure(pos.mul(weights, axis=0), weights, .01),
        negative=Paths.measure(neg, np.ones(1), .01),
    )
    panel = history["btc"]
    row = model.predict(panel, design(panel, 1), pd.DatetimeIndex([SPLIT])).iloc[0]
    assert row.prob_up == pytest.approx(.75)
    assert row.prob_pump == pytest.approx(.75 * .5)
    assert row.prob_dump == pytest.approx(.75 * .5 + .25)
    assert row.prob_either == pytest.approx(.75 * .75 + .25)
    assert row.signal == "Up" and row["median"] > row.price


def test_all_horizons_have_coherent_probabilities_ranges_and_checkpoints(history, laws):
    assert set(laws) == {(a, h) for a in ("btc", "market") for h in (1, 4, 24, 168, 720)}
    idx = pd.date_range(SPLIT, periods=64, freq="h")
    for (asset, hours), model in laws.items():
        panel = history[asset]
        f = model.predict(panel, design(panel, hours), idx)
        q = f[["lo_95", "lo_80", "median", "hi_80", "hi_95"]].to_numpy()
        assert np.isfinite(q).all() and (q > 0).all() and (np.diff(q, axis=1) >= 0).all()
        assert (f["median"] > f.price).equals(f.prob_up > .5)
        assert f.filter(regex="^prob_").apply(lambda col: col.between(0, 1)).all().all()
        assert (f.prob_either >= f[["prob_pump", "prob_dump"]].max(axis=1) - 1e-12).all()
        assert (f.prob_either <= f.prob_pump + f.prob_dump + 1e-12).all()
        for side in SIDES:
            prob = f["prob_" + side]
            assert f["warn_" + side].equals(prob >= (EITHER if side == "either" else WARNING))
            if hours == 4:
                first, second = (f[f"prob_{side}_by_{k}h"] for k in (1, 2))
                assert ((first <= second) & (second <= prob)).all()


def test_checkpoint_frequencies_condition_on_four_hour_sign_and_scale(history, laws):
    panel, model = history["btc"], laws["btc", 4]
    state = design(panel, 4)
    origins = panel.price.index
    train = origins[(origins + 4 * HOUR < SPLIT) & state.valid()]
    positive = (panel.paths(4).loc[train, "end"] > 0).to_numpy()
    assert model.n == len(train) and model.baseline_up == pytest.approx(positive.mean())
    today = pd.DatetimeIndex([SPLIT])
    row = model.predict(panel, state, today).iloc[0]
    scale = np.exp(model.size(state.environment.loc[today])[0] - model.size(state.environment.loc[train]))
    for h in (1, 2, 4):
        prefixes = panel.paths(h).loc[train]
        up = prefixes.peak.to_numpy() * scale >= np.log1p(.02)
        down = prefixes.trough.to_numpy() * scale <= np.log1p(-.02)
        for side, hit in zip(SIDES, (up, down, up | down)):
            expected = row.prob_up * hit[positive].mean() + (1 - row.prob_up) * hit[~positive].mean()
            field = f"prob_{side}" if h == 4 else f"prob_{side}_by_{h}h"
            assert row[field] == pytest.approx(expected)


def _shocked(frame, stamp):
    changed = frame.copy()
    changed.loc[stamp:, ["open", "high", "low", "close", "quote_volume"]] *= 4.
    return changed


def test_future_shock_does_not_change_any_state_or_forecast(raw, laws):
    btc, basket = raw
    t = SPLIT + 7 * HOUR
    prefix = panels(btc, basket, through=t)
    altered = panels(_shocked(btc, t), basket | {"ADA": _shocked(basket["ADA"], t)}, through=END)
    idx = pd.DatetimeIndex([t])
    for (asset, hours), model in laws.items():
        before, after = prefix[asset], altered[asset]
        assert after.paths(hours).at[t, "actual"] > 0
        assert pd.isna(before.paths(hours).at[t, "actual"])
        a, b = design(before, hours), design(after, hours)
        pd.testing.assert_frame_equal(a.impulse.loc[idx], b.impulse.loc[idx])
        pd.testing.assert_frame_equal(a.environment.loc[idx], b.environment.loc[idx])
        pd.testing.assert_frame_equal(model.predict(before, a, idx), model.predict(after, b, idx))


def test_first_test_close_and_future_labels_are_excluded_from_fit(raw, laws):
    btc, basket = raw
    # Open SPLIT-1h closes exactly at SPLIT and must be excluded even from calibration.
    t = SPLIT - HOUR
    shock = _shocked(btc, t), basket | {"ETH": _shocked(basket["ETH"], t)}
    assert fingerprint(*raw, t) == fingerprint(*shock, t)
    assert fingerprint(*raw, SPLIT) != fingerprint(*shock, SPLIT)
    assert fingerprint(*raw, END) != fingerprint(btc, basket | {"ETH": basket["ETH"].iloc[1:]}, END)
    changed = panels(*shock, through=END)
    with threadpool_limits(limits=1):
        for key in (("btc", 4), ("market", 720)):
            ref = laws[key]
            actual = fit(changed[key[0]], key[1], SPLIT)
            assert actual.n == ref.n and pd.Timestamp(actual.last_outcome) == t
            assert pd.Timestamp(actual.last) == t - key[1] * HOUR
            for field in ("size", "tilt"):
                np.testing.assert_allclose(getattr(actual, field).beta, getattr(ref, field).beta, atol=1e-11)
            for a, b in [(actual.positive, ref.positive), (actual.negative, ref.negative)]:
                for name in ("magnitude", "rise", "fall", "either"):
                    np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-11)


def test_verification_holds_out_disjoint_windows_skips_holes_and_round_trips(raw, history, tmp_path):
    btc, basket = raw
    # Leave the first 30-day outcome intact so even the longest horizon is testable.
    hole = SPLIT + 34 * 24 * HOUR
    gapped = basket | {"LINK": basket["LINK"].drop(index=hole)}
    result = verify(btc, gapped, start=SPLIT, end=END, resamples=0)
    report, rows = result.report, result.rows
    assert report["train_sha256"] == fingerprint(*raw, SPLIT - HOUR)
    assert report["data_sha256"] == fingerprint(btc, gapped, END)
    assert report["predictions_sha256"] == hashlib.sha256(rows.to_csv(float_format="%.12g").encode()).hexdigest()
    for (asset, hours), group in rows.groupby(["asset", "hours"]):
        score = report["assets"][asset][str(hours)]
        assert pd.Timestamp(score["last_train_outcome"]) == SPLIT - HOUR
        assert group.index[0] == SPLIT and group.deadline.max() <= END
        assert ((group.index - SPLIT) % (hours * HOUR) == pd.Timedelta(0)).all()
        assert (group.deadline == group.index + hours * HOUR).all()
        assert score["scheduled"] == (END - SPLIT) // (hours * HOUR)
        assert score["n"] == len(group) == score["scheduled"] - score["skipped"]
        assert score["pump"]["brier"] == pytest.approx(((group.prob_pump - group.pump) ** 2).mean())
        if asset == "market" and hours == 4:
            assert score["skipped"] > 0 and hole not in group.index
            assert group.price.eq(100.).all()
            past = history["market"].paths(4).loc[:SPLIT - 4 * HOUR].tail(30 * 24)
            assert group.at[SPLIT, "recent_pump"] == pytest.approx((past.peak >= np.log1p(.02)).mean())
            for side in SIDES:
                assert group[f"{side}_by_1h"].astype(bool).le(group[f"{side}_by_2h"].astype(bool)).all()
                assert group[f"{side}_by_2h"].astype(bool).le(group[side]).all()
    result.save(tmp_path)
    assert json.loads((tmp_path / "evaluation.json").read_text()) == report
    # Parquet restores absent boolean checkpoints as None instead of NaN.
    saved = pd.read_parquet(tmp_path / "predictions.parquet")
    assert hashlib.sha256(saved.to_csv(float_format="%.12g").encode()).hexdigest() == report["predictions_sha256"]


def test_rejects_bad_grids_and_invalid_requests(raw, history, laws):
    btc, basket = raw
    for bad in (btc.tz_localize(None), btc.shift(freq="5min"), btc.iloc[::-1], pd.concat([btc, btc.tail(1)])):
        with pytest.raises(ValueError, match="open|grid"):
            panels(bad, basket, through=SPLIT)
    with pytest.raises(ValueError, match="hours"):
        fingerprint(*raw, SPLIT + pd.Timedelta(minutes=10))
    with pytest.raises(ValueError, match="30"):
        verify(*raw, start=SPLIT, end=SPLIT + 719 * HOUR)
    model, panel = laws["btc", 4], history["btc"]
    state = design(panel, 4)
    with pytest.raises(ValueError, match="Insufficient"):
        fit(panel, 4, START + 500 * HOUR, features=state)
    with pytest.raises(ValueError, match="later"):
        model.predict(panel, state, pd.DatetimeIndex([SPLIT - HOUR]))
    with pytest.raises(ValueError, match="asset"):
        model.predict(history["market"], state, pd.DatetimeIndex([SPLIT]))
    with pytest.raises(ValueError, match="specification"):
        model.tilt(state.impulse.iloc[:1, ::-1])
