"""Synthetic UTC hourly regression tests for the frozen contest contract."""

import numpy as np
import pandas as pd
import pytest

from candle import direction
from candle.lab import barrier, boost, frame, micro, quantile, reference, regime, sequence

HOUR = pd.Timedelta(hours=1)
MONTH = pd.Timestamp("2024-07-01", tz="UTC")


@pytest.fixture(scope="module")
def hourly():
    index = pd.date_range(MONTH - 180 * 24 * HOUR, MONTH + 96 * HOUR, freq="h", unit="ns")
    rng = np.random.default_rng(832)
    n = len(index)
    prices = 100 * np.exp(np.r_[0, rng.normal(0, .006, n)].cumsum())
    start, close = prices[:-1], prices[1:]
    volume = rng.lognormal(4, .5, n)
    return pd.DataFrame({
        "open": start, "close": close, "volume": volume,
        "high": np.maximum(start, close) * (1 + rng.uniform(0, .005, n)),
        "low": np.minimum(start, close) * (1 - rng.uniform(0, .005, n)),
        "taker_buy_volume": volume * rng.uniform(.1, .9, n),
    }, index=index)


@pytest.fixture(scope="module")
def design(hourly):
    return frame.design(hourly, hourly.index[-1] + HOUR)


def test_only_closed_bars_in_features(hourly, design):
    bars, x = frame.design(hourly, MONTH + HOUR / 2)
    assert bars.index[-1] == MONTH
    assert bars.close.iloc[-1] == hourly.close.loc[MONTH - HOUR]
    pd.testing.assert_frame_equal(x, design[1].loc[:MONTH])
    assert x.iloc[:168].isna().all().all()
    assert x.iloc[168:].notna().all().all()


@pytest.mark.parametrize("h,threshold", [(1, .01), (4, .02), (24, .05)])
def test_labels_cover_only_next_h_bars(h, threshold):
    index = pd.date_range(MONTH, periods=h + 2, freq="h")
    bars = pd.DataFrame({"close": 100., "high": 100., "low": 100.}, index=index)
    # Large excursions at the origin and immediately after expiry must be ignored.
    bars.loc[index[[0, -1]], ["high", "low"]] = [120., 80.]
    bars.loc[index[1], "low"] = 100 * (1 - threshold)
    bars.loc[index[h], ["high", "close"]] = [100 * (1 + threshold), 100.5]
    y = frame.labels(bars, h)
    assert y.iloc[0].to_dict() == pytest.approx({
        "move": .005, "up": 1., "pump": 1., "dump": 1., "high": threshold, "low": -threshold,
    })
    assert y.iloc[1].up == 0
    bars.loc[index[1], "low"] += .01
    bars.loc[index[h], "high"] -= .01
    assert frame.labels(bars, h).iloc[0][["pump", "dump"]].eq(0).all()
    assert y.iloc[-h:].isna().all().all()


@pytest.mark.parametrize("h", [1, 4, 24])
def test_outage_invalidates_entire_path_and_feature_window(hourly, h):
    gap = MONTH - 200 * HOUR
    bars, x = frame.design(hourly.drop(gap - HOUR), MONTH)
    assert bars.loc[gap].isna().all()
    assert x.loc[gap:gap + 168 * HOUR].isna().all().all()
    assert x.loc[[gap - HOUR, gap + 169 * HOUR]].notna().all().all()
    y = frame.labels(bars, h)
    assert y.loc[gap - h * HOUR:gap].isna().all().all()
    assert y.loc[[gap - (h + 1) * HOUR, gap + HOUR]].notna().all().all()


@pytest.mark.parametrize("h", [1, 4, 24])
def test_training_purges_incomplete_paths_and_embargo(h):
    first = pd.Timestamp("2022-07-01", tz="UTC")
    last = MONTH - (24 + h) * HOUR
    index = pd.date_range(first - HOUR, MONTH + HOUR, freq="h")
    x = pd.DataFrame({"r1": np.arange(len(index), dtype=float)}, index=index)
    y = pd.DataFrame({"move": -x.r1})
    x.loc[first + HOUR] = np.nan
    y.loc[last - HOUR] = np.nan
    train, targets = frame.training(x, y, MONTH, h)
    expected = pd.date_range(first, last, freq="h").drop([first + HOUR, last - HOUR])
    pd.testing.assert_frame_equal(train, x.loc[expected])
    pd.testing.assert_frame_equal(targets, y.loc[expected])


@pytest.fixture(scope="module", params=[1, 4, 24])
def fold(design, request):
    bars, x = design
    h = request.param
    train, y = frame.training(x, frame.labels(bars, h), MONTH, h)
    return train, y, x.loc[MONTH::h], h


def test_historical_baselines(fold, design):
    train, y, test, h = fold
    out = reference.baselines(train, y, test, h)
    assert set(out) == {"coin", "persistence", "v1", "v2"}
    prior = [.5, 0., *np.quantile(y.move, [.1, .9]), y.pump.mean(), y.dump.mean()]
    np.testing.assert_allclose(out["coin"], np.tile(prior, (len(test), 1)))
    past = test[f"r{h}"].to_numpy()
    np.testing.assert_allclose(out["persistence"][:, 0], .5 + .05 * np.sign(past))
    np.testing.assert_allclose(out["persistence"][:, 1], np.expm1(past))
    np.testing.assert_allclose(out["persistence"][:, 2:], out["coin"][:, 2:])
    # Recreate the legacy probabilities on this fold's embargoed training index.
    bars, _ = design
    features, _, _ = direction._features(bars, np.log(bars.close))
    legacy = pd.DataFrame(features, index=bars.index)
    logit = direction._logit(legacy.loc[train.index].to_numpy(), y.up.to_numpy(),
                             legacy.loc[test.index].to_numpy())
    np.testing.assert_allclose(out["v1"][:, 0], logit)
    hits = ((train[f"r{h}"] < 0) == (y.up > 0)).sum()
    reversal = (hits + .5) / (len(y) + 1)
    expected = direction._select(h, logit, np.where(past < 0, reversal, 1 - reversal))
    np.testing.assert_allclose(out["v2"][:, 0], expected)
    np.testing.assert_allclose(out["v2"][:, 1:], out["v1"][:, 1:])


@pytest.mark.parametrize("model", [regime, boost, quantile, sequence, micro, barrier, reference],
                         ids=lambda model: model.__name__.split(".")[-1])
def test_prediction_is_independent_of_test_size_and_order(fold, model):
    train, y, test, h = fold

    def predict(rows):
        if model is reference:
            return reference.baselines(train, y, rows, h)
        return {model.__name__: model.predict(train, y, rows, h)}

    batch = predict(test)
    alone = predict(test.iloc[[1]])
    reversed_batch = predict(test.iloc[::-1])
    for name, rows in batch.items():
        frame.validate(rows, len(test))
        np.testing.assert_allclose(alone[name], rows[[1]], rtol=1e-10, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(reversed_batch[name], rows[::-1], rtol=1e-10,
                                   atol=1e-12, err_msg=name)
