"""Mirror uses only information available at the forecast close."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, data, mirror, pipeline
from candle.core import utc_index, utc_timestamp

from .helpers_features import HOUR, make_raw_tables

NOW = utc_timestamp("2021-02-02 03:28")


@pytest.fixture(scope="module")
def hourly():
    return make_raw_tables(now="2021-02-03")["btc_1h"]


def test_mirrored_training_learns_both_sides_and_one_ordered_distribution():
    x = pd.DataFrame({"pressure": [1.0] * 200, "response": [-1.0] * 200, "scale": 0.02, "slot": 0})
    fit = mirror._fit(x, np.linspace(0.005, 0.02, len(x)), 1)
    test = pd.DataFrame({
        "pressure": [1.0, -1.0, 0.0], "response": [-1.0, 1.0, 0.0], "scale": 0.02, "slot": 0,
    })
    a, b, neutral = fit.predict(test)
    assert a[3] > 0.8 and a[1] > 0
    assert b[3] == pytest.approx(1 - a[3]) and b[1] < 0
    assert neutral[3] == pytest.approx(0.5)
    np.testing.assert_allclose(a[:3], -b[2::-1], atol=0.0001)
    assert np.all(np.diff(fit.cdf, axis=0) >= 0)
    np.testing.assert_allclose(fit.cdf[-1], 1)
    # Confirm the batched inversion against direct CDF mixing.
    for weights, prediction in zip(mirror._cells(test), fit.predict(test)):
        cdf = (fit.cdf * weights).sum(axis=1)
        exact = fit.returns[np.searchsorted(cdf, [0.1, 0.5, 0.9])] * 0.02
        np.testing.assert_allclose(prediction[:3], exact)


def test_live_and_historical_predictions_match_even_with_future_rows(hourly):
    at = NOW.floor("h")
    restricted = hourly.loc[:at - HOUR]
    live = mirror.forecast(restricted, as_of=NOW)
    replay = mirror.forecast(hourly, as_of=NOW, backtest_from="2020-12-01")
    assert replay["origin"] == "2021-02-02T03:00:00Z"
    assert replay["origin_price"] == restricted.iloc[-1].close
    assert [r["hours"] for r in live["horizons"]] == [1, 4, 24, 168, 720]
    for actual, row in zip(live["horizons"], replay["horizons"]):
        b = row.pop("backtest")
        h = row["hours"]
        assert b["n"] == (at - utc_timestamp("2020-12-01")) // (h * HOUR)
        assert b["skipped"] == 0
        assert utc_timestamp(row["target_time"]) == at + h * HOUR
        assert 0 < row["lo_80"] <= row["median"] <= row["hi_80"]
        assert 0 <= row["prob_up"] <= 1
        for key in ("lo_80", "median", "hi_80", "prob_up"):
            assert row[key] == pytest.approx(actual[key], abs=1e-10)


def test_later_labels_cannot_change_an_earlier_monthly_fit(hourly):
    at = NOW.floor("h")
    bars = mirror._bars(hourly, at)
    h = 24
    x = mirror._inputs(bars, h)
    y = mirror._outcomes(bars.close, h)
    origins = utc_index(["2021-01-05", "2021-01-19"])
    initial = mirror._predict(x, y, h, origins)
    # Last eligible start for January is Dec 30, 00:00. All later labels
    # either violate the 24h embargo or hadn't settled by the refit.
    y.loc["2020-12-30 01:00":] = 1.0
    after = mirror._predict(x, y, h, origins)
    assert initial.notna().all().all()
    pd.testing.assert_frame_equal(initial, after)


def test_gaps_invalidate_features_and_entire_future_path(hourly):
    at = NOW.floor("h")
    bars = mirror._bars(hourly.drop(at - 3 * HOUR), at)
    assert np.isnan(bars.close.loc[at - 2 * HOUR])
    assert pd.isna(mirror._outcomes(bars.close, 4).loc[at - 4 * HOUR])
    assert pd.notna(mirror._outcomes(bars.close, 4).loc[at - 7 * HOUR])
    assert pd.isna(mirror._inputs(bars, 1).loc[at, "scale"])
    with pytest.raises(ValueError, match="Incomplete"):
        mirror.forecast(hourly.drop(at - 3 * HOUR), as_of=NOW)


def test_stale_or_broken_data_cannot_generate_a_quote(hourly):
    with pytest.raises(ValueError, match="Missing hourly close"):
        mirror.forecast(hourly, as_of=hourly.index[-1] + 2 * HOUR)
    with pytest.raises(ValueError, match="Insufficient"):
        mirror.forecast(hourly.tail(1000), as_of=NOW)
    with pytest.raises(ValueError, match="Incomplete"):
        mirror.forecast(hourly.assign(taker_buy_volume=hourly.volume * 2), as_of=NOW)
    with pytest.raises(ValueError, match="before"):
        mirror.forecast(hourly, as_of=NOW, backtest_from=NOW.ceil("h"))


def test_scores_handle_flat_prices_missing_rows_and_paired_gains():
    idx = utc_index(pd.date_range("2020-01-01", periods=32, freq="7D"))
    y = pd.Series(np.log(1.1), index=idx)
    pred = pd.DataFrame({"lo": 0, "median": np.log(1.05), "hi": 0.1, "prob_up": 0.6}, index=idx)
    y.iloc[-1] = np.nan
    b = mirror._score(pred, y)
    assert b["n"] == 31 and b["skipped"] == 1
    assert b["coverage_80"] == b["hit_rate"] == 1
    assert b["mae"] == pytest.approx(0.05)
    assert b["mae_skill_95"] == pytest.approx([0.5, 0.5])
    flat = mirror._score(pred, y * 0)
    assert flat["hit_rate"] is flat["mae_skill"] is flat["mae_skill_95"] is None
    assert flat["brier"] == pytest.approx(0.36)


def test_mirror_cli_replay_stays_offline_and_live_refreshes_one_table(hourly, monkeypatch):
    runner = CliRunner()
    calls = []
    monkeypatch.setattr(pipeline, "utc_now", lambda: NOW)
    monkeypatch.setattr(data, "load", lambda name, settings: hourly)
    monkeypatch.setattr(data, "load_meta", lambda name, settings: {"source": "binance"})

    def refresh(name, *, settings):
        calls.append(name)
        return {name: data.UpdateResult(name, True, 0, len(hourly), hourly.index[0], hourly.index[-1], 0.1)}

    monkeypatch.setattr(data, "update", refresh)
    replay = runner.invoke(cli.app, ["mirror", "--as-of", "2021-02-01", "--backtest", "2021-01-31", "--json"])
    assert replay.exit_code == 0, replay.output
    result = json.loads(replay.stdout)
    assert calls == [] and result["replay"]
    assert result["horizons"][-1]["backtest"] == {"n": 0, "skipped": 0}
    live = runner.invoke(cli.app, ["mirror"])
    assert live.exit_code == 0 and calls == ["btc_1h"]
    assert "BTC/USDT" in live.output and "Median USDT" in live.output
    monkeypatch.setattr(data, "load_meta", lambda name, settings: {"source": "bitstamp"})
    bad = runner.invoke(cli.app, ["mirror", "--no-update", "--json"])
    assert bad.exit_code == 1 and "Binance" in bad.stderr and not bad.stdout
    assert calls == ["btc_1h"]
