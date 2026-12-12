"""Daily bars from hourly klines: aggregation, anchors, outages, the Bitstamp extension."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.core import BAR_COLUMNS, ContractError, Dataset, check_time_index, utc_timestamp
from candle.features import build_bars, build_dataset

from .helpers_features import daily_table, hourly_table, make_raw_tables

GK_K = 2.0 * np.log(2.0) - 1.0


def _closes(n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))


def _expected_bar(h: pd.DataFrame, prev_close: float | None) -> dict[str, float]:
    """The bar a window of hourly rows should aggregate to (brute force)."""
    closes = h["close"].to_numpy()
    prev = np.r_[prev_close if prev_close is not None else h["open"].iloc[0], closes[:-1]]
    o, hi, lo, c = h["open"].iloc[0], h["high"].max(), h["low"].min(), closes[-1]
    return {
        "open": o, "high": hi, "low": lo, "close": c,
        "volume": h["volume"].sum(), "quote_volume": h["quote_volume"].sum(), "trades": h["trades"].sum(),
        "taker_buy_volume": h["taker_buy_volume"].sum(), "taker_buy_quote_volume": h["taker_buy_quote_volume"].sum(),
        "rv": float(np.sum(np.log(closes / prev) ** 2)),
        "gk_var": max(0.5 * np.log(hi / lo) ** 2 - GK_K * np.log(c / o) ** 2, 1e-12),
        "n_hours": float(len(h)), "synthetic": 0.0, "var_imputed": 0.0,
    }


def _proxy(bars: pd.DataFrame) -> pd.Series:
    return bars["rv"].where(bars["rv"].notna(), bars["gk_var"])


def _assert_bar(bars: pd.DataFrame, label: str, expected: dict[str, float]) -> None:
    row = bars.loc[utc_timestamp(label)]
    for key, value in expected.items():
        assert row[key] == pytest.approx(value, rel=1e-12, abs=1e-15), f"{label} {key}"


def test_midnight_bars_aggregate_hourly_ohlcv_and_rv():
    h = hourly_table("2020-01-01 00:00", _closes(72))
    bars = build_bars({"btc_1h": h}, start="2019-01-01")
    check_time_index(bars.index, gapless_days=True)
    assert list(bars.index.strftime("%Y-%m-%d %H")) == ["2020-01-02 00", "2020-01-03 00", "2020-01-04 00"]
    assert all(bars[c].dtype == np.float64 for c in bars.columns)
    assert set(BAR_COLUMNS) <= set(bars.columns)
    # the very first hour has no previous close: its return is measured open-to-close
    _assert_bar(bars, "2020-01-02", _expected_bar(h.iloc[0:24], None))
    _assert_bar(bars, "2020-01-03", _expected_bar(h.iloc[24:48], h["close"].iloc[23]))
    _assert_bar(bars, "2020-01-04", _expected_bar(h.iloc[48:72], h["close"].iloc[47]))


def test_other_anchor_labels_bars_by_close_hour_and_skips_partial_first_window():
    h = hourly_table("2020-01-01 00:00", _closes(72))
    bars = build_bars({"btc_1h": h}, anchor_hour=5)
    assert list(bars.index.strftime("%Y-%m-%d %H")) == ["2020-01-02 05", "2020-01-03 05"]
    # window [01-01 05:00, 01-02 05:00); the 04:00 close is the previous close of its first hour
    _assert_bar(bars, "2020-01-02 05:00", _expected_bar(h.iloc[5:29], h["close"].iloc[4]))
    _assert_bar(bars, "2020-01-03 05:00", _expected_bar(h.iloc[29:53], h["close"].iloc[28]))


def test_incomplete_trailing_window_is_never_emitted():
    h = hourly_table("2020-01-01 00:00", _closes(72 + 23))  # the 4th window lacks its last hour
    bars = build_bars({"btc_1h": h})
    assert bars.index[-1] == utc_timestamp("2020-01-04")
    bars23 = build_bars({"btc_1h": h}, anchor_hour=23)
    # last hourly bar opens 2020-01-04 22:00 and completes at 23:00, closing the 23:00 window
    assert bars23.index[-1] == utc_timestamp("2020-01-04 23:00")


def test_end_builds_as_if_now_were_end():
    h = hourly_table("2020-01-01 00:00", _closes(96))
    full = build_bars({"btc_1h": h})
    cut = build_bars({"btc_1h": h}, end="2020-01-04 12:30")
    assert cut.index[-1] == utc_timestamp("2020-01-04")
    pd.testing.assert_frame_equal(cut, full.loc[: "2020-01-04"])
    # an end exactly on a close time includes that bar (its last hour completed at end)
    assert build_bars({"btc_1h": h}, end="2020-01-03").index[-1] == utc_timestamp("2020-01-03")
    assert build_bars({"btc_1h": h}, end="2020-01-02 23:59").index[-1] == utc_timestamp("2020-01-02")


def test_end_inside_an_outage_gives_the_same_bars_as_the_full_history(caplog):
    # hours 30..80 missing: 2020-01-02 06:00 .. 2020-01-04 08:00
    h = hourly_table("2020-01-01 00:00", _closes(5 * 24), drop=range(30, 81))
    bs = daily_table("2019-12-30", np.linspace(90.0, 110.0, 8))
    for anchor, tables in ((0, {"btc_1h": h, "btc_1d_bitstamp": bs}), (0, {"btc_1h": h}), (6, {"btc_1h": h})):
        full = build_bars(tables, anchor_hour=anchor, start="2020-01-02")
        for cut in ("2020-01-03 07:00", "2020-01-04 06:30"):
            t = utc_timestamp(cut)
            with caplog.at_level("WARNING", logger="candle.features"):
                part = build_bars(tables, anchor_hour=anchor, start="2020-01-02", end=t)
            pd.testing.assert_frame_equal(part, full.loc[:t])
    assert any("outage fillers" in r.getMessage() for r in caplog.records)
    # without end, the bars stop at the newest hourly bar: nothing is invented at the tail
    tail = h.loc[:"2020-01-02 05:00"]
    assert build_bars({"btc_1h": tail}).index[-1] == utc_timestamp("2020-01-02")


def test_partial_outage_aggregates_the_hours_that_exist():
    h = hourly_table("2020-01-01 00:00", _closes(72), drop=range(30, 36))
    bars = build_bars({"btc_1h": h})
    window = h.loc["2020-01-02 00:00":"2020-01-02 23:00"]
    assert len(window) == 18
    exp = _expected_bar(window, h["close"].loc["2020-01-01 23:00"])
    # the return across an interior gap already spans the missing hours: rv covers 24h unscaled
    _assert_bar(bars, "2020-01-03", exp)


def test_rv_of_a_window_with_uncovered_hours_is_rescaled_to_24h():
    h = hourly_table("2020-01-01 00:00", _closes(72), drop=range(42, 48))  # last 6 hours of day 2
    bars = build_bars({"btc_1h": h})
    day2 = _expected_bar(h.loc["2020-01-02 00:00":"2020-01-02 23:00"], h["close"].iloc[23])
    assert bars.loc[utc_timestamp("2020-01-03"), "rv"] == pytest.approx(day2["rv"] * 24.0 / 18.0, rel=1e-12)
    # the next bar's first return starts at 01-02 18:00, so its returns cover 30 hours
    day3 = _expected_bar(h.loc["2020-01-03 00:00":], h["close"].loc["2020-01-02 17:00"])
    assert bars.loc[utc_timestamp("2020-01-04"), "rv"] == pytest.approx(day3["rv"] * 24.0 / 30.0, rel=1e-12)
    assert bars["var_imputed"].sum() == 0.0


def _midnight_tables(bs_drop=()):
    """96 hours from 2020-01-01; the window labelled 01-03 lacks its last 4 hours (20 left)."""
    h = hourly_table("2020-01-01 00:00", _closes(96), drop=range(44, 48))
    bs = daily_table("2019-12-28", np.linspace(90.0, 100.0, 8), drop=bs_drop)
    day = utc_timestamp("2020-01-02")
    if day in bs.index:  # Bitstamp's 01-02 bar closes far above anything Binance traded before its outage
        bs.loc[day, ["high", "close"]] = 1.2 * bs.loc[utc_timestamp("2020-01-01"), "close"]
    return h, bs


def test_a_midnight_bar_missing_its_last_hour_takes_its_close_from_bitstamp():
    h, bs = _midnight_tables()
    label, nxt = utc_timestamp("2020-01-03"), utc_timestamp("2020-01-04")
    ds = build_dataset({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2020-01-02")
    bars = ds.bars
    binance_only = build_bars({"btc_1h": h}, start="2020-01-02")
    window = h.loc["2020-01-02 00:00":"2020-01-02 23:00"]
    assert len(window) == 20 and window.index[-1] == utc_timestamp("2020-01-02 19:00")
    # scaled by the closes' ratio on the latest earlier bar where both are genuine (label 01-02)
    ratio = h["close"].iloc[23] / bs.loc[utc_timestamp("2020-01-01"), "close"]
    close = bs.loc[utc_timestamp("2020-01-02"), "close"] * ratio
    row = bars.loc[label]
    assert row["close"] == pytest.approx(close, rel=1e-12)
    assert close > window["high"].max() and row["high"] == row["close"]  # widened to contain it
    assert row["low"] == window["low"].min() and row["open"] == window["open"].iloc[0]
    assert row["volume"] == pytest.approx(window["volume"].sum()) and row["n_hours"] == 20.0
    assert row["bitstamp"] == 1.0 and row["synthetic"] == 0.0
    assert row["var_imputed"] == 1.0 and np.isnan(row["rv"])
    assert row["gk_var"] == pytest.approx(_proxy(bars).loc[utc_timestamp("2020-01-02")])
    # the next bar is pure Binance, and its return is measured from the corrected close
    pd.testing.assert_series_equal(bars.loc[nxt], binance_only.loc[nxt])
    assert ds.features.loc[nxt, "px_ret_1d"] == pytest.approx(np.log(bars.loc[nxt, "close"] / close), rel=1e-12)
    assert ds.meta["n_bitstamp_closes"] == 1 and bars["bitstamp"].sum() == 1.0
    # causal: built as if now were the label, the bar is the same (Bitstamp's bar closed then)
    pd.testing.assert_frame_equal(
        build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2020-01-02", end=label), bars.loc[:label]
    )
    # other anchors have no Bitstamp bar ending at their label: they are unchanged
    for anchor in (1, 6, 23):
        pd.testing.assert_frame_equal(
            build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, anchor_hour=anchor), build_bars({"btc_1h": h}, anchor_hour=anchor)
        )


def test_without_that_days_bitstamp_bar_the_last_hour_present_closes_the_bar():
    h, bs = _midnight_tables(bs_drop=[5])  # Bitstamp's 01-02 bar is missing as well
    assert utc_timestamp("2020-01-02") not in bs.index
    bars = build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2020-01-02")
    pd.testing.assert_frame_equal(bars, build_bars({"btc_1h": h}, start="2020-01-02"))
    row = bars.loc[utc_timestamp("2020-01-03")]
    assert row["close"] == h.loc[utc_timestamp("2020-01-02 19:00"), "close"] and row["bitstamp"] == 0.0
    # hours missing elsewhere in the window: the close is current and stays Binance's
    h2 = hourly_table("2020-01-01 00:00", _closes(72), drop=range(30, 36))
    _, bs2 = _midnight_tables()
    with_bs = build_bars({"btc_1h": h2, "btc_1d_bitstamp": bs2}, start="2020-01-02")
    pd.testing.assert_frame_equal(with_bs, build_bars({"btc_1h": h2}, start="2020-01-02"))


def test_thin_and_flat_bars_get_an_imputed_variance_from_earlier_credible_bars():
    # 12 days of hours; day 10 keeps only 10 hours, day 11 is empty (synthetic)
    h = hourly_table("2020-01-01 00:00", _closes(12 * 24), drop=[*range(9 * 24, 9 * 24 + 14), *range(240, 264)])
    bars = build_bars({"btc_1h": h})
    thin, flat = utc_timestamp("2020-01-11"), utc_timestamp("2020-01-12")
    assert bars.loc[thin, "n_hours"] == 10.0 and bars.loc[flat, "synthetic"] == 1.0
    credible = _proxy(bars).loc[: utc_timestamp("2020-01-10")]
    expected = credible.iloc[-7:].mean()
    for label in (thin, flat):  # the thin bar is not used to impute the flat one
        row = bars.loc[label]
        assert row["var_imputed"] == 1.0 and np.isnan(row["rv"])
        assert row["gk_var"] == pytest.approx(expected, rel=1e-12)
    assert bars["var_imputed"].sum() == 2.0
    assert _proxy(bars).min() > 1e-6  # no near-zero variance anywhere (hourly vol here is ~1%)


def test_imputation_falls_back_to_the_floor_only_without_history():
    h = hourly_table("2020-01-01 00:00", _closes(72), drop=range(2, 12))  # first window: 14 hours
    bars = build_bars({"btc_1h": h})
    first = bars.iloc[0]
    assert first["n_hours"] == 14.0 and first["var_imputed"] == 1.0 and first["gk_var"] == 1e-12
    assert bars["var_imputed"].iloc[1:].eq(0.0).all()


def test_bitstamp_zero_volume_outage_bars_keep_their_price_and_get_an_imputed_variance():
    h = hourly_table("2020-01-10 00:00", _closes(48))
    bs = daily_table("2020-01-01", np.linspace(40.0, 45.0, 11))
    outage = [utc_timestamp("2020-01-05"), utc_timestamp("2020-01-06")]
    for day in outage:  # Bitstamp's report of an outage: flat, zero volume
        bs.loc[day, ["open", "high", "low", "close"]] = bs.loc[outage[0] - pd.Timedelta(days=1), "close"]
        bs.loc[day, "volume"] = 0.0
    # a zero-volume bar with a range (a data glitch) is not credible either
    glitch = utc_timestamp("2020-01-08")
    bs.loc[glitch, "volume"] = 0.0
    bars = build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2019-06-01")
    ratio = h["close"].iloc[23] / bs.loc[utc_timestamp("2020-01-10"), "close"]  # splice ratio at 01-11
    for day in [*outage, glitch]:
        row = bars.loc[day + pd.Timedelta(days=1)]
        assert row["close"] == pytest.approx(bs.loc[day, "close"] * ratio)
        assert row["var_imputed"] == 1.0 and row["synthetic"] == 0.0 and row["volume"] == 0.0
    credible = bars.loc[bars["var_imputed"] == 0.0, "gk_var"]
    assert bars["gk_var"].min() >= credible.min() * 0.999
    assert bars["var_imputed"].sum() == 3.0


def test_zero_range_bitstamp_bar_is_imputed():
    h = hourly_table("2020-01-10 00:00", _closes(48))
    bs = daily_table("2020-01-01", np.linspace(40.0, 45.0, 11))
    flat_day = utc_timestamp("2020-01-05")
    bs.loc[flat_day, ["open", "high", "low", "close"]] = bs.loc[flat_day, "close"]
    bars = build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2019-06-01")
    row = bars.loc[flat_day + pd.Timedelta(days=1)]
    assert row["var_imputed"] == 1.0 and row["synthetic"] == 0.0
    assert row["gk_var"] == pytest.approx(bars["gk_var"].loc[: flat_day].iloc[-7:].mean(), rel=1e-12)


def test_empty_window_without_bitstamp_is_a_flat_synthetic_bar():
    # each gap empties exactly one window of its anchor
    for anchor, gap in ((0, range(24, 48)), (7, range(28, 60))):
        h = hourly_table("2020-01-01 00:00", _closes(72), drop=gap)
        bars = build_bars({"btc_1h": h}, anchor_hour=anchor)
        check_time_index(bars.index, gapless_days=True)
        flat = bars[bars["synthetic"] == 1.0]
        assert len(flat) == 1
        label, row = flat.index[0], flat.iloc[0]
        prev = bars["close"].shift(1).loc[label]
        assert row["open"] == row["high"] == row["low"] == row["close"] == prev
        assert row["volume"] == 0.0 and row["quote_volume"] == 0.0 and row["trades"] == 0.0
        assert np.isnan(row["rv"]) and row["n_hours"] == 0.0 and row["var_imputed"] == 1.0
        # imputed from the credible bars before it, never left at a near-zero variance
        assert row["gk_var"] == pytest.approx(_proxy(bars).loc[: label - pd.Timedelta(days=1)].iloc[-7:].mean())
    h = hourly_table("2020-01-01 00:00", _closes(72), drop=range(24, 48))
    bars = build_bars({"btc_1h": h})
    # the first return after the outage is measured from the last close before it, so the
    # bar's returns cover 48 hours and rv is rescaled to a 24-hour equivalent
    exp = _expected_bar(h.loc["2020-01-03 00:00":], h["close"].loc["2020-01-01 23:00"])
    _assert_bar(bars, "2020-01-04", {**exp, "rv": exp["rv"] * 24.0 / 48.0})


def test_empty_midnight_window_is_filled_from_bitstamp_at_the_binance_price_level():
    h = hourly_table("2020-01-01 00:00", _closes(72), drop=range(24, 48))
    bs = daily_table("2019-12-25", np.linspace(90.0, 110.0, 12))
    bars = build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2020-01-02")
    row = bars.loc[utc_timestamp("2020-01-03")]
    src = bs.loc[utc_timestamp("2020-01-02")]  # Bitstamp bar opened 01-02, closed 01-03
    # scaled by the ratio of the two closes on the latest earlier bar present in both
    ratio = h["close"].iloc[23] / bs.loc[utc_timestamp("2020-01-01"), "close"]
    for col in ("open", "high", "low", "close"):
        assert row[col] == pytest.approx(src[col] * ratio, rel=1e-12)
    assert row["volume"] == src["volume"] and row["synthetic"] == 0.0 and row["n_hours"] == 0.0
    assert np.isnan(row["rv"]) and np.isnan(row["quote_volume"])
    assert row["gk_var"] == pytest.approx(
        0.5 * np.log(src["high"] / src["low"]) ** 2 - GK_K * np.log(src["close"] / src["open"]) ** 2
    )
    # other anchors never use Bitstamp: their empty window is a flat synthetic bar
    h3 = hourly_table("2020-01-01 00:00", _closes(72), drop=range(20, 51))
    bars3 = build_bars({"btc_1h": h3, "btc_1d_bitstamp": bs}, anchor_hour=3)
    assert bars3["synthetic"].tolist() == [0.0, 1.0]
    assert bars3["close"].iloc[1] == bars3["close"].iloc[0]


def test_bitstamp_extends_history_back_to_start_with_back_adjusted_prices():
    h = hourly_table("2020-01-10 00:00", _closes(72))
    bs = daily_table("2020-01-01", 50.0 * np.exp(np.linspace(0.0, 0.2, 12)), drop=[4])
    bars = build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2020-01-03")
    check_time_index(bars.index, gapless_days=True)
    assert bars.index[0] == utc_timestamp("2020-01-03") and bars.index[-1] == utc_timestamp("2020-01-13")
    t0 = utc_timestamp("2020-01-11")  # first complete Binance-derived bar
    ratio = h["close"].iloc[23] / bs.loc[utc_timestamp("2020-01-10"), "close"]
    ext = bars.loc[: t0 - pd.Timedelta(days=1)]
    assert (ext["n_hours"] == 0.0).all() and ext["rv"].isna().all()
    for label in ext.index:
        if label == utc_timestamp("2020-01-06"):  # Bitstamp bar opened 01-05 is missing
            continue
        src = bs.loc[label - pd.Timedelta(days=1)]
        for col in ("open", "high", "low", "close"):
            assert ext.loc[label, col] == pytest.approx(src[col] * ratio, rel=1e-12)
        assert ext.loc[label, "volume"] == src["volume"]
    gap = bars.loc[utc_timestamp("2020-01-06")]
    assert gap["synthetic"] == 1.0 and gap["close"] == bars.loc[utc_timestamp("2020-01-05"), "close"]
    # no artificial jump at the splice: the Bitstamp bar labelled t0 would close at Binance's level
    assert bars.loc[t0, "close"] == pytest.approx(bs.loc[utc_timestamp("2020-01-10"), "close"] * ratio)
    assert bars.loc[t0:, "n_hours"].eq(24.0).all()
    # without Bitstamp the history starts at the first Binance bar
    assert build_bars({"btc_1h": h}, start="2020-01-03").index[0] == t0


def test_bitstamp_extension_starts_at_its_first_real_bar():
    h = hourly_table("2020-01-10 00:00", _closes(48))
    bs = daily_table("2020-01-05", np.linspace(40.0, 45.0, 8))
    bars = build_bars({"btc_1h": h, "btc_1d_bitstamp": bs}, start="2019-06-01")
    assert bars.index[0] == utc_timestamp("2020-01-06")
    assert bars["synthetic"].sum() == 0.0


def test_dataset_contract_holds_for_every_anchor():
    raw = make_raw_tables(now="2019-08-01 07:00", hourly_start="2019-01-01 04:00", bitstamp_start="2018-09-01")
    for anchor in (0, 6, 13, 23):
        ds = build_dataset(raw, anchor_hour=anchor)
        assert isinstance(ds, Dataset)
        assert (ds.index.hour == anchor).all() and (ds.index.minute == 0).all()
        assert ds.meta["anchor_hour"] == anchor
        assert ds.index[-1] <= utc_timestamp("2019-08-01 07:00")
        assert ds.bars["gk_var"].gt(0).all() and ds.bars["close"].gt(0).all()


def test_invalid_inputs_raise_precise_errors():
    h = hourly_table("2020-01-01 00:00", _closes(72))
    with pytest.raises(ContractError, match="btc_1h"):
        build_bars({})
    with pytest.raises(ValueError, match="anchor_hour"):
        build_bars({"btc_1h": h}, anchor_hour=24)
    with pytest.raises(ValueError, match="no complete"):
        build_bars({"btc_1h": h}, end="2020-01-01 12:00")
    bad = h.copy()
    bad.index = bad.index.tz_localize(None)
    with pytest.raises(ContractError, match="btc_1h"):
        build_bars({"btc_1h": bad})
    with pytest.raises(ContractError, match="close"):
        build_bars({"btc_1h": h.drop(columns=["close"])})
