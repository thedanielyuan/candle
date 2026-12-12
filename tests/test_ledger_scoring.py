"""Live ledger: maturity and scoring against an hourly price table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from candle.core import level_index, pinball_loss
from candle.ledger import LEDGER_LEVELS, score, summarize

from .helpers_pipeline import grid_quantiles, hourly_closes, record_at

HOUR = pd.Timedelta(hours=1)


@pytest.fixture()
def hourly():
    # bars stamped (opened) 2026-12-01 00:00 .. 2026-12-09 00:00; the last one closes 12-09 01:00
    stamps = pd.date_range("2026-12-01 00:00", "2026-12-09 00:00", freq="h", tz="UTC")
    closes = 50_000.0 * np.exp(0.001 * np.arange(len(stamps)))
    frame = hourly_closes(stamps, closes)
    return frame.drop(pd.Timestamp("2026-12-05 00:00", tz="UTC"))  # an exchange outage hour


def test_a_horizon_matures_when_the_bar_closing_at_its_target_exists(hourly):
    rec = record_at("2026-12-01 01:00", price=50_000.0)
    out = score([rec], hourly)
    assert list(out["days"]) == [1, 7, 30]
    one, seven, thirty = (out[out["days"] == h].iloc[0] for h in (1, 7, 30))
    # 1 day: target 12-02 01:00 = close of the bar opened 12-02 00:00
    assert one["status"] == "matured"
    assert one["realized"] == hourly.loc[pd.Timestamp("2026-12-02 00:00", tz="UTC"), "close"]
    # 7 days: target 12-08 01:00, inside the table
    assert seven["status"] == "matured"
    assert seven["realized"] == hourly.loc[pd.Timestamp("2026-12-08 00:00", tz="UTC"), "close"]
    # 30 days: target 12-31 01:00, after the newest bar
    assert thirty["status"] == "pending" and np.isnan(thirty["realized"])


def test_a_target_whose_bar_is_missing_never_matures(hourly):
    rec = record_at("2026-12-04 01:00")  # 1-day target 12-05 01:00 = the bar opened 12-05 00:00 (missing)
    row = score([rec], hourly).query("days == 1").iloc[0]
    assert row["status"] == "missing" and np.isnan(row["realized"])


def test_the_target_bar_closing_exactly_at_the_newest_close_counts(hourly):
    rec = record_at("2026-12-08 01:00")  # 1-day target 12-09 01:00 = the newest bar's close
    row = score([rec], hourly).query("days == 1").iloc[0]
    assert row["status"] == "matured"


def test_scores_are_computed_from_the_stored_quantiles(hourly):
    origin_price = 50_000.0
    rec = record_at("2026-12-01 01:00", price=origin_price, mu=0.0, sigma=0.03, prob_up=0.6)
    row = score([rec], hourly).query("days == 1").iloc[0]
    realized = hourly.loc[pd.Timestamp("2026-12-02 00:00", tz="UTC"), "close"]
    y = np.log(realized / origin_price)
    q = np.array(rec["horizons"][0]["log_return_quantiles"])
    assert row["log_return"] == pytest.approx(y)
    assert row["pinball"] == pytest.approx(pinball_loss(q, y, np.array(LEDGER_LEVELS)).mean())
    lv = list(LEDGER_LEVELS)
    assert bool(row["inside_80"]) == (q[lv.index(0.1)] <= y <= q[lv.index(0.9)])
    assert bool(row["inside_50"]) == (q[lv.index(0.25)] <= y <= q[lv.index(0.75)])
    assert row["median"] == pytest.approx(origin_price * np.exp(q[lv.index(0.5)]))
    assert row["hit"] == (1.0 if realized > origin_price else 0.0)  # called up (0.6)


def test_direction_ties_count_half_and_unchanged_prices_are_not_scored(hourly):
    flat = hourly.copy()
    t = pd.Timestamp("2026-12-02 00:00", tz="UTC")
    base = record_at("2026-12-01 01:00", price=float(flat.loc[t, "close"]), prob_up=0.7)
    out = score([base], flat).query("days == 1").iloc[0]
    assert np.isnan(out["hit"])  # realized == origin price: no direction to call
    tie = record_at("2026-12-01 01:00", price=40_000.0, prob_up=0.5)
    assert score([tie], flat).query("days == 1").iloc[0]["hit"] == 0.5


def test_summary_counts_and_rates_per_horizon(hourly):
    records = [record_at(f"2026-12-0{d} 01:00", price=50_000.0, sigma=0.5, prob_up=0.6) for d in (1, 2, 3, 4)]
    out = score(records, hourly)
    summary = summarize(out)
    s1 = summary.loc[1]
    assert s1["issued"] == 4 and s1["matured"] == 3 and s1["missing"] == 1 and s1["pending"] == 0
    assert s1["coverage_80"] == 1.0  # very wide intervals hold everything
    assert s1["hit_rate"] == 1.0 and s1["always_up_rate"] == 1.0  # the price rises steadily in the table
    s30 = summary.loc[30]
    assert s30["issued"] == 4 and s30["matured"] == 0 and s30["pending"] == 4
    assert np.isnan(s30["coverage_80"]) and np.isnan(s30["pinball"])


def test_scoring_an_empty_ledger_gives_empty_tables(hourly):
    out = score([], hourly)
    assert out.empty and "status" in out.columns
    summary = summarize(out)
    assert list(summary.index) == [1, 7, 30] and (summary["issued"] == 0).all()


def test_a_record_without_a_forecast_for_a_horizon_is_listed_as_such(hourly):
    rec = record_at("2026-12-01 01:00")
    rec["horizons"][1].update(log_return_quantiles=None, price_quantiles=None, prob_up=None)
    out = score([rec], hourly)
    row = out.query("days == 7").iloc[0]
    assert row["status"] == "no forecast"
    assert summarize(out).loc[7, "issued"] == 0


def test_grid_quantiles_helper_is_sane():
    q = grid_quantiles(0.0, 0.03)
    assert (np.diff(q) > 0).all() and abs(q[level_index(0.5)]) < 1e-12
