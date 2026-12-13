"""Tests for the public page's view model (candle.report.site.build_site_view)."""

from __future__ import annotations

import copy
import json
import math

import pytest

from candle.report import sample_report_data
from candle.report.schema import normalize
from candle.report.site import PRICE_FEEDS, PRICE_STANDBYS, PRICE_STREAM, build_site_view, horizon_label, round_usd


@pytest.fixture(scope="module")
def sample() -> dict:
    return sample_report_data(seed=0)


@pytest.fixture(scope="module")
def view(sample) -> dict:
    return build_site_view(normalize(sample))


def mutated(sample: dict, edit) -> dict:
    data = copy.deepcopy(sample)
    edit(data)
    return data


def site(data: dict) -> dict:
    return build_site_view(normalize(data))


def q_price(data: dict, days: int, level: float) -> float:
    fc = data["forecast"]
    i = next(k for k, lv in enumerate(fc["levels"]) if abs(lv - level) < 1e-9)
    h = next(h for h in fc["horizons"] if h["days"] == days)
    return fc["origin_price"] * math.exp(h["log_return_quantiles"][i])


def dollars(x: float) -> str:
    """Hand formatting for the expectations: nearest $100 (halves up), thousands separators."""
    return f"${int(math.floor(x / 100 + 0.5)) * 100:,}"


def horizon(data: dict, days: int, part: str = "backtest") -> dict:
    return next(h for h in data[part]["horizons"] if h["days"] == days)


def six_digits(d: dict) -> None:
    """Scale every price by 2.5, so the sample's $92,400 becomes $231,000."""
    for r in d["history"]:
        r["close"] = round(r["close"] * 2.5, 2)
    d["forecast"]["origin_price"] *= 2.5
    d["spot"]["price"] *= 2.5


def live_row(issued: str, days: int, realized: float | None) -> dict:
    return {"issued_at": issued, "origin": issued[:11] + "00:00:00Z", "days": days, "origin_price": 92_000.0,
            "median": 92_500.0, "lo_80": 90_000.0, "hi_80": 95_000.0, "prob_up": 0.52, "realized": realized}


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------


def test_horizon_labels():
    assert [horizon_label(d) for d in (1, 7, 30, 14)] == ["Tomorrow", "In a week", "In a month", "In 14 days"]


def test_round_usd_rounds_to_100_dollars():
    assert round_usd(46938.69) == "$46,900"
    assert round_usd(123456.0) == "$123,500"
    assert round_usd(41650.0) == "$41,700"
    assert round_usd(41649.99) == "$41,600"


# --------------------------------------------------------------------------------------
# price and chart
# --------------------------------------------------------------------------------------


def test_price_block(view):
    p = view["price"]
    assert p["text"] == "$91,762" and p["source"] == "Binance BTC/USDT, last hourly close"
    assert p["time"].iso == "2026-12-11T01:00:00Z" and p["origin_price"] == "$92,400"


def test_chart_shows_90_days_and_reads_out_in_plain_words(view):
    assert len(view["chart"]["drawings"]) == 3
    points = view["chart"]["hover"]["points"]
    ahead = [p for p in points if "ahead" in p["title"]]
    past = [p for p in points if "ahead" not in p["title"]]
    assert len(ahead) == 30 and len(past) == 91
    assert {r[1] for p in ahead for r in p["rows"]} == {"most likely", "8 in 10 chance"}
    assert "next 30 days" in view["chart"]["key"]


def test_projection_has_daily_prices_and_matches_each_forecast(sample, view):
    projection = view["chart"]["projection"]
    assert len(projection) == 31
    assert projection[0] == [sample["forecast"]["origin_price"]] * 3
    assert all(low <= median <= high for low, median, high in projection)
    for days in (1, 7, 30):
        assert projection[days] == pytest.approx([q_price(sample, days, level) for level in (0.1, 0.5, 0.9)])


def test_no_projection_or_direction_without_forecast_ranges(sample):
    def no_ranges(d):
        for h in d["forecast"]["horizons"]:
            h["log_return_quantiles"] = None

    v = site(mutated(sample, no_ranges))
    assert v["chart"]["projection"] == []
    assert all(c["direction"] is None and c["outlook"] == "No forecast" for c in v["cards"])


def test_chart_key_follows_the_longest_forecast(sample):
    def no_month(d):
        h = horizon(d, 30, "forecast")
        h.update(log_return_quantiles=None, prob_up=None, note="model failed")

    chart = site(mutated(sample, no_month))["chart"]
    assert "next 7 days" in chart["key"]
    assert len(chart["projection"]) == 8


def test_chart_key_says_the_likeliest_band_is_the_brightest(view):
    # On the dark page the bands run from faint to strong orange toward the middle.
    assert view["chart"]["key"] == ("Line: the price. Shading: where it is likely to be over the next 30 days "
                                    "(brighter is more likely).")


# --------------------------------------------------------------------------------------
# forecast cards
# --------------------------------------------------------------------------------------


def test_cards_carry_the_forecast_numbers(sample, view):
    assert [c["name"] for c in view["cards"]] == ["Tomorrow", "In a week", "In a month"]
    assert [c["date"].text for c in view["cards"]] == ["Sat 12 Dec", "Fri 18 Dec", "Sun 10 Jan"]
    for card, days in zip(view["cards"], (1, 7, 30)):
        assert card["days"] == days
        assert card["available"] is True
        assert card["low"] == dollars(q_price(sample, days, 0.1))
        assert card["median"] == dollars(q_price(sample, days, 0.5))
        assert card["high"] == dollars(q_price(sample, days, 0.9))
        assert card["range"] == f"{card['low']} – {card['high']}"
        assert card["prob_up"] == f"{round(100 * horizon(sample, days, 'forecast')['prob_up'])}%"
        assert card["start"] == "$92,400"


@pytest.mark.parametrize(("chance", "direction", "outlook", "odds"), [
    (0.3999, "down", "Downward lean", "60% chance of closing at or below $92,400"),
    (0.40, "down", "Slight downward lean", "60% chance of closing at or below $92,400"),
    (0.47, "down", "Slight downward lean", "53% chance of closing at or below $92,400"),
    (0.4999, "down", "Slight downward lean", "Just over 50% chance of closing at or below $92,400"),
    (0.50, "flat", "Even odds", "50% chance of closing above $92,400"),
    (0.5001, "up", "Slight upward lean", "Just over 50% chance of closing above $92,400"),
    (0.52, "up", "Slight upward lean", "52% chance of closing above $92,400"),
    (0.60, "up", "Slight upward lean", "60% chance of closing above $92,400"),
    (0.6001, "up", "Upward lean", "60% chance of closing above $92,400"),
    (None, None, "Direction unavailable", None),
])
def test_card_outlook_uses_unrounded_probability(sample, chance, direction, outlook, odds):
    def set_chance(d):
        horizon(d, 7, "forecast")["prob_up"] = chance

    card = site(mutated(sample, set_chance))["cards"][1]
    assert card["available"]
    assert (card["direction"], card["outlook"], card["odds_text"]) == (direction, outlook, odds)


def test_range_bars_share_one_scale_and_widen_with_time(view):
    bars = [c["bar"] for c in view["cards"]]
    for b in bars:
        assert 0 < b["lo95"] and b["lo95"] + b["w95"] < 100
        assert b["lo95"] <= b["lo80"] and b["lo80"] + b["w80"] <= b["lo95"] + b["w95"]
        assert b["lo80"] <= b["median"] <= b["lo80"] + b["w80"]
    assert bars[0]["w80"] < bars[1]["w80"] < bars[2]["w80"]
    assert len({b["start"] for b in bars}) == 1


def test_direction_note_says_coin_flip_only_when_every_chance_is_near_half(sample, view):
    assert "close to a coin flip" in view["direction_note"]

    def lopsided(d):
        horizon(d, 30, "forecast")["prob_up"] = 0.75

    note = site(mutated(sample, lopsided))["direction_note"]
    assert "coin flip" not in note and "nobody can reliably call" in note


def test_missing_horizon_card(sample):
    def no_week(d):
        horizon(d, 7, "forecast").update(log_return_quantiles=None, prob_up=None, note="model failed")

    cards = site(mutated(sample, no_week))["cards"]
    assert cards[1]["days"] == 7 and cards[1]["direction"] is None and cards[1]["outlook"] == "No forecast"
    assert cards[1]["odds_text"] is None
    assert cards[1]["name"] == "In a week" and cards[1]["available"] is False and cards[1]["note"] == "model failed"
    assert cards[0]["available"] and cards[2]["available"]


def test_six_digit_prices_read_right(sample):
    v = site(mutated(sample, six_digits))
    for c in v["cards"]:
        assert c["median"].endswith("00") and len(c["median"]) == len("$231,000")
        assert " – " in c["range"] and "e+" not in c["range"]
    assert v["price"]["origin_price"] == "$231,000"


def test_chart_read_out_matches_the_cards_at_six_digit_prices(sample):
    v = site(mutated(sample, six_digits))
    month = v["cards"][2]
    last = [p for p in v["chart"]["hover"]["points"] if "ahead" in p["title"]][-1]
    assert last["rows"][0][0] == month["median"] and last["rows"][1][0] == month["range"]
    assert f">{month['median']}<" in str(v["chart"]["drawings"][0])  # the wide drawing's end label


# --------------------------------------------------------------------------------------
# track record
# --------------------------------------------------------------------------------------


def test_track_record_says_8_in_10_when_every_horizon_holds_77_to_83(sample, view):
    # the sample's 80% ranges held 79.9%, 78.5% and 77.6% of the time
    assert view["track"]["tested"] is True and view["track"]["since"] == "2016"
    tile = view["track"]["stats"][0]
    assert tile["big"] == "8 in 10" and tile["label"] == "ranges held, as promised"
    assert "78–80%" in tile["text"]

    def weak_month(d):
        next(c for c in horizon(d, 30)["coverage"] if abs(c["nominal"] - 0.8) < 1e-9)["observed"] = 0.70

    tile = site(mutated(sample, weak_month))["track"]["stats"][0]
    assert tile["big"] == "70%–80%"
    assert all(word in tile["text"] for word in ("one-day", "one-week", "one-month"))


def test_recent_shortfall_is_flagged_below_75_percent(view):
    # the sample's latest 365-day figures: one-day 79%, one-week 72%, one-month 55%
    tile = view["track"]["stats"][1]
    assert tile["big"] == "55%" and tile["label"] == "one-month ranges held in the last 365 days"
    assert tile["text"].startswith("Short of 80%")


def test_recent_figure_without_a_shortfall(sample):
    def steady(d):
        d["backtest"]["rolling_window_days"] = 180
        for h in d["backtest"]["horizons"]:
            h["rolling_coverage"][-1]["observed"] = {1: 0.81, 7: 0.79, 30: 0.78}[h["days"]]

    tile = site(mutated(sample, steady))["track"]["stats"][1]
    assert tile["big"] == "78%" and tile["label"] == "one-month ranges held in the last six months"
    assert "Short of" not in tile["text"]


def test_direction_stat_compares_with_always_up(sample, view):
    # the sample's one-day calls: right 51.5% of the time, always "up" 51.6%, no real edge
    tile = view["track"]["stats"][2]
    assert tile["big"] == "51%" and tile["label"] == "right on tomorrow's direction"
    assert 'Always guessing "up" scored 52%' in tile["text"]

    def edge(d):
        horizon(d, 1)["direction"].update(hit_rate=0.60, always_up_hit_rate=0.52, p_value_vs_always_up=0.001)

    tile = site(mutated(sample, edge))["track"]["stats"][2]
    assert tile["big"] == "60%" and "better" in tile["text"]


def test_no_backtest_means_untested(sample):
    track = site(mutated(sample, lambda d: d.update(backtest=None)))["track"]
    assert track["tested"] is False and track["stats"] == []


def test_live_record_lines(sample):
    assert "starts with the first forecast" in site(mutated(sample, lambda d: d.update(live=[])))["track"]["live"]

    pending = [live_row(f"2026-12-{day:02d}T00:10:00Z", 7, None) for day in (8, 9, 10)]
    line = site(mutated(sample, lambda d: d.update(live=pending)))["track"]["live"]
    assert "3 forecasts since 8 Dec 2026" in line and "The first one is due Tue 15 Dec" in line

    mixed = [live_row("2026-12-01T00:10:00Z", 1, 92_000.0), live_row("2026-12-02T00:10:00Z", 1, 99_000.0),
             live_row("2026-12-10T00:10:00Z", 7, None)]
    line = site(mutated(sample, lambda d: d.update(live=mixed)))["track"]["live"]
    assert "3 forecasts since 1 Dec 2026" in line and "1 of 2 checked ranges held" in line
    assert "Too few to judge yet" in line


# --------------------------------------------------------------------------------------
# what the page script gets
# --------------------------------------------------------------------------------------


def test_config_is_json_ready(view):
    cfg = json.loads(json.dumps(view["config"]))
    assert cfg["stream"] == PRICE_STREAM == "wss://ws-feed.exchange.coinbase.com"
    assert cfg["standbys"] == PRICE_STANDBYS == {
        "Kraken": "wss://ws.kraken.com/v2", "Bitstamp": "wss://ws.bitstamp.net"
    }
    assert cfg["feeds"] == [[name, url] for name, url in PRICE_FEEDS]
    assert cfg["staleHours"] == 36 and cfg["pollSeconds"] == 30
    assert cfg["origin"] == "2026-12-11T00:00:00Z" and cfg["originPrice"] == 92400.0
    assert cfg["spotPrice"] == 91761.67 and cfg["spotTime"] == "2026-12-11T01:00:00Z"
