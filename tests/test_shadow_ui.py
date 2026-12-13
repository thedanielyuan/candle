"""Dashboard integration of the hourly experiment and separately scored live forecasts."""

import copy

import pandas as pd
import pytest

from candle.market import market_snapshot
from candle.report import render_site, sample_report_data
from tests.helpers_report import parse_html


@pytest.fixture(scope="module")
def hourly_dashboard():
    report = sample_report_data(seed=0)
    origin = pd.Timestamp(report["forecast"]["origin"])
    price = report["forecast"]["origin_price"]
    bars = pd.DataFrame(
        {"close": [price]}, index=pd.DatetimeIndex([origin - pd.Timedelta(hours=1)])
    )
    market = market_snapshot({"btc_1h": bars}, origin)
    market["exchange"] = "Binance BTCUSDT"
    scores = {
        "n": 1000, "n_direction": 1000, "hit_rate": .534, "always_up_hit_rate": .501,
        "reversal_hit_rate": .527, "brier": .2472, "baseline_brier": .2499, "coverage_80": .799,
    }
    direction = {
        "model": "hourly_logit_v1", "regime": "High volatility",
        "origin": market["as_of"], "origin_price": price,
        "horizons": [
            {
                "hours": h, "target_time": (origin + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "prob_up": p, "signal": signal, "lo_80": 91000, "hi_80": 94000,
                "backtest": {**scores, "signal_n": 80, "signal_hit_rate": .575} if h != 24 else None,
            }
            for h, p, signal in [(1, .535, "No clear signal"), (4, .60, "Up"), (24, .395, "Down")]
        ],
    }
    shadow = {
        "records": 1, "appended": True, "skipped_reason": None,
        "horizons": [
            {"hours": h, "n": 0, "pending": 1, "missing": 0, "by_regime": {"Bullish": {"n": 0}}, "touch_n": 0}
            for h in (1, 4, 24)
        ],
    }
    return report, {"market": market, "direction": direction, "shadow": shadow}


def test_hourly_experiment_separate_from_daily_forecast(hourly_dashboard):
    report, live = hourly_dashboard
    html = render_site(report, live=live)
    page = parse_html(html)
    assert "Hourly outlook Experimental" in page.text
    assert "High volatility" in page.text and "No clear signal" in page.text
    assert "Above 53.5%" in page.text and "At or below 46.5%" in page.text
    assert "$91,000 – $94,000" in page.text
    assert 'class="signal positive">Up' in html and 'class="signal negative">Down' in html
    # This fixture was rendered 65 minutes after the close. Only the 1h window has ended.
    assert 'data-direction-end="2026-12-11T01:00:00Z">Ended' in html
    assert 'data-direction-end="2026-12-11T04:00:00Z" hidden>Ended' in html
    assert 'data-direction-end="2026-12-12T00:00:00Z" hidden>Ended' in html
    assert html.count("data-outlook=") == 3
    before = render_site(report, live={"market": live["market"]})
    assert "hourly-title" not in parse_html(before).ids
    projections = [next(body for tag, body in parse_html(s).scripts if tag.get("id") == "projection")
                   for s in (before, html)]
    assert projections[0] == projections[1]


def test_live_results_stay_distinct_from_history(hourly_dashboard):
    report, live = hourly_dashboard
    text = parse_html(render_site(report, live=live)).text
    streamed, history = text.split("Live hourly forecasts")[1].split("Historical hourly forecasts")
    assert "3 pending" in streamed and "five minutes" in streamed
    assert "last 30 days" not in text
    assert "53.4%" not in streamed
    assert "53.4%" in history and "57.5%" in history and "0.2472" in history
    assert "Insufficient history" in history
    assert "Live results by market condition" not in text and "Live sharp move accuracy" not in text
    assert "None" not in text and "NaN" not in text


def test_earned_live_scores_and_regimes_without_current_prediction(hourly_dashboard):
    report, live = hourly_dashboard
    shadow = copy.deepcopy(live["shadow"])
    results = {
        "n": 1, "n_direction": 1, "hit_rate": 1, "always_up_hit_rate": 1,
        "reversal_hit_rate": 0, "brier": .2209, "baseline_brier": .25, "coverage_80": 0,
        "strong_n": 0, "strong_hit_rate": None,
    }
    shadow["horizons"][0].update(
        results, pending=0, by_regime={"Sideways <sample>": results},
        touch_n=1, touch_brier=.0188, touch_baseline_brier=.0293, pump_rate=0., dump_rate=0.,
    )
    html = render_site(report, live={**live, "direction": None, "shadow": shadow})
    text = parse_html(html).text
    assert "Hourly outlook unavailable" in text and "Historical hourly forecasts" not in text
    assert "Live results by market condition" in text and "0.2209" in text
    assert "Sideways &lt;sample&gt;" in html
    assert "Live sharp move accuracy" in text and "0.0188" in text and "0.0293" in text
    assert "None" not in text and "NaN" not in text


def test_direction_origin_must_match_the_forecast(hourly_dashboard):
    report, live = hourly_dashboard
    other = {**live["direction"], "origin": "2026-12-11T02:00:00Z"}
    with pytest.raises(ValueError, match="same closing time"):
        render_site(report, live={**live, "direction": other})


def test_live_table_prefers_issued_signals_and_preserves_legacy_scores(hourly_dashboard):
    report, live = hourly_dashboard
    shadow = copy.deepcopy(live["shadow"])
    row = shadow["horizons"][0]
    row.update(n=50, pending=0, hit_rate=.52, always_up_hit_rate=.5, reversal_hit_rate=.5,
               coverage_80=.8, brier=.249, baseline_brier=.25, strong_n=7, strong_hit_rate=3 / 7)

    def live_scores():
        text = parse_html(render_site(report, live={**live, "shadow": shadow})).text
        return text.split("Live hourly forecasts")[1].split("Historical hourly forecasts")[0]

    assert "42.9%" in live_scores()
    shadow["model"] = "hourly_direction_v3"
    assert "42.9%" not in live_scores()
    row.update(signal_n=3, signal_hit_rate=2 / 3)
    text = live_scores()
    assert "66.7%" in text and "42.9%" not in text
    row.update(signal_n=0, signal_hit_rate=None)
    assert "42.9%" not in live_scores()


def test_recent_scores_only_appear_for_a_distinct_sample(hourly_dashboard):
    report, live = hourly_dashboard
    shadow = copy.deepcopy(live["shadow"])
    scores = {
        "n": 2, "hit_rate": .5, "always_up_hit_rate": 1, "reversal_hit_rate": 0,
        "brier": .2521, "baseline_brier": .25, "coverage_80": 1,
    }
    row = shadow["horizons"][0]
    row.update(scores, recent=scores.copy(), pending=0)
    assert "last 30 days" not in parse_html(render_site(report, live={**live, "shadow": shadow})).text
    row["recent"].update(n=1, hit_rate=0., brier=.2756)
    text = parse_html(render_site(report, live={**live, "shadow": shadow})).text
    full, recent = text.split("Live results over the last 30 days")
    assert "0.2521" in full and "0.2756" in recent
