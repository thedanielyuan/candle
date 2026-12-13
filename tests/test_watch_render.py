"""Price odds and the historical performance of warnings use different denominators."""

import pytest

from candle.move_watch import TRIGGER
from candle.report import fmt
from candle.report.render import _environment
from tests.helpers_report import parse_html


def _render(**overrides):
    row = {
        "hours": 4, "threshold": .02, "pump_price": 48_841.4148, "dump_price": 46_926.0652,
        "prob_pump": .09629, "prob_dump": .11484,
        **overrides,
    }
    raw = _environment().get_template("watch.html.j2").render(h=row, fmt=fmt)
    return raw, parse_html("<!doctype html>" + raw).text


def test_legacy_paths_show_levels_and_odds_without_inventing_a_warning():
    html, text = _render()
    assert "Within 4h" in text and "Sharp move risk" not in html
    assert "Pump +2% · $48,841" in text and "Dump −2% · $46,926" in text
    assert "9.6%" in text and "11.5%" in text
    assert "Warnings unavailable" in text and "No warning history" in text
    assert "No alert" not in text and "None" not in text and "nan" not in text


@pytest.mark.parametrize(("up", "down", "status"), [
    (.19999, .10, "No alert"),
    (TRIGGER, .11, "Pump warning"),
    (.19, .21, "Dump warning"),
    (.32, .35, "Both warnings"),
])
def test_active_side_and_threshold_are_determined_before_rounding(up, down, status):
    html, text = _render(prob_pump=up, prob_dump=down, warn_pump=up >= TRIGGER,
                         warn_dump=down >= TRIGGER, warning_cutoff=TRIGGER, backtest=None)
    assert status + " · 20% trigger" in text
    assert html.count("watch-triggered") == (up >= TRIGGER) + (down >= TRIGGER)
    assert ("watch-active" in html) == (max(up, down) >= TRIGGER)
    if up == .19999:
        assert "<20%" in text and "20.0%" not in text


def test_holdout_rates_need_no_raw_hit_counts_and_preserve_denominators():
    pump = dict(n=6, alerts=3, hit_rate=1 / 3, false_share=2 / 3, false_alarm_rate=.5, recall=.5)
    dump = dict(n=6, alerts=0, hit_rate=None, false_share=None, false_alarm_rate=0, recall=None)
    html, text = _render(warning_cutoff=TRIGGER, warn_pump=False, warn_dump=False,
                         backtest={"warnings": {"pump": pump, "dump": dump}})
    visible = html.split("</summary>")[0]
    assert "33.3% of alerts hit" in visible and "66.7% false" in visible
    assert "50.0%" not in visible and "False positive rate 50.0%" in text
    assert "Recall 50.0%" in text and "3 alerts in 6 windows" in text
    assert "No past alerts" in visible and "Recall —" in text
    assert "None" not in text and "nan" not in text


def test_touch_gauges_mark_each_probability_and_the_unrounded_shared_trigger():
    html, _ = _render(warning_cutoff=TRIGGER, warn_pump=False, warn_dump=False)
    assert '--chance:9.63%;--trigger:20.00%' in html
    assert '--chance:11.48%;--trigger:20.00%' in html
    assert '<table' not in html
    old, _ = _render()
    assert '--chance:' in old and '--trigger:' not in old


def test_alert_deadline_is_fixed_to_the_forecast_close():
    _, text = _render(target_time="2026-12-13T19:00:00+00:00")
    assert "By 19:00 UTC" in text and "Within 4h" not in text
