"""The front-page warning table must separate the price odds from alert reliability."""

import numpy as np
import pytest

from candle.move_watch import TRIGGER, score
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
    assert "Sharp moves · 4h" in text and "Sharp move risk" not in text
    assert "Pump +2%" in text and "Dump −2%" in text
    assert "9.6%" in text and "11.5%" in text
    for price in ("$48,841", "$46,926"):
        assert f'class="watch-level">{price}' in html
        assert f'class="watch-mobile-level">{price}' in html
    assert "Warnings unavailable" in text and "No warning history" in text
    assert "Below" not in text and "None" not in text and "nan" not in text


@pytest.mark.parametrize(("up", "down", "status"), [
    (.19999, .10, "Below 20% warning threshold"),
    (TRIGGER, .11, "Pump warning"),
    (.19, .21, "Dump warning"),
    (.32, .35, "Both warnings"),
])
def test_active_side_and_threshold_are_determined_before_rounding(up, down, status):
    html, text = _render(prob_pump=up, prob_dump=down, warn_pump=up >= TRIGGER,
                         warn_dump=down >= TRIGGER, warning_cutoff=TRIGGER, backtest=None)
    assert status in text
    assert html.count("watch-triggered") == (up >= TRIGGER) + (down >= TRIGGER)
    assert ("watch-active" in html) == (max(up, down) >= TRIGGER)
    if up == .19999:
        assert "<20%" in text and "20.0%" not in text


def test_past_warnings_do_not_use_the_false_positive_denominator_for_false_share():
    pump = score(np.array([.20, .25, .29, .12, .04, .05]), np.array([True, False, False, True, False, False]))
    dump = score(np.zeros(6), np.zeros(6, dtype=bool))
    html, text = _render(warning_cutoff=TRIGGER, warn_pump=False, warn_dump=False,
                         backtest={"warnings": {"start": "2023-08-01T00:00:00Z", "pump": pump, "dump": dump}})
    table = html.split("</table>")[0]
    assert "33.3%" in table and "66.7%" in table
    assert "50.0%" not in table and "False positive rate 50.0%" in text
    assert "Recall 50.0% (1 of 2 moves)" in text
    assert "Warnings 3 · Hits 1 · False alarms 2" in text
    assert "since 2023" in text
    assert "Recall —" in text and "None" not in text and "nan" not in text
