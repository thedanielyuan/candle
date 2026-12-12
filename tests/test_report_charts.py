"""Tests for the report's SVG helpers and chart geometry (candle.report.svg, candle.report.charts)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from markupsafe import Markup
from scipy.stats import norm

from candle.report.charts import BANDS, NARROW, WIDE, FanChart, MemberRow, MembersPanel, build_cone
from candle.report.glossary import ROLE_GROUPS, ROLE_LABELS, label_lines, model_sentence, role_label
from candle.report.schema import ROLES
from candle.report.svg import nice_domain, num, spread_labels, tag, time_ticks
from tests.helpers_report import parse_html

UTC = timezone.utc
LEVELS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)


def normal_knots(daily_vol: float, drift: float = 0.0, horizons=(1, 7, 30)) -> dict[int, dict[float, float]]:
    return {h: {lv: drift * h + daily_vol * math.sqrt(h) * norm.ppf(lv) for lv in LEVELS} for h in horizons}


def test_cone_passes_through_every_given_quantile():
    knots = normal_knots(0.03, drift=0.001)
    knots[7] = {lv: q * 1.2 for lv, q in knots[7].items()}  # a non-random-walk shape at 7 days
    cone = build_cone(50_000.0, knots)
    assert cone.days == list(range(31))
    for h, qs in knots.items():
        for lv, q in qs.items():
            assert cone.prices[lv][h] == pytest.approx(50_000.0 * math.exp(q), rel=1e-12)


def test_cone_starts_at_the_origin_price_and_never_crosses():
    cone = build_cone(123.0, normal_knots(0.05))
    assert all(cone.prices[lv][0] == pytest.approx(123.0) for lv in LEVELS)
    grid = np.array([cone.prices[lv] for lv in LEVELS])
    assert (np.diff(grid, axis=0) >= -1e-12).all()


def test_cone_widens_like_sqrt_time_for_a_random_walk():
    cone = build_cone(1.0, normal_knots(0.02))
    width = np.log(np.array(cone.prices[0.9][1:]) / np.array(cone.prices[0.1][1:]))
    days = np.arange(1, 31)
    np.testing.assert_allclose(width, width[0] * np.sqrt(days), rtol=1e-9)


def test_cone_with_missing_horizons():
    only_7 = build_cone(100.0, normal_knots(0.03, horizons=(7,)))
    assert only_7.last_day == 7
    assert build_cone(100.0, {}) is None
    gap = build_cone(100.0, normal_knots(0.03, horizons=(1, 30)))
    assert gap.last_day == 30 and len(gap.days) == 31


@pytest.mark.parametrize(
    "lo,hi,target",
    [(40_000, 171_000, 5), (38_000, 103_000, 4), (0.00011, 0.00047, 5), (-0.12, 0.31, 3), (5.0, 5.0, 4), (0.69, 0.97, 4)],
)
def test_nice_domain_covers_data_with_round_even_ticks(lo, hi, target):
    d0, d1, ticks = nice_domain(lo, hi, target)
    assert d0 <= lo and d1 >= hi
    assert ticks[0] == d0 and ticks[-1] == d1
    steps = np.diff(ticks)
    np.testing.assert_allclose(steps, steps[0], rtol=1e-9)
    assert 2 <= len(ticks) <= target + 4
    if hi > lo:
        assert (d1 - d0) / (hi - lo) < 1.6, "axis wastes too much space"


def test_nice_domain_hugs_a_price_range():
    assert nice_domain(40_000, 171_000, 5)[:2] == (40_000, 180_000)


def test_time_ticks_months_and_years():
    t0, t1 = datetime(2026, 6, 14, tzinfo=UTC), datetime(2027, 1, 10, tzinfo=UTC)
    ticks = time_ticks(t0, t1, 8)
    assert [label for _, label in ticks] == ["Jul 2026", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan 2027"]
    assert len(time_ticks(t0, t1, 4)) <= 4
    long = time_ticks(datetime(2016, 12, 30, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC), 6)
    assert [label for _, label in long] == ["2018", "2020", "2022", "2024", "2026"]


def test_spread_labels_keeps_order_and_gap():
    placed = spread_labels([100.0, 101.0, 102.0, 200.0], 14.0, 0.0, 300.0)
    assert placed == sorted(placed)
    assert all(b - a >= 14.0 - 1e-6 for a, b in zip(placed, placed[1:]))
    assert placed[3] == 200.0


def test_tag_escapes_text_and_attributes():
    out = tag("text", {"x": 1.24, "class": 'a"b', "skip": None}, "<script>&")
    assert out == Markup('<text x="1.2" class="a&#34;b">&lt;script&gt;&amp;</text>')
    assert tag("line", {"x1": 0}) == Markup('<line x1="0"/>')
    assert str(tag("g", None, Markup("<b/>"))) == "<g><b/></g>"


def test_num_is_compact_and_never_negative_zero():
    assert [num(x) for x in (1.0, 1.04, -0.04, 12.36, -3.0)] == ["1", "1", "0", "12.4", "-3"]


def test_fan_chart_svg_is_well_formed_and_hover_ordered():
    origin = datetime(2026, 12, 11, tzinfo=UTC)
    history = [(origin - timedelta(days=200 - i), 90_000.0 + 50.0 * i) for i in range(201)]
    chart = FanChart(history, origin, history[-1][1], build_cone(history[-1][1], normal_knots(0.03)))
    for lay in (WIDE, NARROW):
        svg = str(chart.svg(lay, "label <x>", "v-test"))
        parse_html("<!DOCTYPE html>" + svg)
        assert svg.count('class="band band') == len(BANDS)
        assert 'aria-label="label &lt;x&gt;"' in svg
    assert len(chart.history) == 181  # trimmed to 180 days before the origin, plus the origin
    fs = [p["f"] for p in chart.hover()["points"]]
    assert fs == sorted(fs) and 0.0 <= fs[0] and fs[-1] <= 1.0
    assert len(fs) == 181 + 30


def test_fan_chart_keeps_only_the_requested_history():
    origin = datetime(2026, 12, 11, tzinfo=UTC)
    history = [(origin - timedelta(days=399 - i), 90_000.0 + 10.0 * i) for i in range(400)]
    chart = FanChart(history, origin, history[-1][1], build_cone(history[-1][1], normal_knots(0.03)), history_days=90)
    assert chart.history[0][0] == origin - timedelta(days=90) and chart.history[-1][0] == origin
    assert len(chart.history) == 91


def test_members_panel_truncates_long_names_but_hover_keeps_them():
    rows = [MemberRow("a_really_long_model_name_v2", ("ensemble member,", "weight 50%"), 0.01, -0.03, 0.05, False)]
    panel = MembersPanel(rows)
    svg = str(panel.svg("x"))
    assert "a_really_long_mode…" in svg
    assert panel.hover()["points"][0]["title"] == "a_really_long_model_name_v2 · ensemble member, weight 50%"


def test_members_panel_rows_with_two_label_lines_are_taller_and_hover_follows_them():
    rows = [
        MemberRow("final", ("final forecast",), 0.01, -0.03, 0.05, True),
        MemberRow("chronos", ("challenger,", "not in the ensemble"), 0.0, -0.04, 0.04, False),
        MemberRow("garch", ("ensemble member,", "weight 30%"), 0.01, -0.03, 0.05, False),
    ]
    panel = MembersPanel(rows)
    assert panel.plot_height == MembersPanel.ROW_H + 2 * MembersPanel.ROW_H2
    fs = [p["f"] for p in panel.hover()["points"]]
    one, two = MembersPanel.ROW_H, MembersPanel.ROW_H2
    total = one + 2 * two
    assert fs == pytest.approx([one / 2 / total, (one + two / 2) / total, (one + 1.5 * two) / total], abs=1e-5)
    svg = str(panel.svg("x"))
    parse_html("<!DOCTYPE html>" + svg)
    assert "not in the ensemble" in svg and "challenger," in svg


def test_glossary_covers_every_role_and_breaks_long_labels():
    assert set(ROLE_LABELS) == set(ROLE_GROUPS) == set(ROLES)
    assert role_label("member", 0.3) == "ensemble member, weight 30%"
    assert role_label("challenger", None) == "challenger, not in the ensemble"
    assert label_lines(role_label("challenger")) == ("challenger,", "not in the ensemble")
    assert label_lines(role_label("ensemble")) == ("intermediate ensemble",)
    assert label_lines(role_label("final")) == ("final forecast",)
    assert model_sentence("gbm_ridge").startswith("gbm_vol plus a linear tilt")  # a leading model name stays as is
    assert model_sentence("har").startswith("A regression") and model_sentence("har").endswith(".")
    assert model_sentence("nobody_knows") == "No description of this model is available."
