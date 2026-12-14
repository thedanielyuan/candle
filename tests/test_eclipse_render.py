"""Contracts shared by the desktop and narrow Eclipse views."""

import base64
import copy
import json
import re

import pytest

from candle.report import render_site
from tests.helpers_report import parse_html
from tests.test_dashboard_render import dashboard
from tests.test_horizon_controls import NODE, run_controls
from tests.test_intelligence_integration import cached
from tests.test_outlook_page import ensemble


def test_eclipse_assets_stay_with_the_dashboard_and_out_of_the_plain_site(dashboard):
    report, live, _ = dashboard
    html = render_site(report, live=live)
    page = parse_html(html)
    style = "\n".join(page.styles)
    font = re.search(r'data:font/woff2;base64,([^"]+)', style)
    assert font and base64.b64decode(font[1], validate=True).startswith(b"wOF2")
    assert "SIL OPEN FONT LICENSE" in style
    maps = re.findall(r'data-texture="([^"]+)"', html)
    stills = re.findall(r'data:image/webp;base64,([^"]+)', style)
    assert len(maps) == 2 and len(stills) == 1
    for encoded in maps + stills:
        blob = base64.b64decode(encoded, validate=True)
        assert blob[:4] == b"RIFF" and blob[8:12] == b"WEBP"
    assert "Warning status and prices do not update" in page.text
    plain = render_site(report)
    assert all(marker not in plain for marker in ("data-texture=", "data:font/woff2", "data:image/webp"))


def test_two_warnings_keep_separate_odds_and_the_same_deadline(ensemble):
    report, live = ensemble
    four = live["outlook"]["horizons"][1]
    four.update(warn_pump=True, prob_pump=.237)
    original = copy.deepcopy(live)
    html = render_site(report, live=live)
    assert original == live
    page = parse_html(html)
    scripts = {attrs.get("id"): body for attrs, body in page.scripts}
    assert json.loads(scripts["price-series"]) == live["market"]["history"]
    assert json.loads(scripts["site-config"])["spotPrice"] == report["spot"]["price"]
    assert 'data-warning="both"' in html.split('data-call="4"', 1)[1].split(">", 1)[0]
    call = html.split('id="call-4"', 1)[1].split('class="odds"', 1)[0]
    assert "Pump warning 23.7%" in call and "Dump warning 32.0%" in call
    assert 'aria-controls="watch-4"' in call and f'datetime="{four["target_time"]}"' in call
    assert "By 04:00 UTC · 11 Dec" in call
    assert "43.0% higher" in page.text and "57.0% at or below" in page.text
    assert "24h · 00:00 UTC · 12 Dec" in page.text


def test_calendar_does_not_show_elapsed_releases_before_javascript_runs(cached, dashboard):
    report, live, _ = dashboard
    _, snapshot, _ = cached
    event = snapshot["signals"]["economic_calendar"]["events"][0]
    release = event["time"]
    upcoming = render_site(report, live=dict(live, intelligence=snapshot))
    assert f'data-event-time="{release}">' in upcoming
    assert 'id="calendar-ended" hidden' in upcoming
    closed = render_site(dict(report, generated_at=release), live=dict(live, intelligence=snapshot))
    assert f'data-event-time="{release}" hidden' in closed
    assert 'id="calendar-ended">' in closed


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_focus_follows_the_next_warning_if_its_panel_disappears():
    run_controls("""
      const page = load({1:"Pump", 4:"Dump"});
      const previous = page.doc.querySelectorAll("[data-pair]").find(p=>!p.hidden);
      page.doc.activeElement = {closest:()=>previous};
      let focused;
      for (const tab of page.doc.querySelectorAll("[data-call]"))
        tab.focus = () => { focused = tab.dataset.call; };
      now += hour;
      page.tick();
      page.check(4);
      assert.equal(focused, "4");
    """)
