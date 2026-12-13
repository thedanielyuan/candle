"""Tests for rendering the public page (candle.report.render_site / write_site)."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from importlib import resources

import pytest

from candle.report import render_site, sample_report_data, write_site
from candle.report.site import PRICE_FEEDS, PRICE_STANDBYS, PRICE_STREAM
from tests.helpers_report import NETWORK_JS, external_references, parse_html
from tests.test_site_view import dollars, q_price

HOSTILE = '<script>alert("x")</script><img src=x onerror=alert(1)>'
#: Where the page's script may ask for the live price ("https://api.coingecko.com/", ...).
FEED_ORIGINS = tuple("/".join(url.split("/")[:3]) + "/" for _, url in PRICE_FEEDS)


@pytest.fixture(scope="module")
def sample() -> dict:
    return sample_report_data(seed=0)


@pytest.fixture(scope="module")
def html(sample) -> str:
    return render_site(sample)


def mutated(sample: dict, edit) -> dict:
    data = copy.deepcopy(sample)
    edit(data)
    return data


def section(html: str, sid: str) -> str:
    return re.search(rf'<section id="{sid}".*?</section>', html, re.S).group(0)


def text_of(fragment: str) -> str:
    return parse_html("<!DOCTYPE html>" + fragment).text


# --------------------------------------------------------------------------------------
# a well-formed, self-contained page with four tabbed sections
# --------------------------------------------------------------------------------------


def test_well_formed_with_four_tabbed_sections(html):
    page = parse_html(html)
    for sid in ("price", "forecast", "track-record", "about"):
        assert sid in page.ids
    nav = re.search(r'<nav class="tabs".*?</nav>', html, re.S).group(0)
    assert re.findall(r'href="#([a-z-]+)"', nav) == ["price", "forecast", "track-record", "about"]


def outside_requests(html: str) -> list[str]:
    """What the page could ask for outside itself, other than its price feeds (empty when nothing else).

    Allow one WebSocket constructor and one fallback fetch call site across all scripts.
    """
    found = []
    for finding in external_references(html):
        if finding.startswith("script uses "):
            continue  # counted below: every call, not only the first
        url = re.fullmatch(r"absolute URL '(.*)'", finding)
        if not (url and (url.group(1) in (PRICE_STREAM, *PRICE_STANDBYS.values()) or url.group(1).startswith(FEED_ORIGINS))):
            found.append(finding)
    js = "\n".join(body for attrs, body in parse_html(html).scripts if attrs.get("type") != "application/json")
    allowed = ("fetch", "WebSocket")
    found += [f"script uses {m.group(0)!r}" for m in NETWORK_JS.finditer(js) if m.group(0) not in allowed]
    for name in allowed:
        calls = len(re.findall(rf"\b{name}\s*\(", js))
        if calls > 1:
            found.append(f"script calls {name} {calls} times")
    return found


def test_only_outside_requests_are_the_price_feeds(html):
    assert outside_requests(html) == []
    assert "new window.WebSocket(feed.url)" in html


def test_the_request_check_sees_every_network_call(html):
    end = html.rindex("</script>")
    tracked = html[:end] + 'navigator.sendBeacon("/t", "x"); new XMLHttpRequest(); fetch("/t");\n' + html[end:]
    found = outside_requests(tracked)
    for call in ("sendBeacon", "XMLHttpRequest", "fetch"):
        assert any(call in f for f in found), (call, found)


def test_the_request_check_rejects_extra_or_unapproved_sockets(html):
    end = html.rindex("</script>")
    extra = html[:end] + "new window.WebSocket(feed.url);" + html[end:]
    assert "script calls WebSocket 2 times" in outside_requests(extra)
    for stream in (PRICE_STREAM, *PRICE_STANDBYS.values()):
        other = stream.replace("wss://", "wss://wrong.")
        assert f"absolute URL {other!r}" in outside_requests(html.replace(stream, other))


def test_page_script_hooks_are_present(html):
    page = parse_html(html)
    assert re.search(r'<html lang="en" class="no-js">', html)
    for hook in ("data-live-price", "data-live-status", "data-live-source"):
        assert re.search(rf"<[a-z]+ [^>]*\b{hook}\b", html), hook
    for hidden_hook in ("data-live-change", "data-stale"):
        assert re.search(rf"<[a-z]+ [^>]*\b{hidden_hook}\b[^>]*\bhidden\b", html), hidden_hook
    scripts = {attrs.get("id"): js for attrs, js in page.scripts}
    config = json.loads(scripts["site-config"])
    assert config["stream"] == PRICE_STREAM
    assert config["standbys"] == PRICE_STANDBYS
    assert set(config) == {
        "origin", "originPrice", "spotPrice", "spotTime", "staleHours", "pollSeconds", "feeds", "stream", "standbys"}
    assert json.loads(scripts["hover-fan"])["points"]
    assert re.search(r'<figure class="chart" data-hover="fan"[^>]*>.*?<div class="tip"', html, re.S)


# --------------------------------------------------------------------------------------
# the numbers and the honesty
# --------------------------------------------------------------------------------------


def test_shows_the_numbers(sample, html):
    text = parse_html(html).text
    assert "$91,762" in text  # the sample's spot price, whole dollars
    for days in (1, 7, 30):
        assert dollars(q_price(sample, days, 0.5)) in text
        assert f"8 in 10 chance: {dollars(q_price(sample, days, 0.1))} – {dollars(q_price(sample, days, 0.9))}" in text
    assert "51% chance it ends higher than $92,400" in text


def test_not_financial_advice_and_no_buy_sell_language(html):
    assert "Not financial advice" in text_of(section(html, "about"))
    assert "not financial advice" in text_of(re.search(r"<footer.*?</footer>", html, re.S).group(0)).lower()
    text = parse_html(html).text.lower()
    for word in (" buy", " sell", "bullish", "bearish", "take profit", "stop loss", "go long", "go short"):
        assert word not in text, word


def test_no_raw_missing_values(html):
    text = parse_html(html).text
    for bad in ("nan", "NaN", "None", "inf", "e+0", "e-0"):
        assert f" {bad} " not in f" {text} " and f"{bad}%" not in text, bad


def test_content_is_visible_without_javascript():
    css = resources.files("candle.report").joinpath("templates", "site.css").read_text(encoding="utf-8")
    hiding = [selector.strip() for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
              if re.search(r"opacity:\s*0(?![.\d])", body)]
    assert hiding, "the fade-in should hide sections until they scroll in"
    for selector in hiding:
        for part in selector.split(","):
            assert part.strip().startswith(".js "), part


def test_hostile_text_is_escaped(sample):
    def hostile(d):
        d["spot"]["source"] = HOSTILE
        d["forecast"]["horizons"][1].update(log_return_quantiles=None, prob_up=None, note=HOSTILE)

    out = render_site(mutated(sample, hostile))
    assert '<script>alert' not in out and "<img src=x" not in out
    parse_html(out)


def test_untested_and_missing_horizon_still_render(sample):
    def bare(d):
        d["backtest"] = None
        d["forecast"]["horizons"][1].update(log_return_quantiles=None, prob_up=None, note="model failed")

    text = parse_html(render_site(mutated(sample, bare))).text
    assert "Not tested yet" in text and "No forecast" in text and "model failed" in text


# --------------------------------------------------------------------------------------
# determinism, size, writing
# --------------------------------------------------------------------------------------


def test_deterministic_and_independent_of_tz_and_hash_seed(sample, html):
    assert render_site(copy.deepcopy(sample)) == html
    code = ("import sys; from candle.report import render_site, sample_report_data; "
            "sys.stdout.write(render_site(sample_report_data(seed=1)))")
    outputs = []
    for seed, tz in (("1", "UTC"), ("2", "America/New_York")):
        env = {**os.environ, "PYTHONHASHSEED": seed, "TZ": tz, "LC_ALL": "C"}
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.append(run.stdout)
    assert outputs[0] == outputs[1] == render_site(sample_report_data(seed=1))


def test_size_budget(html):
    assert len(html.encode("utf-8")) < 300_000


def test_write_site_creates_folders(tmp_path, sample, html):
    out = write_site(sample, tmp_path / "a" / "index.html")
    assert out == tmp_path / "a" / "index.html" and out.read_text(encoding="utf-8") == html
