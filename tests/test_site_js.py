"""Tests for the public page's script (candle/report/templates/site.js), run with node.

Only the script's pure helpers are tested here (reading the price feeds, falling back between them,
the old-forecast banner, number formatting); its behaviour in a page is checked in a real browser.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from importlib import resources
from pathlib import Path

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
SCRIPT = Path(str(resources.files("candle.report").joinpath("templates", "site.js")))


def run_js(tmp_path: Path, body: str):
    """Run ``body`` (it may ``await``) with the script's helpers as ``site``; return what it passes to ``done``."""
    runner = tmp_path / "run.js"
    runner.write_text(
        f"const site = require({json.dumps(str(SCRIPT))});\n"
        "const done = (x) => process.stdout.write(JSON.stringify(x));\n"
        f"(async () => {{\n{body}\n}})().catch((e) => {{ console.error(e); process.exit(1); }});\n",
        encoding="utf-8",
    )
    out = subprocess.run([NODE, str(runner)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_parse_feed_reads_each_provider(tmp_path):
    out = run_js(tmp_path, """done([
      site.parseFeed("Coinbase", {last: "46781.22", open: "47893.64", volume: "1.0"}),
      site.parseFeed("CoinGecko", {bitcoin: {usd: 46780, usd_24h_change: -2.28}}),
      site.parseFeed("Kraken", {result:{XXBTZUSD:{c:["46784.00","1"]}},error:[]}),
      site.parseFeed("Coinbase", {last: "46781.22"}),
    ]);""")
    assert out[0] == pytest.approx({"price": 46781.22, "change": 46781.22 / 47893.64 - 1})
    assert out[1] == pytest.approx({"price": 46780, "change": -0.0228})
    assert out[2] == {"price": 46784.0, "change": None}
    assert out[3] == {"price": 46781.22, "change": None}  # no 24-hour figure: keep the price, hide the change


def test_parse_feed_rejects_junk(tmp_path):
    out = run_js(tmp_path, """
      const coinbase = [{}, {last: "0", open: "1"}, {last: "-5"}, {last: "abc"}, {last: ""}, {last: null}, null, "<html>", []];
      const coingecko = [{}, {bitcoin: {usd: 0}}, {bitcoin: {usd: "x"}}, {bitcoin: null}, "<html>", null];
      const kraken = [{}, {result:{XXBTZUSD:{c:["-1"]}},error:[]}, {result:{XXBTZUSD:{c:["NaN"]}},error:[]},
                      {result:{XXBTZUSD:{c:["1"]}},error:["invalid"]}, {result:{XXBTZUSD:{c:"100"}},error:[]},
                      {result:{XXBTZUSDT:{c:["1"]}},error:[]}, "<html>", null];
      done({
        coinbase: coinbase.map((j) => site.parseFeed("Coinbase", j)),
        coingecko: coingecko.map((j) => site.parseFeed("CoinGecko", j)),
        kraken: kraken.map((j) => site.parseFeed("Kraken", j)),
        unknown: site.parseFeed("Elsewhere", {last: "1", lastPrice: "1"}),
      });""")
    assert all(v is None for v in out["coinbase"] + out["coingecko"] + out["kraken"]), out
    assert out["unknown"] is None


def test_load_price_falls_back_in_order_and_gives_up_quietly(tmp_path):
    out = run_js(tmp_path, """
      const ok = (json) => Promise.resolve({ok: true, json: () => Promise.resolve(json)});
      const feeds = [["Coinbase", "u1"], ["CoinGecko", "u2"], ["Kraken", "u3"]];
      const answers = {
        u1: () => Promise.reject(new Error("blocked")),
        u2: () => ok({bitcoin: {usd: 0}}),
        u3: () => ok({result:{XXBTZUSD:{c:["46784.00","1"]}},error:[]}),
      };
      const asked = [];
      const first = await site.loadPrice(feeds, (url) => { asked.push(url); return answers[url](); }, 1000);
      const html = await site.loadPrice([["Coinbase", "u"]],
        () => Promise.resolve({ok: true, json: () => Promise.reject(new SyntaxError("Unexpected token <"))}), 1000);
      const refused = await site.loadPrice([["Coinbase", "u"]],
        () => Promise.resolve({ok: false, json: () => Promise.resolve({last: "1", open: "1"})}), 1000);
      const slow = await site.loadPrice([["Coinbase", "u"]], () => new Promise(() => {}), 50);
      const offline = await site.loadPrice(feeds, () => Promise.reject(new Error("offline")), 1000);
      const noFetch = await site.loadPrice(feeds, () => { throw new TypeError("fetch is not defined"); }, 1000);
      const empty = await site.loadPrice([], () => ok({}), 1000);
      done({first, asked, html, refused, slow, offline, noFetch, empty});""")
    assert out["first"] == {"name": "Kraken", "price": 46784.0, "change": None}
    assert out["asked"] == ["u1", "u2", "u3"]
    assert [out[k] for k in ("html", "refused", "slow", "offline", "noFetch", "empty")] == [None] * 6


def test_stale_text(tmp_path):
    out = run_js(tmp_path, """
      const o = "2026-12-11T10:00:00Z", t = Date.parse(o), h = 3600000;
      done([site.staleText(o, t + 35 * h, 36), site.staleText(o, t + 40 * h, 36),
            site.staleText(o, t + 72 * h, 36), site.staleText("not a time", t + 72 * h, 36)]);""")
    assert out == [None, "This forecast is 40 hours old.", "This forecast is 3 days old.", None]


def test_old_forecast_banner_is_rechecked_while_the_page_stays_open(tmp_path):
    out = run_js(tmp_path, """
      const o = "2026-12-11T10:00:00Z", h = 3600000;
      let now = Date.parse(o) + 35 * h;  // opened 35 hours after the forecast: not old yet
      const el = {hidden: true, textContent: ""};
      const timers = [];
      const recheck = site.watchStale(el, o, 36, () => now, (fn, ms) => timers.push([fn, ms]));
      const opened = [el.hidden, el.textContent];
      now += 2 * h;  // the tab stays open past the 36-hour line: the next timer tick shows the banner
      timers[0][0]();
      const later = [el.hidden, el.textContent];
      now += 24 * h;  // back after a day away: the returned check updates it at once
      recheck();
      done([opened, timers.length, timers[0][1], later, el.textContent]);""")
    assert out == [
        [True, ""],
        1,
        60000,
        [False, "This forecast is 37 hours old. Its ranges may no longer fit today's price."],
        "This forecast is 2 days old. Its ranges may no longer fit today's price.",
    ]


def test_active_tab_follows_the_scroll_and_keeps_a_clicked_tab(tmp_path):
    # tops: each section's top relative to the view; probe: the line below the sticky bar
    out = run_js(tmp_path, """done([
      site.activeTab([0, 600, 1000, 1400], 300, false, -1),
      site.activeTab([-544, 56, 446, 850], 300, false, -1),
      site.activeTab([-944, -344, 46, 450], 300, true, -1),
      site.activeTab([-944, -344, 46, 450], 300, true, 2),
      site.activeTab([0, 600, 1000, 1400], 300, false, 3),
    ]);""")
    assert out == [
        0,  # top of the page: Price
        1,  # Forecast just under the bar, the next section's top still below the probe
        3,  # scrolled to the bottom by hand: the last tab
        2,  # Track record clicked, though the page cannot scroll it up to the bar
        3,  # a clicked tab stays lit while the page glides to it
    ]


def test_number_formatting(tmp_path):
    out = run_js(tmp_path, """done([site.formatUsd(46962.36), site.formatUsd(123456.5), site.formatUsd(999.4),
      site.formatChange(-0.0172), site.formatChange(0.031), site.formatChange(0.0004), site.formatChange(-0.0004)]);""")
    assert out == ["$46,962.36", "$123,456.50", "$999.40", "▼ 1.7%", "▲ 3.1%", "0.0%", "0.0%"]
