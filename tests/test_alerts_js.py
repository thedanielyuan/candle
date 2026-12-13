"""Run the alert script against a small event-driven DOM in Node, without a network."""

import json
import shutil
import subprocess
from importlib import resources

import pytest

from candle.report.render import _environment
from tests.helpers_report import parse_html

NODE = shutil.which("node")
SCRIPT = resources.files("candle.report").joinpath("templates", "alerts.js").read_text(encoding="utf-8")


def _html(intraday=None):
    return "<!DOCTYPE html>" + _environment().get_template("alerts.html.j2").render(intraday=intraday)


def test_alert_template_presets_and_missing_intraday():
    html = _html({"horizons": [{
        "pump_price": 101.234, "dump_price": 98.76, "target_time": "2026-12-12T11:00:00Z",
    }]})
    assert 'id="alerts-preset" data-end="2026-12-12T11:00:00Z" hidden' in html
    assert 'value="101.23"' in html and 'value="98.76"' in html
    assert 'value="' not in _html()
    assert "price-alerts" in parse_html(html).ids


HARNESS = """
const assert = require("node:assert/strict");
const store = new Map();
const notices = [];
let requests = 0, permission = "default", grant = true;
const sessionStorage = {
  getItem: key => store.get(key) ?? null,
  setItem: (key,value) => store.set(key,value),
  removeItem: key => store.delete(key)
};
function load(storage = sessionStorage, end = null) {
  function element() {
    return {
      dataset: {}, textContent: "", hidden: false, checked: false,
      addEventListener(name, handler) { this[name] = handler; },
      setAttribute(key, value) { this[key] = value; },
      showModal() { this.open = true; }, close() { this.open = false; },
      querySelector(selector) { assert.equal(selector, "span"); return {}; },
      focus() {}
    };
  }
  const elements = Object.fromEntries(ids.map(id => [id, element()]));
  const el = id => elements[id];
  if (end) {
    elements["alerts-preset"] = element();
    el("alerts-preset").dataset.end = end;
    el("alerts-above").defaultValue = "101.23";
    el("alerts-below").defaultValue = "98.76";
  }
  const doc = Object.assign(element(), {title:"Candle", getElementById:el});
  const win = {
    location: {pathname:"/site/index.html"}, sessionStorage:storage,
    Notification: class {
      static get permission() { return permission; }
      static async requestPermission() { requests++; permission = grant ? "granted" : "denied"; }
      constructor(title, options) { notices.push(options.body); }
    }
  };
  new Function("document", "window", script)(doc, win);
  const button = el("alert-button");
  const quote = (price,name="Feed",time=Date.now()) => doc["candle-quote"]({detail:{price,name,time}});
  const submit = (up,down) => {
    el("alerts-above").value = up;
    el("alerts-below").value = down;
    el("alerts-form").submit({preventDefault(){}});
  };
  return {el, doc, button, quote, submit, armed:() => button["aria-pressed"] === "true"};
}
"""


def run_js(body):
    if not NODE:
        pytest.skip("node is not installed")
    ids = ["alert-button", *parse_html(_html()).ids]
    code = (f"const ids={json.dumps(ids)}, script={json.dumps(SCRIPT)};\n" + HARNESS +
            "(async () => {" + body + "})().catch(e => {console.error(e); process.exit(1)});")
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=10)
    assert out.returncode == 0, out.stderr


def test_alert_only_arms_on_valid_levels_and_observes_one_live_quote():
    run_js("""
      const {el, doc, button, quote, submit, armed} = load();
      button.click();
      for (const levels of [["",""], ["100","100"], ["90","100"], ["0",""], ["","-2"], ["xyz",""]]) {
        submit(...levels);
        assert(!armed() && el("price-alerts").open && el("alerts-error").textContent);
      }
      submit("101","99");
      assert(armed() && !el("price-alerts").open);
      for (const price of [0, -50, NaN, Infinity, "110", null, 100]) quote(price);
      assert(armed() && el("alerts-banner").hidden);
      quote(101, "<img>");
      const hit = el("alerts-message").textContent;
      assert(!armed() && !el("alerts-banner").hidden);
      assert(hit.includes("$101.00") && hit.includes("<img>") && doc.title.includes("Alert"));
      quote(90);
      assert.equal(hit, el("alerts-message").textContent);
      assert.equal(requests, 0);
      assert.equal(notices.length, 0);
      el("alerts-dismiss").click();
      assert(el("alerts-banner").hidden && doc.title === "Candle" && store.size === 0);
    """)


def test_delayed_standby_and_pre_edit_trades_cannot_trigger_an_alert():
    run_js("""
      let now = Date.parse("2026-12-12T12:34:56Z");
      Date.now = () => now;
      let tab = load();
      tab.submit("101", "");
      now += 200;
      tab.submit("102", "");
      tab = load();
      for (const time of [null, NaN, now - 1, now + 1]) tab.quote(103, "Kraken", time);
      assert(tab.armed());
      now += 1000;
      tab.quote(103, "Kraken", now - 1000);
      assert(tab.armed());
      tab.quote(103, "Bitstamp", now - 999);
      assert(!tab.armed() && tab.el("alerts-message").textContent.includes("Bitstamp"));
    """)


def test_optional_notifications_and_one_shot_through_watch_reload():
    run_js("""
      let tab = load();
      tab.button.click();
      const desktop = tab.el("alerts-desktop");
      desktop.checked = true;
      await desktop.change();
      assert.equal(requests, 1);
      tab.submit("","95");
      tab = load();
      tab.quote(1000);
      assert(tab.armed());
      tab.quote(95);
      assert(!tab.armed() && tab.el("alerts-banner").dataset.side === "down");
      assert.equal(notices.length, 1);
      tab = load();
      assert(!tab.armed() && !tab.el("alerts-banner").hidden);
      tab.quote(94);
      assert.equal(notices.length, 1);
      assert.equal(requests, 1);
      tab.el("alerts-dismiss").click();
      tab.button.click();
      tab.submit("100", "");
      tab.quote(110);
      assert.equal(notices.length, 1); // permission alone is not an opt-in
    """)


def test_denied_permissions_or_storage_still_allow_local_alerts_and_cancellation():
    run_js("""
      grant = false;
      const {el, button, submit, quote, armed} = load(null);
      button.click();
      const desktop = el("alerts-desktop");
      desktop.checked = true;
      await desktop.change();
      assert(!desktop.checked && !el("alerts-storage").hidden);
      submit("99", "");
      assert(armed());
      button.click();
      el("alerts-stop").click();
      quote(120);
      assert(!armed() && el("alerts-banner").hidden);
      button.click();
      submit("99", "");
      quote(120);
      assert(!armed() && !el("alerts-banner").hidden && notices.length === 0);
    """)


def test_expired_forecast_suppresses_only_unsaved_presets():
    run_js("""
      const expired = "2000-01-01T00:00:00Z", future = "2100-01-01T00:00:00Z";
      let tab = load(sessionStorage, expired);
      tab.button.click();
      assert.equal(tab.el("alerts-above").value, "");
      assert.equal(tab.el("alerts-below").value, "");
      assert(tab.el("alerts-preset").hidden);
      tab = load(sessionStorage, future);
      tab.button.click();
      assert.equal(tab.el("alerts-above").value, "101.23");
      assert.equal(tab.el("alerts-below").value, "98.76");
      assert(!tab.el("alerts-preset").hidden);
      tab.el("alerts-preset").dataset.end = expired;
      tab.submit("120", "98.76");
      assert(!tab.armed() && tab.el("price-alerts").open);
      assert.equal(tab.el("alerts-above").value, "120");
      assert.equal(tab.el("alerts-below").value, "");
      assert(tab.el("alerts-preset").hidden && tab.el("alerts-error").textContent);
      tab.submit("120", "");
      tab = load(sessionStorage, expired);
      tab.button.click();
      assert(tab.armed() && tab.el("alerts-preset").hidden);
      assert.equal(Number(tab.el("alerts-above").value), 120);
      assert.equal(tab.el("alerts-below").value, "");
      tab.quote(119);
      assert(tab.armed());
      tab.quote(120);
      assert(!tab.armed() && !tab.el("alerts-banner").hidden);
    """)
