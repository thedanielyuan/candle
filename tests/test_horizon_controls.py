"""Exercise the dashboard's paired forecast controls on a simulated browser clock."""

import shutil
import subprocess
from importlib import resources

import pytest

NODE = shutil.which("node")
SCRIPT = resources.files("candle.report").joinpath("templates", "horizon.js")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = """
const assert = require("node:assert/strict");
const script = require("node:fs").readFileSync(process.argv[1], "utf8");
const store = new Map();
const storage = {getItem:key=>store.get(key) ?? null, setItem:(key,value)=>store.set(key,value)};
const epoch = Date.parse("2025-02-01T00:00:00Z"), hour = 3600000;
let now = epoch;
Date.now = () => now;
function load(warnings = {}, {origin = epoch, path = "/index.html", memory = storage,
                              hours = [24,4,1], expired = []} = {}) {
  const events = {addEventListener(name, fn) { this[name] = fn; }};
  const win = {...events, location:{pathname:path}, sessionStorage:memory};
  const buttons = hours.map(h => ({
    ...events,
    dataset:{call:String(h), until:new Date(origin+h*hour).toISOString(), expired:String(expired.includes(h))},
    querySelector(s) { assert.equal(s, ".flare"); return warnings[h] ? {title:warnings[h]} : null; },
    setAttribute(name, value) { this[name] = value; }
  }));
  const pairs = buttons.flatMap(b => ["call","watch"].map(kind => ({
    kind, dataset:{pair:b.dataset.call, until:b.dataset.until, expired:b.dataset.expired}
  })));
  const deadlines = [...buttons,...pairs];
  const doc = {...events, querySelectorAll:s=>({
    "[data-call]":buttons, "[data-pair]":pairs, "[data-until]":deadlines
  })[s]};
  let tick;
  new Function("document", "window", "setInterval", script)(doc, win, fn => {tick=fn;});
  return {
    doc, win, tick, click:h=>buttons.find(b=>b.dataset.call===String(h)).click(),
    check(h) {
      assert.deepEqual(buttons.filter(b=>b["aria-pressed"]==="true").map(b=>b.dataset.call), [String(h)]);
      assert.deepEqual(pairs.filter(p=>!p.hidden).map(p=>[p.kind,p.dataset.pair]),
                       [["call",String(h)],["watch",String(h)]]);
      for (const {dataset:d} of deadlines) {
        const ended = expired.includes(Number(d.call || d.pair)) || Date.parse(d.until) <= now;
        assert.equal(d.expired, String(ended));
      }
    }
  };
}
"""


def run_controls(checks):
    result = subprocess.run([NODE, "-e", HARNESS + checks, str(SCRIPT)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_earliest_live_warning_then_four_hours_and_remaining_live_windows():
    run_controls("""
      load().check(4);
      const tab = load({1:"Pump",24:"Dump"});
      tab.check(1);
      now += hour;
      tab.tick();
      tab.check(24);
      load({1:"Pump"}).check(4);
      now += 3 * hour;
      load({1:"Pump",4:"Dump"}).check(24);
      now += 20 * hour;
      tab.win.pageshow();
      tab.check(4);
    """)


def test_explicit_choice_survives_expiry_hidden_tab_and_reload():
    run_controls("""
      const alerts = {1:"Pump",4:"Dump"};
      const tab = load(alerts);
      tab.click(1);
      now += hour;
      tab.doc.visibilitychange();
      tab.check(1);
      load(alerts).check(1);
      tab.click(24);
      load(alerts).check(24);
      load().check(24);
      load({}, {path:"/another.html"}).check(4);
      load({}, {hours:[1,4]}).check(4);
    """)


def test_new_warning_side_or_deadline_takes_priority_without_resetting_preference():
    run_controls("""
      const tab = load({1:"Pump"});
      tab.click(24);
      tab.check(24);
      load({1:"Pump"}).check(24);
      load({1:"Dump"}).check(1);
      load({1:"Pump",4:"Dump"}).check(4);
      now += hour;
      const renewed = load({1:"Pump"}, {origin:now});
      renewed.check(1);
      now += hour;
      renewed.tick();
      renewed.check(24);
    """)


def test_storage_failure_and_expired_server_markup_never_revive_a_warning():
    run_controls("""
      load({}, {hours:[]});
      const tab = load({1:"Pump"}, {memory:null, expired:[1]});
      tab.check(4);
      tab.click(24);
      tab.check(24);
      now += 24 * hour;
      tab.tick();
      tab.check(24);
    """)
