"""Exercise local and hosted dashboard updates without network access."""

import json
import shutil
import subprocess
from importlib import resources

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
SCRIPT = resources.files("candle.report").joinpath("templates", "dashboard.js").read_text(encoding="utf-8")

HARNESS = """
const assert = require("node:assert/strict");
const store = new Map();
const original = "Sat, 12 Dec 2026 08:00:00 GMT";
const newer = "Sat, 12 Dec 2026 09:00:00 GMT";
function load(url = "https://example.github.io/candle/#market", age = 0) {
  let now = Date.parse(original) + age;
  const page = {calls: 0, reloads: 0, modified: newer, ok: true};
  const location = new URL(url);
  location.reload = () => { page.reloads++; };
  const nodes = {
    "price-series": {textContent: "{}"}, "projection": {textContent: "[]"},
    "site-config": {textContent: JSON.stringify({origin:original})},
    "forecast-chart": {}, "price-history": {},
    "alerts-storage": {hidden:true}, "alerts-banner": {hidden:true},
    "update-help": {hidden:true}, local: {hidden:true}
  };
  for (const id of ["forecast-chart", "price-history"]) {
    nodes[id] = {parentNode:{querySelector(){}}, addEventListener(){}};
  }
  const doc = {
    lastModified:original, getElementById:id => nodes[id],
    querySelectorAll:sel => sel === "[data-local-help]" ? [nodes.local] : [],
    querySelector:sel => sel === "dialog[open]" ? page.editing :
      sel.startsWith("#alert-button") ? page.armed : null,
    addEventListener(event, fn) { if (event === "visibilitychange") this.visible = fn; }
  };
  const win = {
    addEventListener(){},
    async fetch(url, options) {
      page.calls++;
      page.request = {url, options};
      if (page.onRequest) await page.onRequest();
      return {ok:page.ok, headers:{get:key => key === "Last-Modified" ? page.modified : null}};
    }
  };
  const session = {getItem:key => store.get(key), setItem:(key,value) => store.set(key,value)};
  const timers = [];
  new Function("document","window","location","sessionStorage","setInterval","Date",script)(
    doc, win, location, session, fn => timers.push(fn), class extends Date {static now() {return now;}}
  );
  return Object.assign(page, {doc, nodes, location, async tick(ms = 120000) {
    now += ms;
    await Promise.all(timers.map(fn => fn()));
  }});
}
"""


def run_js(body):
    code = (f"const script={json.dumps(SCRIPT)};\n" + HARNESS +
            "(async () => {" + body + "})().catch(e => {console.error(e); process.exit(1)});")
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=10)
    assert out.returncode == 0, out.stderr


def test_hosted_rechecks_current_path_and_refreshes_only_for_new_versions():
    run_js("""
      const page = load();
      assert(page.nodes.local.hidden && !page.nodes["update-help"].hidden);
      await page.tick(119999);
      assert.equal(page.calls, 0);
      for (const modified of [original, null, "bad", "Sat, 12 Dec 2026 07:00:00 GMT"]) {
        page.modified = modified;
        await page.tick();
      }
      assert.equal(page.calls, 4);
      assert.equal(page.request.url, page.location.href);
      assert.equal(page.request.options.method, "HEAD");
      assert.equal(page.request.options.cache, "no-cache");
      assert.equal(page.request.options.mode, "same-origin");
      page.modified = newer;
      page.ok = false;
      await page.tick();
      page.ok = true;
      page.onRequest = () => {throw Error("offline");};
      await page.tick();
      assert.equal(page.reloads, 0);
      page.onRequest = null;
      await page.tick();
      assert.equal(page.reloads, 1);
      assert.equal(page.location.hash, "#market");
      const cached = load();
      await cached.tick();
      assert.equal(cached.reloads, 0);
      cached.modified = "Sat, 12 Dec 2026 10:00:00 GMT";
      await cached.tick();
      assert.equal(cached.reloads, 1);
    """)


def test_expired_hosted_snapshot_checks_immediately_then_observes_cooldown():
    run_js("""
      assert.equal(load(undefined, 3599999).calls, 0);
      assert.equal(load("file:///reports/site/index.html?watch=1", 3600000).calls, 0);
      const page = load(undefined, 3600000);
      assert.equal(page.calls, 1);
      assert.equal(page.request.options.method, "HEAD");
      page.modified = original;
      await page.tick(119999);
      assert.equal(page.calls, 1);
      assert.equal(page.reloads, 0);
      page.modified = newer;
      await page.tick(1);
      assert.equal(page.calls, 2);
      assert.equal(page.reloads, 1);
    """)


def test_hosted_defers_while_hidden_editing_or_protecting_an_alert():
    run_js("""
      const page = load();
      page.doc.hidden = true;
      await page.tick();
      page.doc.hidden = false;
      page.nodes["alerts-storage"].hidden = false;
      page.armed = true;
      await page.tick();
      page.armed = false;
      page.nodes["alerts-banner"].hidden = false;
      await page.tick();
      assert.equal(page.calls, 0);
      page.nodes["alerts-banner"].hidden = true;
      page.onRequest = () => {page.editing = true;};
      await page.doc.visible();
      assert.equal(page.calls, 1);
      assert.equal(page.reloads, 0);
      page.editing = false;
      page.onRequest = null;
      page.nodes["alerts-storage"].hidden = true;
      page.armed = true;
      await page.tick();
      assert.equal(page.reloads, 1);
    """)


def test_local_watch_remains_opt_in_and_skips_network():
    run_js("""
      const snapshot = load("file:///reports/site/index.html");
      assert(!snapshot.nodes.local.hidden && snapshot.nodes["update-help"].hidden);
      await snapshot.tick();
      assert.equal(snapshot.reloads, 0);
      assert.equal(snapshot.calls, 0);
      const watch = load("file:///reports/site/index.html?watch=1#news");
      await watch.tick(119999);
      assert.equal(watch.reloads, 0);
      watch.editing = true;
      await watch.tick(1);
      assert.equal(watch.reloads, 0);
      watch.editing = false;
      await watch.doc.visible();
      assert.equal(watch.calls, 0);
      assert.equal(watch.reloads, 1);
    """)
