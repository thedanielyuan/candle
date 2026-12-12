"""Drive the page's real ticker code with a deterministic clock and fake browser APIs."""

import json
import shutil
import subprocess
from importlib import resources

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
SCRIPT = resources.files("candle.report").joinpath("templates", "site.js").read_text(encoding="utf-8")

HARNESS = """
const assert = require("node:assert/strict");
const sockets = [], quotes = [], requests = [], timers = new Map();
const config = {stream:"wss://ticker", feeds:[["Coinbase", "stats"]], pollSeconds:30};
let now = Date.parse("2026-12-12T12:34:56Z"), id = 0, armed = false;
function advance(ms) {
  const end = now + ms;
  while (timers.size) {
    const [key, timer] = [...timers].sort((a,b) => a[1].at - b[1].at)[0];
    if (timer.at > end) break;
    timers.delete(key);
    now = timer.at;
    timer.fn();
  }
  now = end;
}
const flush = () => new Promise(resolve => setImmediate(resolve));
const price = {textContent:"saved"}, status = {classList:{toggle(key, value) {
  assert.equal(key, "is-live"); status.live = value;
}}}, source = {}, change = {appendChild(el) { if (el.className) this.delta = el; }};
const document = {
  visibilityState:"visible", documentElement:{classList:{remove(){}}},
  body:{classList:{contains:()=>true}},
  getElementById:() => ({textContent:JSON.stringify(config)}),
  querySelector:sel => sel.startsWith("#alert-button") ? armed :
    ({"[data-live-price]":price,"[data-live-status]":status,"[data-live-change]":change})[sel],
  querySelectorAll:sel => sel === "[data-live-source]" ? [source] : sel === "main > section" ? [{id:"price"}] : [],
  createElement:() => ({}), createTextNode:text => ({textContent:text}),
  addEventListener(event,fn) { this[event] = fn; },
  dispatchEvent(event) { assert.equal(event.type,"candle-quote"); quotes.push(event.detail); armed = false; }
};
const window = {
  addEventListener(event,fn) { this[event] = fn; },
  WebSocket: class {
    constructor(url) { assert.equal(url,config.stream); sockets.push(this); }
    send(message) { this.subscription = JSON.parse(message); }
    emit(message) { this.onmessage({data:JSON.stringify(message)}); }
    close() { this.closed = true; }
  },
  fetch(url) {
    assert.equal(url, "stats");
    return new Promise(resolve => requests.push(last => resolve({ok:true,json:()=>({last})})));
  }
};
function tick(trade_id, changes = {}) {
  return {type:"ticker",product_id:"BTC-USD",time:new Date(now).toISOString(),
          trade_id,price:"50000.01",open_24h:"40000",...changes};
}
async function start() {
  require("node:vm").runInNewContext(script, {
    window,document,location:{hash:""},Date:class extends Date {static now(){return now;}},
    CustomEvent:class {constructor(type,{detail}) {Object.assign(this,{type,detail});}},
    setTimeout(fn,ms) { timers.set(++id,{fn,at:now+ms}); return id; },
    clearTimeout(key) {timers.delete(key);}
  });
  await flush();
  return sockets[0];
}
"""


def run_js(body):
    code = (f"const script={json.dumps(SCRIPT)};\n" + HARNESS +
            "(async () => {" + body + "})().catch(e => {console.error(e); process.exit(1)});")
    result = subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_trade_updates_are_immediate_ordered_and_expire_by_exchange_time():
    run_js("""
      const ws = await start();
      ws.onopen();
      assert.deepEqual(ws.subscription, {type:"subscribe",product_ids:["BTC-USD"],channels:["ticker","heartbeat"]});
      ws.onmessage({data:"bad json"});
      for (const bad of [{price:"0"}, {price:"NaN"}, {product_id:"ETH-USD"}, {type:"subscriptions"},
                         {time:"junk"}, {time:new Date(now-2000).toISOString()}, {time:new Date(now+5000).toISOString()}])
        ws.emit(tick(20,bad));
      assert.equal(price.textContent,"saved");
      assert.equal(quotes.length,0);
      ws.emit(tick(10));
      assert.equal(price.textContent,"$50,000.01");
      assert.equal(status.textContent,"Live · 12:34:56 UTC");
      assert.equal(change.delta.textContent,"↗ 25.0%");
      assert.equal(source.textContent,"Coinbase");
      ws.emit(tick(11,{price:"50000.02"})); // distinct trade in the same millisecond
      ws.emit(tick(10)); ws.emit(tick(11));
      assert.equal(price.textContent,"$50,000.02");
      assert.deepEqual(quotes.map(q=>q.price),[50000.01,50000.02]);
      advance(750);
      ws.emit(tick(12,{time:"2026-12-12T12:34:56.050123Z"}));
      ws.emit(tick(13,{time:"2026-12-12T12:34:56.049Z"}));
      ws.emit(tick(13,{type:"heartbeat",last_trade_id:12}));
      advance(299);
      assert(status.live);
      advance(1);
      assert(!status.live && status.textContent === "As of 12:34:56 UTC");
      assert.equal(quotes.length,3);
      ws.emit(tick(13));
      ws.emit(tick(14,{type:"heartbeat",last_trade_id:14}));
      assert(!status.live);
      assert.equal(requests.length,0);
    """)


def test_silent_socket_reconnects_and_late_snapshots_cannot_replace_live_trades():
    run_js("""
      const ws = await start();
      ws.emit(tick(1));
      advance(4000);
      assert(ws.closed && !status.live && requests.length === 1);
      ws.onclose();
      advance(500);
      assert.equal(sockets.length,2);
      sockets[1].emit(tick(2));
      ws.emit(tick(3,{price:"12"}));
      requests[0]("23");
      await flush();
      assert(status.live && price.textContent === "$50,000.01" && quotes.length === 2);
      sockets[1].onerror();
      assert(!status.live);
      requests[1]("40001");
      await flush();
      assert(status.textContent.startsWith("Snapshot") && price.textContent === "$40,001.00");
      assert.equal(quotes.length,2);
      window.offline();
      advance(60000);
      assert.equal(sockets.length,2);
      window.online();
      assert.equal(sockets.length,3);
    """)


def test_hidden_tab_streams_only_until_a_restored_alert_fires():
    run_js("""
      document.visibilityState = "hidden";
      const starting = start();
      armed = true;  // restored later in the same inline script
      const ws = await starting;
      ws.emit(tick(1));
      assert(ws.closed && quotes.length === 1);
      advance(60000);
      assert.equal(sockets.length,1);
      document.visibilityState = "visible";
      document.visibilitychange();
      assert.equal(sockets.length,2);
      document.visibilityState = "hidden";
      document.visibilitychange();
      assert(sockets[1].closed);
      assert.equal(requests.length,0);
    """)


def test_no_socket_uses_labeled_snapshots_without_alerts():
    run_js("""
      delete window.WebSocket;
      await start();
      requests[0]("40000");
      await flush();
      assert(!status.live && status.textContent.startsWith("Snapshot"));
      assert.equal(quotes.length,0);
      advance(30000);
      assert.equal(requests.length,2);
    """)
