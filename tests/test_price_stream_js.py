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
    constructor(url) { this.url = url; this.sent = []; sockets.push(this); }
    send(message) { this.sent.push(JSON.parse(message)); }
    emit(message) { this.onmessage({data:JSON.stringify(message)}); }
    close() { this.closed = true; }
  },
  fetch(url) {
    assert.equal(url, "stats");
    return new Promise(resolve => requests.push(last => resolve({ok:true,json:()=>({last})})));
  }
};
function tick(trade_id, changes = {}) {
  return {type:"match",product_id:"BTC-USD",time:new Date(now).toISOString(),
          trade_id,price:"50000.01",open_24h:"40000",...changes};
}
function kraken(trade_id, changes = {}) {
  return {symbol:"BTC/USD", timestamp:new Date(now).toISOString(), price:50010, trade_id, ...changes};
}
const batch = (...data) => ({channel:"trade",type:"update",data});
function bitstamp(id, changes = {}) {
  return {event:"trade",channel:"live_trades_btcusd",data:{id,microtimestamp:String(now*1000),price:50020,...changes}};
}
async function allStreams() {
  config.standbys = {Kraken:"wss://kraken", Bitstamp:"wss://bitstamp"};
  await start();
  sockets.forEach(ws => ws.onopen());
  return sockets;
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
      assert.equal(ws.url,config.stream);
      assert.deepEqual(ws.sent, [{type:"subscribe",product_ids:["BTC-USD"],channels:["matches","ticker","heartbeat"]}]);
      ws.onmessage({data:"bad json"});
      for (const bad of [{price:"0"}, {price:"NaN"}, {product_id:"ETH-USD"}, {type:"subscriptions"},
                         {time:"junk"}, {time:new Date(now-2000).toISOString()}, {time:new Date(now+5000).toISOString()}])
        ws.emit(tick(20,bad));
      ws.emit(tick(10,{type:"last_match"}));
      ws.emit(tick(10,{type:"ticker"}));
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
      ws.emit(tick(13,{time:"2026-12-12T12:34:56.050122Z"}));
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
      assert(!status.live && requests.length === 1);
      advance(29499);
      assert.equal(requests.length,1);
      advance(1);
      assert.equal(requests.length,2);
      requests[1]("40001");
      await flush();
      assert(status.textContent.startsWith("Snapshot") && price.textContent === "$40,001.00");
      assert.equal(quotes.length,2);
      const count = sockets.length;
      window.offline();
      advance(60000);
      assert.equal(sockets.length,count);
      window.online();
      assert.equal(sockets.length,count+1);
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


def test_warm_standbys_take_over_on_expiry_or_close_and_never_move_time_backwards():
    run_js("""
      const [cb, kr, bs] = await allStreams();
      assert.deepEqual(sockets.map(s=>s.url), [config.stream, config.standbys.Kraken, config.standbys.Bitstamp]);
      assert.deepEqual(kr.sent, [
        {method:"subscribe",params:{channel:"trade",symbol:["BTC/USD"],snapshot:false}},
        {method:"subscribe",params:{channel:"ticker",symbol:["BTC/USD"],snapshot:true}}
      ]);
      assert.deepEqual(bs.sent,[{event:"bts:subscribe",data:{channel:"live_trades_btcusd"}}]);
      cb.emit(tick(100));
      advance(700);
      kr.emit({channel:"ticker", type:"snapshot", data:[{symbol:"BTC/USD",last:50000,change:1000}]});
      kr.emit(batch(kraken(1)));
      advance(100);
      bs.emit(bitstamp(20));
      advance(199);
      assert.equal(quotes.length,1);
      assert.equal(source.textContent,"Coinbase");
      advance(1);
      assert.equal(source.textContent,"Kraken");
      assert.equal(price.textContent,"$50,010.00");
      assert.equal(change.delta.textContent,"↗ 2.1%");
      assert(status.live && status.title.includes("Kraken"));
      kr.onerror(); kr.onclose();
      assert(status.live && change.hidden && source.textContent === "Bitstamp");
      assert.equal(price.textContent,"$50,020.00");
      cb.emit(tick(101,{time:new Date(now-201).toISOString()})); // behind Bitstamp
      assert.equal(source.textContent,"Bitstamp");
      cb.emit(tick(102));
      assert.equal(source.textContent,"Coinbase");
      advance(500);
      assert.equal(sockets.length,4);
      assert.equal(sockets[3].url,config.standbys.Kraken);
      sockets[3].emit(batch(kraken(1))); // replay after reconnect
      kr.emit(batch(kraken(2))); // stale socket
      cb.onclose();
      assert(!status.live && requests.length === 0);
      sockets[3].emit(batch(kraken(2)));
      assert.deepEqual(quotes.map(q=>q.id),[100,1,20,102,2]);
      assert.deepEqual(quotes.map(q=>q.name),["Coinbase","Kraken","Bitstamp","Coinbase","Kraken"]);
    """)


def test_only_genuine_fresh_btcusd_trades_count_and_every_selected_batch_trade_is_emitted():
    run_js("""
      const [cb, kr, bs] = await allStreams();
      kr.emit({channel:"trade",type:"snapshot",data:[kraken(1)]});
      kr.emit(batch(null, kraken(1,{symbol:"BTC/USDT"}), kraken(1,{price:-10}),
                    kraken(1,{timestamp:new Date(now-1000).toISOString()}), kraken("2")));
      bs.emit({...bitstamp(1),channel:"live_trades_btcusdt"});
      bs.emit({...bitstamp(1),event:"bts:subscription_succeeded"});
      bs.emit(bitstamp(1,{microtimestamp:String((now + 1)*1000)}));
      bs.emit(bitstamp(1,{microtimestamp:""}));
      bs.emit(bitstamp(1,{price:0}));
      bs.emit(bitstamp(-1));
      assert.equal(quotes.length,0);
      bs.emit(bitstamp(1));
      cb.emit(tick(50)); // higher priority at the same timestamp
      cb.onclose();
      assert(!status.live); // no repeated Bitstamp event
      kr.emit(batch(kraken(2), kraken(3,{price:12345}), kraken(3), kraken(4), kraken(1)));
      assert.deepEqual(quotes.map(q=>q.price), [50020,50000.01,50010,12345,50010]);
      assert.equal(source.textContent,"Kraken");
      advance(1000);
      assert(!status.live);
    """)


def test_selected_trade_size_and_taker_side_use_each_exchanges_conventions():
    run_js("""
      const [cb, kr, bs] = await allStreams();
      cb.emit(tick(1,{side:"sell",size:"0.123"}));
      cb.emit(tick(2,{side:"buy",size:"0.02"}));
      cb.emit(tick(3,{side:"unknown",size:"-1"}));
      cb.onerror();
      kr.emit(batch(kraken(1,{side:"buy",qty:0.3}),kraken(2,{side:"sell",qty:0.4})));
      kr.onerror();
      bs.emit(bitstamp(1,{type:0,amount:0.05}));
      assert.deepEqual(quotes.map(q=>[q.takerSide,q.size]),
        [["buy",0.123],["sell",0.02],[null,null],["buy",0.3],["sell",0.4],[null,0.05]]);
    """)


def test_heartbeats_do_not_refresh_a_price_or_keep_a_missing_match_stream_alive():
    run_js("""
      const [cb, kr, bs] = await allStreams();
      bs.emit({event:"bts:subscription_succeeded",channel:"live_trades_btcusd"});
      cb.emit(tick(1));
      for (let second=1; second<=10; second++) {
        advance(1000);
        kr.emit({channel:"heartbeat"});
        cb.emit(tick(2,{type:"heartbeat",last_trade_id:1}));
      }
      assert(sockets.length === 3 && requests.length === 1);
      assert(!status.live && quotes.length === 1);
      assert.deepEqual(bs.sent.at(-1), {event:"bts:heartbeat"});
      bs.emit({event:"bts:heartbeat",data:{status:"success"}});
      cb.emit(tick(2));
      advance(10);
      bs.emit(bitstamp(3));
      cb.emit(tick(4,{type:"heartbeat",last_trade_id:4}));
      assert(status.live && source.textContent === "Bitstamp");
      for (let second=1; second<=4; second++) {
        advance(1000);
        kr.emit({channel:"heartbeat"});
        cb.emit(tick(4,{type:"heartbeat",last_trade_id:4}));
      }
      assert(cb.closed && !kr.closed && !bs.closed);
      bs.emit({event:"bts:request_reconnect"});
      assert(bs.closed && !kr.closed);
      kr.emit({method:"subscribe",success:false});
      assert(kr.closed);
      advance(500);
      assert.equal(sockets.length,6);
    """)


def test_resume_replaces_stalled_sockets_and_pagehide_prevents_online_restart():
    run_js("""
      const [cb, kr, bs] = await allStreams();
      cb.emit(tick(1));
      now += 60000; // device sleep without timers
      window.focus();
      document.resume();
      assert(!status.live && cb.closed && kr.closed && bs.closed);
      assert.equal(sockets.length,6);
      cb.emit(tick(99));
      sockets[3].emit(tick(2));
      assert.equal(quotes.length,2);
      window.pagehide();
      window.offline();
      window.online();
      advance(60000);
      assert(sockets.every(ws=>ws.closed) && sockets.length === 6 && !status.live);
      window.pageshow({persisted:true});
      assert.equal(sockets.length,9);
      armed = true;
      document.visibilityState = "hidden";
      document.visibilitychange();
      sockets[7].emit(batch(kraken(1),kraken(2)));
      assert(sockets.every(ws=>ws.closed) && quotes.length === 3 && !status.live);
      assert.equal(timers.size,0);
    """)
