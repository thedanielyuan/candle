// Exercise the shipped quote code against the public exchanges. Node 22+.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { setTimeout as delay } from "node:timers/promises";

const seconds = Number(process.argv[2] ?? 60);
const simulate = process.argv[3] === "--failover";
if (!Number.isInteger(seconds) || seconds < 30 || process.argv.length > (simulate ? 4 : 3)) {
  throw new Error("Usage: node scripts/verify_stream.mjs [seconds >= 30] [--failover]");
}
const root = new URL("../", import.meta.url);
const config = JSON.parse(execFileSync(process.env.PYTHON || "python3", ["-c", `
import json, sys
sys.path.insert(0, "src")
from candle.report.site import PRICE_STREAM, PRICE_STANDBYS, PRICE_FEEDS, POLL_SECONDS
print(json.dumps(dict(stream=PRICE_STREAM, standbys=PRICE_STANDBYS, feeds=PRICE_FEEDS, pollSeconds=POLL_SECONDS)))
`], {cwd: root, encoding: "utf8"}));
const script = readFileSync(new URL("src/candle/report/templates/site.js", root), "utf8");
const raw = {Coinbase: [], Kraken: [], Bitstamp: []}, quotes = [], errors = [];
let primary, cut, restored, liveSince, liveMs = 0, snapshots = 0;
let lastMatchId, idJumps = 0, blockedMatches = 0;
function monitor(url) {
  const ws = new WebSocket(url);
  const coinbase = url === config.stream;
  if (coinbase) primary = ws;
  ws.addEventListener("error", event => errors.push(event.message));
  ws.addEventListener("message", event => {
    const msg = JSON.parse(event.data);
    if (coinbase && msg.type === "match") {
      if (lastMatchId && msg.trade_id !== lastMatchId + 1) idJumps++;
      lastMatchId = msg.trade_id;
      raw.Coinbase.push(Date.now());
      if (cut && !restored) blockedMatches++;
    }
    if (!coinbase && msg.channel === "trade" && msg.type === "update") {
      for (const trade of msg.data) raw.Kraken.push(Date.now());
    }
    if (url === config.standbys.Bitstamp && msg.event === "trade") raw.Bitstamp.push(Date.now());
    if (coinbase && cut && !restored) event.stopImmediatePropagation();
  });
  return ws;
}

// Site navigation and charts don't need a browser for this check. Run the
// unmodified quote code with real WebSockets, timers, fetch, and a minimal DOM.
const status = {classList: {toggle(_, live) {
  if (live && !liveSince) liveSince = Date.now();
  if (!live && liveSince) { liveMs += Date.now() - liveSince; liveSince = null; }
  if (status.textContent.startsWith("Snapshot")) snapshots++;
}}};
const elements = {"[data-live-price]": {}, "[data-live-status]": status, "[data-live-change]": {appendChild() {}}};
const document = {
  visibilityState: "visible", documentElement: {classList: {remove() {}}}, body: {classList: {contains: () => true}},
  getElementById: () => ({textContent: JSON.stringify(config)}),
  querySelector: selector => elements[selector],
  querySelectorAll: selector => selector === "main > section" ? [{id: "price"}] : [],
  createElement: () => ({}), createTextNode: () => ({}), addEventListener() {},
  dispatchEvent({type, detail}) {
    if (type === "candle-quote") quotes.push({at: Date.now(), ...detail});
  }
};
const window = {WebSocket: monitor, AbortController, fetch, addEventListener(key, fn) {this[key] = fn;}};
const started = Date.now();
runInNewContext(script, {document, window, location: {hash: ""}, setTimeout, clearTimeout, AbortController, CustomEvent});
if (simulate) {
  await delay(seconds * 1000 / 3);
  cut = Date.now();
  primary.close();
  await delay(seconds * 1000 / 3);
  restored = Date.now();
}
await delay(Math.max(0, started + seconds * 1000 - Date.now()));
const end = Date.now();
window.pagehide();

function gaps(times) {
  const intervals = times.slice(1).map((t, i) => t - times[i]);
  return {trades: times.length, maxGapMs: intervals.length ? intervals.reduce((max, gap) => Math.max(max, gap), 0) : null,
          gapsOver1s: intervals.filter(gap => gap > 1000).length};
}
const ages = quotes.map(q => q.at - q.time).sort((a, b) => a - b);
const after = (from, to, primary) => {
  const hit = quotes.find(q => q.at >= from && q.at < to && (q.name === "Coinbase") === primary);
  return hit ? hit.at - from : null;
};
const result = {
  started: new Date(started).toISOString(), seconds, errors, snapshots, coinbaseIdJumps: idJumps,
  received: Object.fromEntries(Object.entries(raw).map(([name, times]) => [name, gaps(times)])),
  displayed: {...gaps(quotes.map(q => q.at)),
              byVenue: Object.fromEntries(Object.keys(raw).map(name => [name, quotes.filter(q => q.name === name).length])),
              withTakerVolume: quotes.filter(q => q.takerSide && q.size > 0).length,
              firstMs: quotes.length ? quotes[0].at - started : null,
              p95AgeMs: ages[Math.ceil(ages.length * .95) - 1] ?? null,
              livePercent: +(100 * liveMs / (end - started)).toFixed(2)}
};
if (simulate) result.outage = {durationMs: restored - cut, blockedMatches, firstStandbyMs: after(cut, restored, false),
                               firstCoinbaseAfterRestoreMs: after(restored, end, true)};
console.log(JSON.stringify(result, null, 2));
if (!quotes.length || Object.values(raw).some(rows => !rows.length) ||
    (simulate && Object.values(result.outage).includes(null))) process.exitCode = 1;
