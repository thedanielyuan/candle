/* candle public page: the active tab, fade-in, the live price and the old-forecast banner.
   Runs after report.js (local times, chart read-outs).  The page is complete without it: this only
   adds the live price, tab highlighting and motion.  The pure helpers are exported for the tests. */
(function () {
  "use strict";

  // ---- Pure helpers ----------------------------------------------------------------

  // A finite number from a number or a numeric string, else NaN.
  function num(x) {
    if (typeof x === "string") {
      if (!x.trim()) return NaN;
      x = Number(x);
    }
    return typeof x === "number" && isFinite(x) ? x : NaN;
  }

  // One provider's answer as {price, change}, or null when it holds no usable price.  change is
  // the 24-hour change as a fraction (-0.017 for -1.7%), or null when the answer lacks it.
  function parseFeed(name, json) {
    if (!json || typeof json !== "object") return null;
    var price = NaN, change = NaN;
    if (name === "Coinbase") {
      price = num(json.last);
      var open = num(json.open);
      if (open > 0) change = price / open - 1;
    } else if (name === "CoinGecko") {
      var coin = json.bitcoin;
      if (!coin || typeof coin !== "object") return null;
      price = num(coin.usd);
      change = num(coin.usd_24h_change) / 100;
    } else if (name === "Kraken") {
      // Kraken's REST open is midnight UTC, so don't derive a rolling 24h change.
      var pair = json.result && json.result.XXBTZUSD;
      if (!pair || !Array.isArray(pair.c) || !Array.isArray(json.error) || json.error.length) return null;
      price = num(pair.c[0]);
    }
    if (!(price > 0)) return null;
    return { price: price, change: isFinite(change) ? change : null };
  }

  function withTimeout(promise, ms) {
    return new Promise(function (resolve, reject) {
      var timer = setTimeout(function () { reject(new Error("timed out")); }, ms);
      Promise.resolve(promise).then(
        function (value) { clearTimeout(timer); resolve(value); },
        function (error) { clearTimeout(timer); reject(error); }
      );
    });
  }

  // Ask the feeds in order; the first usable answer wins: {name, price, change}.  Resolves to null
  // when none answers in time with a usable price.  Never rejects.
  function loadPrice(feeds, fetchFn, timeoutMs) {
    var i = 0;
    function next() {
      if (i >= feeds.length) return Promise.resolve(null);
      var feed = feeds[i++];
      var answer;
      try {
        answer = fetchFn(feed[1]);
      } catch (e) {
        return next();
      }
      return withTimeout(answer, timeoutMs)
        .then(function (res) {
          if (!res || res.ok === false || typeof res.json !== "function") return null;
          return withTimeout(res.json(), timeoutMs);
        })
        .then(
          function (json) {
            var got = parseFeed(feed[0], json);
            return got ? { name: feed[0], price: got.price, change: got.change } : next();
          },
          function () { return next(); }
        );
    }
    return next();
  }

  // "This forecast is 3 days old." once the forecast is older than staleHours, else null.
  function staleText(originIso, nowMs, staleHours) {
    var hours = (nowMs - Date.parse(originIso)) / 3600000;
    if (!(hours > staleHours)) return null;
    if (hours < 48) return "This forecast is " + Math.floor(hours) + " hours old.";
    return "This forecast is " + Math.floor(hours / 24) + " days old.";
  }

  // The old-forecast banner, judged by the visitor's clock: checked now and then every minute
  // (every(check, 60000)), so a page left open gets it too.  Returns the check, to run again at once
  // when a hidden page comes back.
  function watchStale(el, originIso, staleHours, now, every) {
    function check() {
      var msg = staleText(originIso, now(), staleHours);
      if (msg) el.textContent = msg + " Its ranges may no longer fit today's price.";
      el.hidden = !msg;
    }
    check();
    every(check, 60000);
    return check;
  }

  // Show even small moves without rounding the spot price to a whole dollar.
  var dollars = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD"});
  function formatUsd(x) {
    return dollars.format(x);
  }

  // "▲ 3.1%", "▼ 1.7%", or "0.0%" when it rounds to nothing: the arrow, not only colour, says which way.
  function formatChange(x) {
    var pct = Math.abs(x * 100).toFixed(1);
    if (pct === "0.0") return "0.0%";
    return (x > 0 ? "▲ " : "▼ ") + pct + "%";
  }

  // Which tab to light: a clicked tab (clicked >= 0) until the reader scrolls by hand; otherwise the
  // last tab once the page is at the bottom (the last sections cannot reach the top); otherwise the
  // last section whose top has passed the probe line below the sticky bar.
  function activeTab(tops, probe, atBottom, clicked) {
    if (clicked >= 0) return clicked;
    if (atBottom) return tops.length - 1;
    var active = 0;
    for (var k = 0; k < tops.length; k++) {
      if (tops[k] <= probe) active = k;
    }
    return active;
  }

  var api = { parseFeed: parseFeed, loadPrice: loadPrice, staleText: staleText, watchStale: watchStale,
              formatUsd: formatUsd,
              formatChange: formatChange, activeTab: activeTab };
  if (typeof module === "object" && module && module.exports) module.exports = api;
  if (typeof window === "undefined" || typeof document === "undefined") return;

  // ---- In the page -------------------------------------------------------------------

  var root = document.documentElement;
  root.classList.remove("no-js");
  var reduceMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  var config = {};
  try {
    config = JSON.parse(document.getElementById("site-config").textContent) || {};
  } catch (e) {
    config = {};
  }

  // Old-forecast banner, from the visitor's clock: on load, every minute, and when the page comes back.
  var staleEl = document.querySelector("[data-stale]");
  if (staleEl && config.origin) {
    var recheckStale = watchStale(staleEl, config.origin, config.staleHours || 36,
                                  function () { return Date.now(); },
                                  function (fn, ms) { setInterval(fn, ms); });
    document.addEventListener("visibilitychange", function () {
      if (document.visibilityState === "visible") recheckStale();
    });
  }

  // The dashboard displays one view at a time. Hash links work offline, survive
  // watch refreshes and keep browser back/forward navigation available.
  var dashboard = document.body.classList.contains("dashboard");
  if (dashboard) {
    var pages = Array.from(document.querySelectorAll("main > section"));
    function route(event) {
      var id = location.hash.slice(1);
      var page = pages.find(function (section) { return section.id === id; }) || pages[0];
      pages.forEach(function (section) { section.hidden = section !== page; });
      document.querySelectorAll("nav.tabs a, .foot a").forEach(function (link) {
        if (link.hash === "#" + page.id) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      });
      if (event) {
        page.tabIndex = -1;
        page.focus({preventScroll: true});
        window.scrollTo({top: 0, behavior: "instant"});
      }
    }
    route();
    window.addEventListener("hashchange", route);
  } else {
    // Active tab: the section under a probe 30% of the way down the view below the sticky bar (see
    // activeTab).  A clicked tab stays lit until the reader scrolls by hand.
    var links = Array.prototype.slice.call(document.querySelectorAll("nav.tabs a[href^='#']"));
    var sections = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
    var bar = document.querySelector(".bar");
    var clicked = -1;

    var nav = document.querySelector("nav.tabs");

    function setActive(index) {
      links.forEach(function (a, k) {
        if (k === index) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
      // On a narrow phone the tab row scrolls sideways: keep the lit tab in sight (never moves the page).
      var lit = links[index];
      if (nav && lit && nav.scrollWidth > nav.clientWidth) {
        var left = lit.offsetLeft - nav.offsetLeft, right = left + lit.offsetWidth;
        if (left < nav.scrollLeft) nav.scrollLeft = left;
        else if (right > nav.scrollLeft + nav.clientWidth) nav.scrollLeft = right - nav.clientWidth;
      }
    }

    function updateActive() {
      var top = bar ? bar.getBoundingClientRect().height : 0;
      var probe = top + (window.innerHeight - top) * 0.3;
      var tops = sections.map(function (s) { return s ? s.getBoundingClientRect().top : Infinity; });
      var bottom = window.innerHeight + window.pageYOffset >= root.scrollHeight - 2;
      setActive(activeTab(tops, probe, bottom, clicked));
    }

    var queued = false;
    function queueUpdate() {
      if (queued) return;
      queued = true;
      window.requestAnimationFrame(function () { queued = false; updateActive(); });
    }
    window.addEventListener("scroll", queueUpdate, { passive: true });
    window.addEventListener("resize", queueUpdate);
    ["wheel", "touchstart", "keydown", "mousedown"].forEach(function (type) {
      window.addEventListener(type, function () {
        if (clicked < 0) return;
        clicked = -1;
        queueUpdate();
      }, { passive: true });
    });
    links.forEach(function (a, k) {
      a.addEventListener("click", function (e) {
        var target = sections[k];
        if (!target) return;
        e.preventDefault();
        target.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
        if (window.history && history.replaceState) history.replaceState(null, "", "#" + target.id);
        clicked = k;
        setActive(k);
      });
    });
    updateActive();

    // Fade-in, once per section.  Sections stay visible unless the observer is running.
    if (!reduceMotion && "IntersectionObserver" in window) {
      try {
        var observer = new IntersectionObserver(function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting) {
              entry.target.classList.add("in");
              observer.unobserve(entry.target);
            }
          });
        }, { rootMargin: "0px 0px -12% 0px" });
        Array.prototype.forEach.call(document.querySelectorAll(".sec"), function (s) { observer.observe(s); });
        root.classList.add("js");
      } catch (e) {
        root.classList.remove("js");
      }
    }
  }

  // The spot stream is independent of the forecast and chart snapshots.
  var priceEl = document.querySelector("[data-live-price]");
  var changeEl = document.querySelector("[data-live-change]");
  var statusEl = document.querySelector("[data-live-status]");
  var sourceEls = document.querySelectorAll("[data-live-source]");
  var feeds = Array.isArray(config.feeds) ? config.feeds : [];
  var pollMs = Math.max(10, num(config.pollSeconds) || 30) * 1000;
  var timeoutMs = 6000;
  var freshMs = 1000, silenceMs = 4000;
  const standbys = config.standbys || {};
  const streams = [
    {name: "Coinbase", url: config.stream, receive: coinbase, subscribe: [
      {type: "subscribe", product_ids: ["BTC-USD"], channels: ["matches", "ticker", "heartbeat"]}
    ]},
    {name: "Kraken", url: standbys.Kraken, receive: kraken, subscribe: ["trade", "ticker"].map(channel =>
      ({method: "subscribe", params: {channel, symbol: ["BTC/USD"], snapshot: channel === "ticker"}}))},
    {name: "Bitstamp", url: standbys.Bitstamp, receive: bitstamp, subscribe: [
      {event: "bts:subscribe", data: {channel: "live_trades_btcusd"}}
    ]}
  ].filter(feed => feed.url).map(feed => ({...feed, retryMs: 500, lastId: 0, lastMicros: 0}));
  let selected = null, latest = null, expiryTimer, backupTimer, nextBackupAt = 0;
  let paused = false, offline = false;

  function wanted() {
    return !paused && !offline && (document.visibilityState !== "hidden" ||
      document.querySelector('#alert-button[aria-pressed="true"]'));
  }

  function browserFetch(url) {
    var options = { cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer" };
    if (window.AbortController) {
      var ctl = new AbortController();
      setTimeout(function () { ctl.abort(); }, timeoutMs);
      options.signal = ctl.signal;
    }
    return window.fetch(url, options);
  }

  function showPrice(got) {
    var price = formatUsd(got.price);
    if (priceEl.textContent !== price) priceEl.textContent = price;
    Array.prototype.forEach.call(sourceEls, function (el) {
      if (el.textContent !== got.name) el.textContent = got.name;
    });
    if (got.change !== null) {
      var text = formatChange(got.change);
      if (dashboard) text = text.replace("▲", "↗").replace("▼", "↘");
      if (!changeEl.hidden && changeEl.firstChild && changeEl.firstChild.textContent === text) return;
      var delta = document.createElement("span");
      delta.className = "delta" + (text === "0.0%" ? "" : got.change > 0 ? " is-up" : " is-down");
      delta.textContent = text;
      changeEl.textContent = "";
      changeEl.appendChild(delta);
      changeEl.appendChild(document.createTextNode(dashboard ? " 24h" : " in 24 hours"));
      changeEl.hidden = false;
    } else {
      changeEl.hidden = true;
    }
  }

  // An offline tab can keep the same retired trade or REST snapshot across
  // midnight. Date that label without polling or touching the price stream.
  let quietQuote, midnightTimer;
  const quoteDay = new Intl.DateTimeFormat("en-GB", {timeZone:"UTC", day:"numeric", month:"short"});
  function refreshQuoteDate() {
    if (quietQuote) status(quietQuote.label, quietQuote.time, false);
  }

  function status(label, time, live) {
    clearTimeout(midnightTimer);
    quietQuote = live ? null : {label, time};
    const stamp = new Date(time);
    let day = "";
    if (!live) {
      const remaining = Math.floor(time / 86400000) * 86400000 + 86400000 - Date.now();
      if (remaining <= 0) day = quoteDay.format(stamp) + ", ";
      else if (!paused && document.visibilityState !== "hidden") {
        midnightTimer = setTimeout(refreshQuoteDate, remaining);
      }
    }
    const text = label + " " + day + stamp.toISOString().slice(11, 19) + " UTC";
    if (statusEl.textContent !== text) statusEl.textContent = text;
    statusEl.classList.toggle("is-live", live);
  }

  // REST feeds can be cached and lack a trade timestamp. Never label one live,
  // fire an alert from it, or let a late response replace a streaming price.
  function backup() {
    if (!wanted() || backupTimer || selected || !window.fetch || !feeds.length) return;
    // Intermittent live trades cancel outstanding snapshots. Keep the same
    // request budget across those interruptions and across socket failures.
    const wait = nextBackupAt - Date.now();
    const timer = backupTimer = setTimeout(function () {
      backupTimer = null;
      backup();
    }, wait > 0 ? wait : pollMs);
    if (wait > 0) return;
    nextBackupAt = Date.now() + pollMs;
    loadPrice(feeds, url => timer === backupTimer ? browserFetch(url) : null, timeoutMs).then(function (got) {
      if (!got || timer !== backupTimer || !wanted()) return;
      showPrice(got);
      const fetched = Date.now();
      status("Snapshot ·", fetched, false);
      statusEl.title = got.name + " snapshot fetched " + new Date(fetched).toISOString() + ". Trade time unknown.";
    });
  }

  function stopBackup() {
    clearTimeout(backupTimer);
    backupTimer = null;
  }

  function fresh(time) {
    const age = Date.now() - time;
    return age >= 0 && age < freshMs;
  }

  // Prefer a single venue while its price is fresh. A new primary trade
  // takes over immediately, but no switch can move exchange time backwards.
  function publish() {
    if (!wanted()) return;
    for (const feed of streams) {
      const quote = feed.pending;
      if (quote && fresh(quote.time) && (!latest || quote.micros >= latest.micros)) {
        feed.pending = null;  // A quote can be displayed and dispatched only once.
        clearTimeout(expiryTimer);
        stopBackup();
        selected = feed;
        latest = quote;
        showPrice(quote);
        status("Live ·", quote.time, true);
        statusEl.title = feed.name + " BTC/USD · " + new Date(quote.time).toISOString();
        expiryTimer = setTimeout(retire, quote.time + freshMs - Date.now());
        document.dispatchEvent(new CustomEvent("candle-quote", {detail: quote}));
        if (!wanted()) sync();  // A one-shot alert just disarmed in a hidden tab.
        return;
      }
      if (feed === selected && fresh(latest.time)) break;
    }
  }

  function retire() {
    clearTimeout(expiryTimer);
    status("As of", latest.time, false);
    selected = null;
    publish();  // A newer trade may already be waiting on another socket.
    if (!selected && wanted()) expiryTimer = setTimeout(backup, silenceMs - freshMs);
  }

  function disconnect(feed) {
    clearTimeout(feed.retry);
    clearTimeout(feed.watchdog);
    clearTimeout(feed.ping);
    feed.retry = null;
    const old = feed.socket;
    feed.socket = null;
    feed.pending = null;
    feed.open = null;
    feed.seenId = null;
    if (old) old.close();
    if (selected === feed) retire();
  }

  function failed(feed) {
    disconnect(feed);
    if (!wanted()) return;
    if (!streams.some(other => other.socket)) backup();
    feed.retryAt = Date.now() + feed.retryMs;
    feed.retry = setTimeout(() => connect(feed), feed.retryMs);
    feed.retryMs = Math.min(15000, feed.retryMs * 2);
  }

  function watch(feed) {
    clearTimeout(feed.watchdog);
    // Coinbase and Kraken push heartbeats. Bitstamp expects a client ping
    // on an idle connection. Allow one watchdog interval for the answer.
    const pingMs = feed.receive === bitstamp && feed.subscribed ? 10000 : 0;
    if (pingMs) {
      clearTimeout(feed.ping);
      feed.ping = setTimeout(function () {
        try { feed.socket.send(JSON.stringify({event: "bts:heartbeat"})); }
        catch (_) { failed(feed); }
      }, pingMs);
    }
    feed.deadline = Date.now() + pingMs + silenceMs;
    feed.watchdog = setTimeout(function () {
      // A successfully opened but silent connection has already spent at
      // least four seconds waiting. Reserve long backoff for failed handshakes.
      if (feed.socket.readyState === 1) feed.retryMs = 500;
      failed(feed);
    }, pingMs + silenceMs);
  }

  // Both ISO feeds publish microseconds, which Date.parse alone truncates.
  function microsUtc(stamp) {
    const parts = /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,6}))?Z$/.exec(stamp);
    return parts ? Date.parse(parts[1] + "Z") * 1000 + Number((parts[2] || "").padEnd(6, "0")) : NaN;
  }

  // Trade IDs are strictly ordered within one venue. Keep these boundaries
  // across retries, even if the next socket replays a recent trade.
  function trade(feed, id, micros, rawPrice, rawSize, side) {
    const price = num(rawPrice), time = Math.floor(micros / 1000);
    if (!(price > 0) || !Number.isSafeInteger(id) || !Number.isSafeInteger(micros) ||
        !fresh(time) || id <= feed.lastId || micros < feed.lastMicros) return;
    feed.lastId = feed.seenId = id;
    feed.lastMicros = micros;
    feed.retryMs = 500;
    watch(feed);
    const change = feed.open > 0 ? price / feed.open - 1 : null;
    const size = num(rawSize);
    feed.pending = {id, time, micros, name: feed.name, price, change: Number.isFinite(change) ? change : null,
                    size: size > 0 ? size : null, takerSide: side === "buy" || side === "sell" ? side : null};
    publish();
  }

  function coinbase(feed, msg) {
    if (msg.type === "error") return failed(feed);
    if (msg.product_id !== "BTC-USD") return;
    // Ticker updates can batch trades and include an initial snapshot.
    // Only individual matches may update the live price or fire an alert.
    if (msg.type === "ticker") {
      feed.open = num(msg.open_24h);
    } else if (msg.type === "last_match" && !feed.seenId && Number.isSafeInteger(msg.trade_id)) {
      feed.seenId = msg.trade_id;
    } else if (msg.type === "match" && typeof msg.time === "string") {
      // Coinbase match.side identifies the resting maker.
      const taker = msg.side === "sell" ? "buy" : msg.side === "buy" ? "sell" : null;
      trade(feed, msg.trade_id, microsUtc(msg.time), msg.price, msg.size, taker);
    } else if (msg.type === "heartbeat" && Number.isSafeInteger(msg.last_trade_id) &&
               typeof msg.time === "string" && fresh(Date.parse(msg.time))) {
      if (!feed.seenId) feed.seenId = msg.last_trade_id;
      if (msg.last_trade_id === feed.seenId) watch(feed);
      // A heartbeat ahead of our match stream signals a missed trade.
      // Retire the price and let the watchdog reconnect if it never catches up.
      if (selected === feed && msg.last_trade_id > feed.seenId) retire();
    }
  }

  function kraken(feed, msg) {
    if (msg.success === false) return failed(feed);
    if (msg.channel === "heartbeat") return watch(feed);
    if (!Array.isArray(msg.data)) return;
    for (const row of msg.data) {
      if (!row || row.symbol !== "BTC/USD") continue;
      if (msg.channel === "ticker") {
        feed.open = num(row.last) - num(row.change);
      } else if (msg.channel === "trade" && msg.type === "update" && typeof row.timestamp === "string") {
        trade(feed, row.trade_id, microsUtc(row.timestamp), row.price, row.qty, row.side);
        if (!feed.socket) break;  // A hidden alert fired within a batch.
      }
    }
  }

  function bitstamp(feed, msg) {
    if (msg.event === "bts:error" || msg.event === "bts:request_reconnect") return failed(feed);
    if (msg.event === "bts:heartbeat" && msg.data && msg.data.status === "success") return watch(feed);
    if (msg.channel !== "live_trades_btcusd") return;
    if (msg.event === "bts:subscription_succeeded") {
      feed.subscribed = true;
      watch(feed);
    } else if (msg.event === "trade" && msg.data) {
      // Bitstamp's trade type does not explicitly identify the taker.
      trade(feed, msg.data.id, num(msg.data.microtimestamp), msg.data.price, msg.data.amount, null);
    }
  }

  function connect(feed) {
    feed.retry = null;
    if (!wanted() || feed.socket) return;
    let ws;
    try { ws = new window.WebSocket(feed.url); } catch (_) { return failed(feed); }
    feed.socket = ws;
    feed.subscribed = false;
    watch(feed);
    ws.onopen = function () {
      if (feed.socket !== ws) return;
      try { for (const request of feed.subscribe) ws.send(JSON.stringify(request)); }
      catch (_) { failed(feed); }
    };
    ws.onmessage = function (event) {
      if (feed.socket !== ws || !wanted()) return;
      let msg;
      try { msg = JSON.parse(event.data); } catch (_) { return; }
      if (msg) feed.receive(feed, msg);
    };
    ws.onerror = ws.onclose = function () { if (feed.socket === ws) failed(feed); };
  }

  function sync() {
    refreshQuoteDate();
    if (!wanted()) {
      streams.forEach(disconnect);
      clearTimeout(expiryTimer);
      expiryTimer = null;
      stopBackup();
      return;
    }
    if (!window.WebSocket || !streams.length) return backup();
    // On wake, timers may not have run for minutes. Expire first, then replace
    // any stalled socket without waiting for its suspended timer to fire.
    if (selected && !fresh(latest.time)) retire();
    for (const feed of streams) {
      if ((feed.socket && Date.now() >= feed.deadline) || (feed.retry && Date.now() >= feed.retryAt)) disconnect(feed);
      if (!feed.socket && !feed.retry) connect(feed);
    }
    if (!selected && !expiryTimer) expiryTimer = setTimeout(backup, silenceMs);
  }

  if (priceEl && changeEl && statusEl) {
    document.addEventListener("visibilitychange", sync);
    document.addEventListener("resume", sync);
    window.addEventListener("focus", sync);
    window.addEventListener("offline", function () { offline = true; sync(); });
    window.addEventListener("online", function () { offline = false; sync(); });
    window.addEventListener("pagehide", function () { paused = true; sync(); });
    window.addEventListener("pageshow", function (event) { if (event.persisted) { paused = false; sync(); } });
    // Allow the alert script to restore the armed state before checking a hidden tab.
    Promise.resolve().then(sync);
  }
})();
