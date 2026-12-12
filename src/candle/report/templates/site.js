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
    } else if (name === "Binance") {
      price = num(json.lastPrice);
      change = num(json.priceChangePercent) / 100;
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
  var socket = null, retryTimer, silenceTimer, expiryTimer, backupTimer;
  var retryMs = 500, latest = null, streaming = false, paused = false;

  function wanted() {
    return !paused && (document.visibilityState !== "hidden" ||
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

  function status(label, time, live) {
    var text = label + " " + new Date(time).toISOString().slice(11, 19) + " UTC";
    if (statusEl.textContent !== text) statusEl.textContent = text;
    statusEl.classList.toggle("is-live", live);
  }

  // REST feeds can be cached and lack a trade timestamp. Never label one live,
  // fire an alert from it, or let a late response replace a streaming price.
  function backup() {
    if (!wanted() || backupTimer || streaming || !window.fetch || !feeds.length) return;
    var timer = backupTimer = setTimeout(function () {
      backupTimer = null;
      backup();
    }, pollMs);
    loadPrice(feeds, browserFetch, timeoutMs).then(function (got) {
      if (!got || timer !== backupTimer || !wanted()) return;
      showPrice(got);
      var fetched = Date.now();
      status("Snapshot ·", fetched, false);
      statusEl.title = got.name + " snapshot fetched " + new Date(fetched).toISOString() + ". Trade time unknown.";
    });
  }

  function stopBackup() {
    clearTimeout(backupTimer);
    backupTimer = null;
  }

  function expire() {
    if (streaming) status("As of", latest.time, false);
  }

  function disconnect() {
    clearTimeout(retryTimer);
    clearTimeout(silenceTimer);
    clearTimeout(expiryTimer);
    expire();
    streaming = false;
    var old = socket;
    socket = null;
    if (old) old.close();
  }

  function failed() {
    disconnect();
    if (!wanted()) return;
    backup();
    retryTimer = setTimeout(connect, retryMs);
    retryMs = Math.min(15000, retryMs * 2);
  }

  function watchConnection() {
    clearTimeout(silenceTimer);
    silenceTimer = setTimeout(failed, silenceMs);
  }

  function receive(event) {
    var msg;
    try { msg = JSON.parse(event.data); } catch (_) { return; }
    if (!msg) return;
    if (msg.type === "error") return failed();
    if (msg.product_id !== "BTC-USD" || typeof msg.time !== "string") return;
    var time = Date.parse(msg.time), age = Date.now() - time;
    if (!isFinite(time) || age >= freshMs || age < -freshMs) return;
    if (msg.type === "heartbeat") {
      // The market can go quiet. A matching heartbeat keeps the socket open,
      // but only an actual new trade can refresh the badge or trigger an alert.
      if (streaming && msg.last_trade_id === latest.id) watchConnection();
      if (streaming && msg.last_trade_id > latest.id) expire();
      return;
    }
    if (msg.type !== "ticker" || !Number.isSafeInteger(msg.trade_id) || msg.trade_id <= 0) return;
    if (latest && (msg.trade_id <= latest.id || time < latest.time)) return;
    var quote = parseFeed("Coinbase", {last: msg.price, open: msg.open_24h});
    if (!quote) return;

    watchConnection();
    stopBackup();
    retryMs = 500;
    streaming = true;
    latest = {id: msg.trade_id, time: time, name: "Coinbase", price: quote.price, change: quote.change};
    showPrice(latest);
    status("Live ·", time, true);
    statusEl.title = "Coinbase BTC/USD · " + new Date(time).toISOString();
    clearTimeout(expiryTimer);
    expiryTimer = setTimeout(expire, freshMs - Math.max(0, age));
    document.dispatchEvent(new CustomEvent("candle-quote", {detail: latest}));
    if (!wanted()) disconnect();  // A one-shot alert just disarmed in a hidden tab.
  }

  function connect() {
    if (!wanted() || socket) return;
    if (!window.WebSocket || !config.stream) return backup();
    var ws;
    try { ws = new window.WebSocket(config.stream); } catch (_) { return failed(); }
    socket = ws;
    watchConnection();
    ws.onopen = function () {
      if (socket !== ws) return;
      ws.send(JSON.stringify({type: "subscribe", product_ids: ["BTC-USD"], channels: ["ticker", "heartbeat"]}));
    };
    ws.onmessage = function (event) { if (socket === ws) receive(event); };
    ws.onerror = ws.onclose = function () { if (socket === ws) failed(); };
  }

  function sync() {
    if (!wanted()) {
      disconnect();
      stopBackup();
    } else if (!socket) {
      clearTimeout(retryTimer);
      connect();
    } else if (streaming && Date.now() - latest.time >= freshMs) {
      expire();  // Timers may have been suspended in the background.
    }
  }

  if (priceEl && changeEl && statusEl) {
    document.addEventListener("visibilitychange", sync);
    window.addEventListener("offline", function () { paused = true; sync(); });
    window.addEventListener("online", function () { paused = false; sync(); });
    window.addEventListener("pagehide", function () { paused = true; sync(); });
    window.addEventListener("pageshow", function (event) { if (event.persisted) { paused = false; sync(); } });
    // Allow the alert script to restore the armed state before checking a hidden tab.
    Promise.resolve().then(sync);
  }
})();
