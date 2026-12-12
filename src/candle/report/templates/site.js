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

  // Whole dollars with thousands separators, as the page prints them: "$46,962".
  function formatUsd(x) {
    return "$" + String(Math.round(x)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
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

  // Keep polling hidden pages only while the visitor has opted into a price alert.
  var priceEl = document.querySelector("[data-live-price]");
  var changeEl = document.querySelector("[data-live-change]");
  var statusEl = document.querySelector("[data-live-status]");
  var sourceEls = document.querySelectorAll("[data-live-source]");
  var feeds = Array.isArray(config.feeds) ? config.feeds : [];
  var pollMs = Math.max(10, num(config.pollSeconds) || 30) * 1000;
  var timeoutMs = 6000;
  var lastLive = 0, lastTry = 0, busy = false;

  function browserFetch(url) {
    var options = { cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer" };
    if (window.AbortController) {
      var ctl = new AbortController();
      setTimeout(function () { ctl.abort(); }, timeoutMs);
      options.signal = ctl.signal;
    }
    return window.fetch(url, options);
  }

  function showLive(got) {
    priceEl.textContent = formatUsd(got.price);
    if (got.change !== null) {
      var text = formatChange(got.change);
      var delta = document.createElement("span");
      delta.className = "delta" + (text.charAt(0) === "▲" ? " is-up" : text.charAt(0) === "▼" ? " is-down" : "");
      delta.textContent = dashboard ? text.replace("▲", "↗").replace("▼", "↘") : text;
      changeEl.textContent = "";
      changeEl.appendChild(delta);
      changeEl.appendChild(document.createTextNode(dashboard ? " 24h" : " in 24 hours"));
      changeEl.hidden = false;
    } else {
      changeEl.hidden = true;
    }
    statusEl.textContent = "Live";
    statusEl.classList.add("is-live");
    Array.prototype.forEach.call(sourceEls, function (el) { el.textContent = got.name; });
    lastLive = Date.now();
    document.dispatchEvent(new CustomEvent("candle-quote", {detail: got}));
  }

  function showNotLive() {
    // Keep the last live price, but stop calling it live once it is two polls old.
    if (!lastLive || Date.now() - lastLive < 2 * pollMs) return;
    statusEl.classList.remove("is-live");
    statusEl.textContent = "Last quote " + new Date(lastLive).toISOString().slice(0, 16).replace("T", " ") + " UTC";
  }

  function poll() {
    var armed = document.querySelector('#alert-button[aria-pressed="true"]');
    if (busy || (document.visibilityState === "hidden" && !armed) || !window.fetch || !feeds.length) return;
    busy = true;
    lastTry = Date.now();
    loadPrice(feeds, browserFetch, timeoutMs).then(function (got) {
      busy = false;
      if (got) showLive(got);
      else showNotLive();
    });
  }

  if (priceEl && changeEl && statusEl) {
    poll();
    setInterval(poll, pollMs);
    document.addEventListener("visibilitychange", function () {
      if (document.visibilityState === "visible" && Date.now() - lastTry > pollMs / 2) poll();
    });
  }
})();
