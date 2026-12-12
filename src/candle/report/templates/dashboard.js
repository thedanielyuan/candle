/* The two charts share scales, a gap-aware price line and keyboard/touch readouts.
   All chart data is from the hourly snapshot, independent of the spot ticker. */
(function () {
  "use strict";
  const byId = id => document.getElementById(id);
  const series = JSON.parse(byId("price-series").textContent);
  const projection = JSON.parse(byId("projection").textContent);
  const origin = Date.parse(JSON.parse(byId("site-config").textContent).origin) / 1000;
  const day = 86400;
  const spacing = {"24H":3600, "7D":3600, "30D":3600, "1Y":day, "All":7*day};
  const money = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD", maximumFractionDigits:0});
  const detailed = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD"});
  const estimate = price => money.format(Math.round(price / 100) * 100);
  const dateFormat = options => new Intl.DateTimeFormat("en-GB", {timeZone:"UTC", ...options});
  const fullDate = dateFormat({day:"numeric", month:"short", year:"numeric", hour:"2-digit", minute:"2-digit"});
  const shortDate = dateFormat({month:"short", day:"numeric"});
  const targetDate = dateFormat({month:"short", day:"numeric", hour:"2-digit", minute:"2-digit"});
  const axisFormats = {
    "24H": dateFormat({hour:"2-digit", minute:"2-digit"}), "7D": shortDate, "30D": shortDate,
    "1Y": dateFormat({month:"short", year:"2-digit"}), "All": dateFormat({year:"numeric"})
  };

  function add(parent, tag, attrs, text = "") {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text) el.textContent = text;
    parent.appendChild(el);
    return el;
  }

  function gradient(svg, color, stops, across = false) {
    const id = svg.id + (across ? "-band" : "-area");
    const grad = add(add(svg, "defs", {}), "linearGradient", {id, x2:across ? 1 : 0, y2:across ? 0 : 1});
    for (const [offset, opacity] of stops) {
      add(grad, "stop", {offset, "stop-color":color, "stop-opacity":opacity});
    }
    return "url(#" + id + ")";
  }

  function priceLine(svg, points, interval, bottom) {
    const fill = gradient(svg, "var(--accent)", [[0,.23],[.78,.05],[1,0]]);
    let start = 0;
    for (let i = 1; i <= points.length; i++) {
      if (i < points.length && points[i].t - points[i - 1].t <= interval * 1.6) continue;
      const path = "M" + points.slice(start,i).map(p => p.x.toFixed(2) + "," + p.y.toFixed(2)).join("L");
      add(svg, "path", {d:path + "V" + bottom + "H" + points[start].x + "Z", fill});
      add(svg, "path", {d:path, class:"trace"});
      start = i;
    }
  }

  // The model gives daily closing ranges, with width scaling by the square
  // root of time up to day one. Only daily values get forecast readouts.
  function forecastBand(svg, rows, x, y) {
    const start = x(origin);
    const coords = rows.map((row, i) => ({x:x(origin + i * day), y:row.map(y)}));
    function edge(k) {
      const first = coords[0], one = coords[1];
      return "M" + start + "," + first.y[k] +
        "Q" + start + "," + (first.y[k] + one.y[k]) / 2 + " " + one.x + "," + one.y[k] +
        coords.slice(2).map(p => "L" + p.x + "," + p.y[k]).join("");
    }
    const high = edge(2), low = edge(0);
    const back = coords.slice(1).reverse().map(p => "L" + p.x + "," + p.y[0]).join("");
    const area = high + back + "Q" + start + "," + (coords[1].y[0] + coords[0].y[0]) / 2 +
      " " + start + "," + coords[0].y[0] + "Z";
    const fill = gradient(svg, "var(--forecast)", [[0,.36],[1,.12]], true);
    add(svg, "path", {d:area, fill});
    add(svg, "path", {d:high + low, class:"bounds"});
    add(svg, "path", {d:edge(1), class:"projected"});
    return coords.at(-1);
  }

  function forecastLabels(svg, end, labels, width, top, bottom, compact) {
    const left = svg.clientWidth - width;
    const height = compact ? 22 : 28, gap = height + 5;
    // Keep all three prices readable even when a wide history compresses
    // the band. The dots stay at their true values when a tag must move.
    const middle = Math.max(top + gap, Math.min(bottom - gap, end.y[1]));
    const centers = [Math.max(end.y[0], middle + gap), middle, Math.min(end.y[2], middle - gap)];
    for (const i of [2, 1, 0]) {
      const cy = centers[i];
      const group = add(svg, "g", {class:i === 1 ? "price-tag central" : "price-tag"});
      if (Math.abs(cy - end.y[i]) > 1) {
        add(group, "line", {x1:end.x, y1:end.y[i], x2:left, y2:cy, class:"bounds"});
      }
      add(group, "circle", {cx:end.x, cy:end.y[i], r:i === 1 ? 4 : 2.5, fill:"var(--forecast)"});
      add(group, "rect", {x:left, y:cy-height/2, width, height, rx:compact ? 5 : 7, class:"tag-bg"});
      add(group, "text", {x:left + width/2, y:cy, dy:".35em", "text-anchor":"middle", class:"tag"}, labels[i]);
    }
  }

  function draw(svg, period, days, rows) {
    const width = svg.clientWidth, height = svg.clientHeight;
    svg.replaceChildren();
    if (!width || !height) return [];
    const samples = days ? series[period].filter(s => s[0] >= origin - days * 3 * day) : series[period];
    const caption = byId("plot-caption");
    if (!samples.length || (samples.length < 2 && !rows.length)) {
      const message = "Not enough price history for this period.";
      add(svg, "text", {x:width/2, y:height/2, "text-anchor":"middle"}, message);
      svg.setAttribute("aria-label", message);
      if (!days) caption.textContent = "";
      return [];
    }
    const compact = width < 600;
    const prices = samples.map(s => s[1]);
    const low = Math.min(...prices, ...rows.map(r=>r[0]));
    const high = Math.max(...prices, ...rows.map(r=>r[2]));
    const span = Math.max(high-low, high*.002, 1);
    const rough = span / (compact ? 3 : 4.5);
    const unit = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(n => n * unit >= rough) * unit;
    const top = rows.length ? 30 : 10, bottom = height - 35;
    const left = money.format(high).length * (compact ? 6.6 : 7.5) + (compact ? 8 : 18);
    const labels = rows.length ? rows.at(-1).map(estimate) : [];
    const digits = Math.max(0, ...labels.map(label => label.length));
    const tagWidth = compact ? 12 + 6.8 * digits : 18 + 8 * digits;
    const right = width - (labels.length ? tagWidth + (compact ? 10 : 16) : 6);
    const start = samples[0][0], end = origin + (rows.length ? days * day : 0);
    const pad = (span * 1.14 - (high - low)) / 2;
    const x = t => left + (t - start) / (end - start) * (right - left);
    const y = p => top + (high + pad - p) / (high - low + 2 * pad) * (bottom - top);

    for (let p = Math.max(0, Math.ceil((low - pad) / step) * step); p <= high + pad; p += step) {
      add(svg, "line", {x1:left, x2:right, y1:y(p), y2:y(p), class:"grid"});
      add(svg, "text", {x:0, y:y(p)+4}, money.format(p));
    }
    const maxTicks = Math.max(2, Math.min(7, Math.floor((right - left)/90)));
    const dates = Math.max(1, Math.floor((end-start)/day));
    const ticks = rows.length ? Math.min(4, dates) : days ? Math.min(maxTicks, dates) : maxTicks;
    const date = days ? shortDate : axisFormats[period];
    for (let i=0; i<=ticks; i++) {
      if (right - left < 270 && ticks === 4 && i % 2) continue;
      const t = start + (end - start) * i/ticks;
      const anchor = !i ? "start" : i === ticks && !rows.length ? "end" : "middle";
      add(svg, "text", {x:x(t), y:height-6, "text-anchor":anchor}, date.format(t * 1000));
    }
    const points = samples.map(([t, price]) => ({x:x(t), y:y(price), t, price}));
    priceLine(svg, points, spacing[period], bottom);
    const last = points.at(-1);
    if (rows.length) {
      add(svg, "line", {x1:last.x, x2:last.x, y1:top-6, y2:bottom, class:"boundary"});
      add(svg, "text", {x:last.x, y:13, class:"forecast-label", "text-anchor":"middle"}, days + "-day forecast →");
      const endpoint = forecastBand(svg, rows, x, y);
      forecastLabels(svg, endpoint, labels, tagWidth, top, bottom, compact);
      rows.slice(1).forEach((range,i) => {
        const card = outlooks.find(c => Number(c.dataset.outlook) === i+1);
        if (card && card.dataset.available === "false") return;
        const t = origin + (i+1) * day;
        points.push({x:x(t), y:y(range[1]), t, range, interpolated:!card});
      });
    }
    add(svg, "circle", {cx:last.x, cy:last.y, r:10, fill:"var(--accent)", opacity:.18});
    add(svg, "circle", {cx:last.x, cy:last.y, r:5, fill:"var(--accent)", stroke:"var(--bg)", "stroke-width":1.5});
    const freq = period === "All" ? "Weekly" : period === "1Y" ? "Daily" : "Hourly";
    const label = freq + " closes · " + money.format(Math.min(...prices)) + " – " + money.format(Math.max(...prices));
    if (!days) caption.textContent = label;
    const summary = rows.length ? days + "-day forecast. Median " + estimate(rows.at(-1)[1]) +
      ", 80% range " + estimate(rows.at(-1)[0]) + " to " + estimate(rows.at(-1)[2]) : label;
    svg.setAttribute("aria-label", "Bitcoin price. " + summary + ". Use arrow keys for prices.");
    return points;
  }

  function chart(svg, render) {
    const tip = svg.parentNode.querySelector(".tip");
    let points = [], cursor, dot, current = -1;
    function hide() {
      current = -1;
      tip.hidden = true;
      if (cursor) cursor.setAttribute("visibility", "hidden");
    }
    function highlight(i) {
      if (!points.length) return;
      current = Math.max(0, Math.min(points.length - 1, i));
      const {x, y, t, price, range, interpolated} = points[current];
      cursor.setAttribute("visibility", "visible");
      cursor.setAttribute("transform", "translate(" + x + ",0)");
      dot.setAttribute("cy", y);
      dot.setAttribute("fill", range ? "var(--forecast)" : "var(--accent)");
      tip.textContent = fullDate.format(t * 1000) + " UTC\n" + (range
        ? (interpolated ? "Interpolated median " : "Median ") + estimate(range[1]) + "\n80% range " + estimate(range[0]) + " – " + estimate(range[2])
        : detailed.format(price));
      tip.hidden = false;
      tip.style.left = Math.max(0, Math.min(svg.clientWidth - tip.offsetWidth,
        x + (x < svg.clientWidth / 2 ? 12 : -tip.offsetWidth - 12))) + "px";
    }
    function redraw() {
      hide();
      points = render();
      cursor = add(svg, "g", {visibility:"hidden"});
      add(cursor, "line", {x1:0, x2:0, y1:24, y2:svg.clientHeight-35, stroke:"var(--ink-2)"});
      dot = add(cursor, "circle", {cx:0, r:5, stroke:"var(--ink)"});
    }
    function explore(e) {
      if (!points.length) return;
      const x = e.clientX - svg.getBoundingClientRect().left;
      let i = 0;
      while (i+1 < points.length && (points[i].x + points[i+1].x) / 2 < x) i++;
      if (points[i].t === origin && x > points[i].x && points[i+1]) i++;
      if (current !== i) highlight(i);
    }
    svg.addEventListener("pointerdown", explore);
    svg.addEventListener("pointermove", explore);
    svg.addEventListener("pointerleave", e => { if (e.pointerType !== "touch") hide(); });
    svg.addEventListener("blur", hide);
    svg.addEventListener("focus", () => { if (svg.matches(":focus-visible")) highlight(points.length - 1); });
    svg.addEventListener("keydown", e => {
      if (e.key === "Escape") return hide();
      const targets = {ArrowLeft:current - 1, ArrowRight:current + 1, Home:0, End:points.length - 1};
      if (Object.hasOwn(targets, e.key)) {
        e.preventDefault();
        highlight(targets[e.key]);
      }
    });
    if (window.ResizeObserver) new ResizeObserver(redraw).observe(svg);
    else {
      window.addEventListener("resize", redraw);
      window.addEventListener("hashchange", redraw);
    }
    return redraw;
  }

  function controls(name, apply) {
    const buttons = Array.from(document.querySelectorAll("[data-" + name + "]"));
    if (!buttons.length) return;
    const key = "candle." + name + location.pathname;
    function select(btn) {
      for (const other of buttons) other.setAttribute("aria-pressed", String(btn === other));
      apply(btn.dataset[name]);
    }
    let stored;
    try { stored = sessionStorage.getItem(key); } catch (_) {}
    select(buttons.find(b => b.dataset[name] === stored) || buttons.find(b => b.getAttribute("aria-pressed") === "true") || buttons[0]);
    for (const btn of buttons) btn.addEventListener("click", () => {
      select(btn);
      try { sessionStorage.setItem(key, btn.dataset[name]); } catch (_) {}
    });
  }

  const outlooks = Array.from(document.querySelectorAll("[data-outlook]"));
  let days, available, period;
  const redrawForecast = chart(byId("forecast-chart"), () => {
    const history = days <= 2 ? "7D" : days <= 10 ? "30D" : "1Y";
    return draw(byId("forecast-chart"), history, days, available ? projection.slice(0,days+1) : []);
  });
  const redrawHistory = chart(byId("price-history"), () => draw(byId("price-history"), period, 0, []));
  controls("days", value => {
    days = Number(value);
    for (const card of outlooks) card.hidden = card.dataset.outlook !== value;
    const selected = outlooks.find(card => !card.hidden);
    available = selected.dataset.available === "true";
    const target = byId("forecast-end");
    target.dateTime = selected.dataset.target;
    target.textContent = targetDate.format(Date.parse(target.dateTime)) + " UTC";
    document.querySelector(".legend").classList.toggle("history-only", !available);
    redrawForecast();
  });
  controls("period", value => { period = value; redrawHistory(); });
  const windows = Array.from(document.querySelectorAll("[data-horizon]"));
  controls("window", value => {
    for (const row of windows) row.classList.toggle("selected", row.dataset.horizon === value);
  });

  const directionEnds = document.querySelectorAll("[data-direction-end]");
  const old = document.getElementById("old-window");
  const news = document.querySelector("[data-news-checked]");
  const expiryLabels = document.querySelectorAll("[data-reading-expiry]");
  const calendar = Array.from(document.querySelectorAll("[data-event-time]"));
  function checkTime() {
    const now = Date.now();
    for (const card of outlooks) {
      const ended = card.querySelector(".ended");
      if (ended) ended.hidden = now < Date.parse(card.dataset.target);
    }
    for (const el of expiryLabels) {
      if (Date.parse(el.dataset.readingExpiry) <= now) el.hidden = false;
    }
    for (const row of calendar) row.hidden = Date.parse(row.dataset.eventTime) <= now;
    if (calendar.length) byId("calendar-ended").hidden = calendar.some(row => !row.hidden);
    for (const marker of directionEnds) {
      marker.hidden = now < Date.parse(marker.dataset.directionEnd);
    }
    for (const row of windows) {
      row.querySelector(".deadline strong").hidden = now < Date.parse(row.dataset.end);
    }
    if (old) old.hidden = now < Date.parse(windows[0].dataset.end);
    if (news && (now - Date.parse(news.dataset.newsChecked) >= 6 * 3600000 ||
                 now - Date.parse(news.dataset.newestStory) >= 24 * 3600000)) news.hidden = false;
  }
  checkTime();
  setInterval(checkTime, 30000);
  document.addEventListener("visibilitychange", checkTime);
  // Local watch mode rewrites this file. A hosted page can check just its
  // response headers and keep the current view until a new snapshot arrives.
  const local = location.protocol === "file:";
  for (const el of document.querySelectorAll("[data-local-help]")) el.hidden = !local;
  const watch = local && new URLSearchParams(location.search).get("watch") === "1";
  const hosted = location.protocol === "https:" && window.fetch;
  if (!watch && !hosted) return;
  byId("update-help").hidden = !hosted;

  function safeToReload() {
    if (document.hidden || document.querySelector("dialog[open]")) return false;
    return byId("alerts-storage").hidden ||
      (!document.querySelector('#alert-button[aria-pressed="true"]') && byId("alerts-banner").hidden);
  }

  const loaded = Date.parse(document.lastModified);
  const key = "candle.lastReload:" + location.pathname;
  let lastCheck = Date.now(), checking = false;
  async function reloadIfDue() {
    if (checking || Date.now() - lastCheck < 120000 || !safeToReload()) return;
    if (watch) return location.reload();
    checking = true;
    lastCheck = Date.now();
    try {
      const response = await window.fetch(location.href, {
        method: "HEAD", mode: "same-origin", redirect: "error", cache: "no-cache",
        signal: AbortSignal.timeout(10000)
      });
      if (!response.ok) return;
      const modified = Date.parse(response.headers.get("Last-Modified"));
      if (!(modified > loaded) || !safeToReload()) return;
      // Avoid reloading in a loop if a cache returns the same old HTML.
      try {
        if (sessionStorage.getItem(key) === String(modified)) return;
        sessionStorage.setItem(key, String(modified));
      } catch (_) {} // Storage may be unavailable in private browsing.
      location.reload();
    } catch (_) {
      // Keep the last complete snapshot offline and try again on the next check.
    } finally {
      checking = false;
    }
  }
  setInterval(reloadIfDue, 30000);
  document.addEventListener("visibilitychange", reloadIfDue);
  // A cached first response may already be a full forecast window behind.
  if (hosted && Date.now() - origin * 1000 >= 3600000) {
    lastCheck = 0;
    reloadIfDue();
  }
})();
