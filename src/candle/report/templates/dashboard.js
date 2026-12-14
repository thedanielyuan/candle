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

  function gradient(svg, name, color, stops) {
    const id = svg.id + "-" + name;
    const grad = add(add(svg, "defs", {}), "linearGradient", {id, x2:0, y2:1});
    for (const [offset, opacity] of stops) {
      add(grad, "stop", {offset, "stop-color":color, "stop-opacity":opacity});
    }
    return "url(#" + id + ")";
  }

  function priceLine(svg, points, interval, bottom) {
    const fill = gradient(svg, "area", "var(--accent)", [[0,.2],[.55,.085],[1,0]]);
    let start = 0;
    for (let i = 1; i <= points.length; i++) {
      if (i < points.length && points[i].t - points[i - 1].t <= interval * 1.6) continue;
      const first = points[start];
      if (i === start + 1) {
        add(svg, "circle", {cx:first.x, cy:first.y, r:2, fill:"var(--accent)"});
      } else {
        const path = "M" + points.slice(start,i).map(p => p.x.toFixed(2) + "," + p.y.toFixed(2)).join("L");
        add(svg, "path", {d:path + "V" + bottom + "H" + first.x + "Z", fill});
        add(svg, "path", {d:path, class:"trace"});
      }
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
    // A fine stipple differentiates the closing range even without colour.
    const fill = gradient(svg, "band", "var(--forecast)", [[0,.12],[.5,.36],[1,.12]]);
    const id = svg.id + "-dots";
    const dots = add(add(svg, "defs", {}), "pattern", {id, patternUnits:"userSpaceOnUse", width:5, height:5});
    add(dots, "circle", {cx:2.5, cy:2.5, r:.8, fill:"var(--forecast)", opacity:.48});
    add(svg, "path", {d:area, fill});
    add(svg, "path", {d:area, fill:"url(#" + id + ")"});
    add(svg, "path", {d:high + low, class:"bounds"});
    add(svg, "path", {d:edge(1), class:"projected"});
    return coords.at(-1);
  }

  function forecastLabels(svg, end, labels, width, top, bottom, compact) {
    const left = svg.clientWidth - width;
    const height = compact ? 21 : 26, gap = height + 5;
    // Keep all three prices readable even when a wide history compresses
    // the band. The dots stay at their true values when a tag must move.
    const middle = Math.max(top + gap, Math.min(bottom - gap, end.y[1]));
    const centers = [Math.max(end.y[0], middle + gap), middle, Math.min(end.y[2], middle - gap)];
    for (const i of [2, 1, 0]) {
      const cy = centers[i];
      const group = add(svg, "g", {class:i === 1 ? "price-tag central" : "price-tag"});
      add(group, "line", {x1:end.x, y1:end.y[i], x2:left, y2:cy, class:"connector"});
      add(group, "circle", {cx:end.x, cy:end.y[i], r:i === 1 ? 4 : 2.5, fill:"var(--forecast)"});
      add(group, "rect", {x:left, y:cy-height/2, width, height, rx:compact ? 4 : 5, class:"tag-bg"});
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
    const compact = width < 520;
    svg.setAttribute("data-compact", compact);
    const prices = samples.map(s => s[1]);
    const low = Math.min(...prices, ...rows.map(r=>r[0]));
    const high = Math.max(...prices, ...rows.map(r=>r[2]));
    const span = Math.max(high-low, high*.002, 1);
    const rough = span / (compact ? 3.5 : 5.1);
    const unit = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(n => n * unit >= rough) * unit;
    const top = rows.length ? 25 : 9, bottom = height - 27;
    const pad = (span * 1.12 - (high - low)) / 2;
    const left = Math.ceil(money.format(high + pad).length * (compact ? 6.4 : 7.2)) + (compact ? 8 : 13);
    const labels = rows.length ? rows.at(-1).map(estimate) : [];
    // Market shows the last close of its selected series, independent of the live tape.
    const close = days ? "" : money.format(prices.at(-1));
    const digits = Math.max(close.length, ...labels.map(label => label.length));
    const tagWidth = compact ? 10 + 6.8 * digits : 16 + 8 * digits;
    const tagGap = compact ? (days ? 9 : 12) : 16;
    // Preserve at least two readable time intervals on the narrowest screens.
    const showClose = !days && width - left - tagWidth - tagGap >= 150 && height >= 116;
    const right = width - (labels.length || showClose ? tagWidth + tagGap : 10);
    const start = samples[0][0], end = origin + (rows.length ? days * day : 0);
    svg.setAttribute("data-dense", samples.length * 1.5 > right - left);
    const x = t => left + (t - start) / (end - start) * (right - left);
    const y = p => top + (high + pad - p) / (high - low + 2 * pad) * (bottom - top);

    for (let p = Math.max(0, Math.ceil((low - pad) / step) * step); p <= high + pad; p += step) {
      add(svg, "line", {x1:left, x2:right, y1:y(p), y2:y(p), class:"grid"});
      add(svg, "text", {x:left - (compact ? 8 : 13), y:y(p), dy:".34em", "text-anchor":"end"}, money.format(p));
    }
    const maxTicks = Math.max(2, Math.min(7, Math.floor((right - left)/80)));
    const dates = Math.max(1, Math.floor((end-start)/day));
    const ticks = rows.length ? Math.min(right - left < 192 ? 2 : 4, dates) : days ? Math.min(maxTicks, dates) : maxTicks;
    const date = days ? shortDate : axisFormats[period];
    for (let i=0; i<=ticks; i++) {
      const t = start + (end - start) * i/ticks;
      const anchor = i === ticks && !rows.length && !showClose ? "end" : "middle";
      if (!rows.length || Math.abs(x(t) - x(origin)) > 1) {
        add(svg, "line", {x1:x(t), x2:x(t), y1:top, y2:bottom, class:"grid date-grid"});
      }
      add(svg, "text", {x:x(t), y:height-5, "text-anchor":anchor}, date.format(t * 1000));
    }
    const points = samples.map(([t, price]) => ({x:x(t), y:y(price), t, price}));
    priceLine(svg, points, spacing[period], bottom);
    const last = points.at(-1);
    if (rows.length) {
      add(svg, "line", {x1:last.x, x2:last.x, y1:6, y2:bottom, class:"boundary"});
      add(svg, "text", {x:Math.min(width-(compact?104:122),last.x + 9), y:13, class:"forecast-label"}, days + "-day forecast →");
      const endpoint = forecastBand(svg, rows, x, y);
      forecastLabels(svg, endpoint, labels, tagWidth, top, bottom, compact);
      rows.slice(1).forEach((range,i) => {
        const card = outlooks.find(c => Number(c.dataset.outlook) === i+1);
        if (card && card.dataset.available === "false") return;
        const t = origin + (i+1) * day;
        points.push({x:x(t), y:y(range[1]), t, range, interpolated:!card});
      });
    }
    add(svg, "circle", {cx:last.x, cy:last.y, r:showClose && compact ? 8 : 10, class:"close-halo"});
    add(svg, "circle", {cx:last.x, cy:last.y, r:showClose && compact ? 4 : 5, class:"last-close"});
    if (showClose) {
      const gx = last.x + tagGap;
      const group = add(svg, "g", {class:"close-tag"});
      add(group, "rect", {x:gx, y:last.y-12, width:tagWidth, height:24, rx:4});
      add(group, "text", {x:gx + tagWidth/2, y:last.y, dy:".34em", "text-anchor":"middle"}, close);
    }
    const freq = period === "All" ? "Weekly" : period === "1Y" ? "Daily" : "Hourly";
    const label = freq + " closes · " + money.format(Math.min(...prices)) + " – " + money.format(Math.max(...prices));
    if (!days) caption.textContent = label;
    const summary = rows.length ? days + "-day forecast. Median " + estimate(rows.at(-1)[1]) +
      ", 80% range " + estimate(rows.at(-1)[0]) + " to " + estimate(rows.at(-1)[2]) :
      label + (showClose ? ". Last close " + close : "");
    svg.setAttribute("aria-label", "Bitcoin price. " + summary + ". Use arrow keys for prices, Escape to dismiss.");
    return points;
  }

  function chart(svg, render) {
    const tip = svg.parentNode.querySelector(".tip");
    let points = [], cursor, horizontal, vertical, dot, current = -1;
    function hide() {
      current = -1;
      tip.hidden = true;
      if (cursor) cursor.setAttribute("visibility", "hidden");
    }
    function readout(point) {
      const {x, y, t, price, range, interpolated} = point;
      const value = document.createElement("strong");
      value.textContent = range ? (interpolated ? "Interpolated median " : "Median ") + estimate(range[1])
                                : detailed.format(price);
      tip.replaceChildren(fullDate.format(t * 1000) + " UTC", value);
      if (range) {
        const bounds = document.createElement("span");
        bounds.textContent = estimate(range[0]) + " – " + estimate(range[2]);
        tip.append("80% range", bounds);
      }
      tip.hidden = false;
      // Stay within the plot and clear of the selected point on narrow screens.
      const w = tip.offsetWidth, h = tip.offsetHeight;
      const left = x < svg.clientWidth / 2 ? x + 14 : x - w - 14;
      const overlaps = left < 0 || left + w > svg.clientWidth;
      const top = overlaps ? (y < svg.clientHeight / 2 ? y + 14 : y - h - 14) : y - h / 2;
      tip.style.left = Math.max(0, Math.min(svg.clientWidth - w, left)) + "px";
      tip.style.top = Math.max(0, Math.min(svg.clientHeight - h, top)) + "px";
    }
    function highlight(i) {
      if (!points.length) return;
      current = Math.max(0, Math.min(points.length - 1, i));
      const {x, y, range} = points[current];
      cursor.setAttribute("visibility", "visible");
      cursor.setAttribute("transform", "translate(" + x + "," + y + ")");
      horizontal.setAttribute("x1", points[0].x - x);
      horizontal.setAttribute("x2", points.at(-1).x - x);
      vertical.setAttribute("y1", 6 - y);
      vertical.setAttribute("y2", svg.clientHeight - 27 - y);
      dot.setAttribute("fill", range ? "var(--forecast)" : "var(--accent)");
      readout(points[current]);
    }
    function redraw() {
      hide();
      points = render();
      cursor = add(svg, "g", {class:"crosshair", visibility:"hidden"});
      horizontal = add(cursor, "line", {});
      vertical = add(cursor, "line", {});
      dot = add(cursor, "circle", {r:5});
    }
    function explore(e) {
      if (!points.length) return;
      const x = e.clientX - svg.getBoundingClientRect().left;
      let i = 0;
      while (i+1 < points.length && (points[i].x + points[i+1].x) / 2 < x) i++;
      if (points[i].t === origin && x > points[i].x + 5 && points[i+1]) i++;
      if (current !== i) highlight(i);
    }
    svg.addEventListener("pointerdown", explore);
    svg.addEventListener("pointermove", explore);
    svg.addEventListener("pointerleave", e => { if (e.pointerType !== "touch") hide(); });
    svg.addEventListener("pointercancel", hide);
    document.addEventListener("pointerdown", e => { if (current >= 0 && !svg.contains(e.target)) hide(); });
    svg.addEventListener("blur", hide);
    svg.addEventListener("focus", () => { if (svg.matches(":focus-visible")) highlight(points.length - 1); });
    svg.addEventListener("keydown", e => {
      if (e.key === "Escape") return hide();
      const targets = {ArrowLeft:current < 0 ? points.length - 1 : current - 1, ArrowRight:current + 1,
                       Home:0, End:points.length - 1};
      if (Object.hasOwn(targets, e.key)) {
        e.preventDefault();
        highlight(targets[e.key]);
      }
    });
    const disclosure = svg.closest?.("details");
    if (disclosure) disclosure.addEventListener("toggle", () => disclosure.open ? redraw() : hide());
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

  // Show an edge fade only while the reader has more columns to the right.
  function tableEdges(box) {
    const end = box.scrollWidth - box.clientWidth;
    box.toggleAttribute("data-scrollable", end > 1);
    box.toggleAttribute("data-more", end - box.scrollLeft > 1);
  }
  const tableSizes = window.ResizeObserver && new ResizeObserver(entries => {
    // The scroll cue can wrap a heading. Allow that layout on the next frame.
    requestAnimationFrame(() => {
      for (const {target} of entries) tableEdges(target);
    });
  });
  for (const box of document.querySelectorAll("#track-record .score-wrap, #track-record .tide-scroll")) {
    tableSizes?.observe(box);
    box.addEventListener("scroll", () => tableEdges(box), {passive: true});
  }

  // A slow clock must never re-open a window already closed in the report.
  // Parse each timestamp once. Between deadlines a tick only compares times.
  const changes = [];
  function schedule(element, when, hidden = false) {
    if (element && Number.isFinite(when) && element.hidden !== hidden) {
      changes.push({element, when, hidden});
    }
  }
  for (const card of outlooks) schedule(card.querySelector(".ended"), Date.parse(card.dataset.target));
  for (const el of document.querySelectorAll("[data-direction-end]")) schedule(el, Date.parse(el.dataset.directionEnd));
  for (const row of windows) schedule(row.querySelector(".deadline strong"), Date.parse(row.dataset.end));
  if (windows.length) schedule(byId("old-window"), Date.parse(windows[0].dataset.end));
  for (const el of document.querySelectorAll("[data-reading-expiry]")) schedule(el, Date.parse(el.dataset.readingExpiry));
  const calendar = Array.from(document.querySelectorAll("[data-event-time]"));
  for (const row of calendar) schedule(row, Date.parse(row.dataset.eventTime), true);
  const news = document.querySelector("[data-news-checked]");
  if (news) {
    schedule(news, Date.parse(news.dataset.newsChecked) + 6 * 3600000);
    schedule(news, Date.parse(news.dataset.newestStory) + 24 * 3600000);
  }
  changes.sort((a,b) => a.when - b.when);
  function checkTime() {
    const now = Date.now();
    if (!changes.length || now < changes[0].when) return;
    while (changes.length && now >= changes[0].when) {
      const {element, hidden} = changes.shift();
      element.hidden = hidden;
    }
    if (calendar.length && calendar.every(row => row.hidden)) byId("calendar-ended").hidden = false;
  }
  checkTime();
  if (changes.length) {
    setInterval(checkTime, 1000);
    document.addEventListener("visibilitychange", checkTime);
    window.addEventListener("pageshow", checkTime);
  }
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
