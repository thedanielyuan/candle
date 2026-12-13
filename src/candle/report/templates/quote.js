/* A short, venue-specific account of trades actually observed by this tab. */
(function () {
  "use strict";
  const hero = document.querySelector(".spot-hero");
  if (!hero) return;
  const price = hero.querySelector("[data-live-price]");
  const status = hero.querySelector("[data-live-status]");
  const flow = document.querySelector("[data-taker-flow]");
  const bars = hero.querySelector("[data-trade-bars]");
  const trades = [], volumes = [];
  let previous = null, tintTimer, frame;

  // The quote and alerts still process every trade. Coalesce visual updates
  // in a burst into one paint and leave unsampled bars completely empty.
  function paintVolumes() {
    frame = null;
    const peak = Math.max(...volumes.map(q => q.size));
    volumes.forEach((q, i) => {
      const bar = bars.children[i] || bars.appendChild(document.createElement("i"));
      bar.dataset.side = q.takerSide || "";
      bar.style.transform = "scaleY(" + Math.sqrt(q.size / peak) + ")";
    });
  }

  function clearVolumes() {
    volumes.length = 0;
    if (frame != null) window.cancelAnimationFrame(frame);
    frame = null;
    if (bars && bars.childElementCount) bars.replaceChildren();
  }

  // site.js writes plain text for both streaming and REST prices. Preserve
  // its exact textContent so repeat trades at the same price cost no redraw.
  function stylePrice() {
    if (price.childElementCount) return;
    const parts = /^(\$[\d,]+)(\.\d\d)$/.exec(price.textContent);
    if (!parts) return;
    const cents = document.createElement("span");
    cents.textContent = parts[2];
    price.toggleAttribute("data-wide", parts[1].length > 7);
    price.replaceChildren(parts[1], cents);
  }

  function reset() {
    previous = null;
    clearVolumes();
    trades.length = 0;
    if (flow) flow.textContent = "";
    clearTimeout(tintTimer);
    delete price.dataset.tick;
  }

  function refresh() {
    stylePrice();
    if (!status.classList.contains("is-live")) reset();
  }

  document.addEventListener("candle-quote", event => {
    const q = event.detail;
    const age = Date.now() - q.time;
    if (!status.classList.contains("is-live") || !(age >= 0 && age < 1000)) return reset();
    // Never mix different venues or trade sequences in one volume share.
    if (previous && (q.name !== previous.name || q.id !== previous.id + 1 ||
        q.time < previous.time || q.time - previous.time >= 1000)) reset();
    if (previous && q.price !== previous.price) {
      price.dataset.tick = q.price > previous.price ? "up" : "down";
      clearTimeout(tintTimer);
      tintTimer = setTimeout(() => { delete price.dataset.tick; }, 260);
    }
    previous = q;
    const measured = Number.isFinite(q.size) && q.size > 0;
    if (bars && measured) {
      volumes.push(q);
      if (volumes.length > 14) volumes.shift();
      if (frame == null) frame = window.requestAnimationFrame(paintVolumes);
    } else if (!measured) clearVolumes();
    if (!flow) return;

    if (!measured || !["buy", "sell"].includes(q.takerSide)) {
      trades.length = 0;
      flow.textContent = "";
      return;
    }
    trades.push(q);
    if (trades.length > 30) trades.shift();
    if (trades.length < 10) return;
    let bought = 0, total = 0;
    for (const trade of trades) {
      if (trade.takerSide === "buy") bought += trade.size;
      total += trade.size;
    }
    const share = bought / total;
    const side = share >= .5 ? "Buyers" : "Sellers";
    const percent = Math.round(100 * Math.max(share, 1 - share));
    const text = side + " initiated " + percent + "% of volume in the last " + trades.length + " trades.";
    if (flow.textContent !== text) flow.textContent = text;
  });

  const observer = new MutationObserver(refresh);
  observer.observe(price, {childList: true});
  observer.observe(status, {attributes: true, attributeFilter: ["class"]});
  document.addEventListener("visibilitychange", reset);
  window.addEventListener("pagehide", reset);
  refresh();
})();
