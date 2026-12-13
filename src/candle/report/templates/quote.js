/* A short, venue-specific account of trades actually observed by this tab. */
(function () {
  "use strict";
  const hero = document.querySelector(".spot-hero");
  if (!hero) return;
  const price = hero.querySelector("[data-live-price]");
  const status = hero.querySelector("[data-live-status]");
  const flow = hero.querySelector("[data-taker-flow]");
  const trades = [];
  let previous = null, tintTimer;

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
    trades.length = 0;
    flow.textContent = "";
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

    if (!Number.isFinite(q.size) || q.size <= 0 || !["buy", "sell"].includes(q.takerSide)) {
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
