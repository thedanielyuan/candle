/* Tab-local, one-shot alerts. Only live quotes from the page can trigger one. */
(function () {
  "use strict";
  if (typeof document === "undefined") return;
  const byId = id => document.getElementById(id);
  const button = byId("alert-button"), dialog = byId("price-alerts");
  if (!button || !dialog || typeof dialog.showModal !== "function") {
    if (button) button.hidden = true;
    return;
  }

  const above = byId("alerts-above"), below = byId("alerts-below");
  const preset = byId("alerts-preset");
  let presetTimer;
  const currentPreset = () => preset && Date.now() < Date.parse(preset.dataset.end);
  const desktop = byId("alerts-desktop"), save = byId("alerts-save");
  const error = byId("alerts-error"), stop = byId("alerts-stop");
  const banner = byId("alerts-banner"), message = byId("alerts-message");
  const tradePrice = byId("alerts-price"), tradeSource = byId("alerts-source");
  const key = "candle.btc.alert.v1:" + window.location.pathname;
  const title = document.title;
  button.setAttribute("aria-haspopup", "dialog");
  button.setAttribute("aria-controls", "price-alerts");
  const usd = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD"}).format;
  const positive = price => Number.isFinite(price) && price > 0;
  const permitted = () => window.Notification && window.Notification.permission === "granted";
  const reached = (levels, price) => (levels.above !== null && price >= levels.above) ||
                                     (levels.below !== null && price <= levels.below);
  let state = null;

  function valid(levels) {
    return levels && [levels.above, levels.below].every(x => x === null || positive(x)) &&
      (levels.above !== null || levels.below !== null) &&
      (levels.above === null || levels.below === null || levels.above > levels.below);
  }

  function render() {
    const hit = state && state.hit, armed = !!state && !hit;
    const label = armed ? "Alert on" : hit ? "Alert hit" : "Price alerts";
    button.setAttribute("aria-pressed", String(armed));
    button.setAttribute("aria-label", label);
    button.querySelector("span").textContent = label;
    stop.hidden = !armed;
    save.textContent = armed ? "Update alert" : "Set alert";
    banner.hidden = !hit;
    document.title = title;
    if (!hit) return;

    const up = state.above !== null && hit.price >= state.above;
    const level = up ? state.above : state.below;
    const quote = "BTC " + usd(hit.price);
    message.textContent = quote + (up ? " at or above " : " at or below ") + usd(level) +
      " · " + hit.source + " · " + hit.time + ". Alert stopped.";
    banner.dataset.side = up ? "up" : "down";
    document.title = "Alert · " + quote + " · " + title;
    if (dialog.open) error.textContent = message.textContent;
  }

  function update(next) {
    state = next;
    try {
      if (state) window.sessionStorage.setItem(key, JSON.stringify(state));
      else window.sessionStorage.removeItem(key);
    } catch (_) {
      byId("alerts-storage").hidden = false;
    }
    render();
  }

  // Retain an unacknowledged hit through a watch-page reload without notifying twice.
  try {
    const saved = JSON.parse(window.sessionStorage.getItem(key));
    if (valid(saved) && (saved.hit === null || (saved.hit && positive(saved.hit.price) &&
        reached(saved, saved.hit.price) && typeof saved.hit.source === "string" &&
        typeof saved.hit.time === "string"))) state = saved;
  } catch (_) {
    byId("alerts-storage").hidden = false;
  }
  render();

  // Unsaved suggestions expire even if the dialog stays open. Keep edited
  // levels and previously armed alerts independent of the forecast clock.
  function expireSuggestions() {
    if (!dialog.open || !preset || preset.hidden || currentPreset()) return false;
    preset.hidden = true;
    const defaults = [above, below].filter(field => field.value === field.defaultValue);
    if (!defaults.length) return false;
    for (const field of defaults) field.value = "";
    error.textContent = "The 1-hour forecast ended. Check your levels before setting the alert.";
    return true;
  }
  document.addEventListener("visibilitychange", expireSuggestions);
  dialog.onclose = () => clearTimeout(presetTimer);
  button.addEventListener("click", () => {
    const suggest = !state && currentPreset();
    if (preset) preset.hidden = !suggest;
    above.value = state ? state.above ?? "" : suggest ? above.defaultValue : "";
    below.value = state ? state.below ?? "" : suggest ? below.defaultValue : "";
    desktop.checked = !!state && state.desktop === true && !!permitted();
    byId("alerts-desktop-row").hidden = !window.Notification ||
      typeof window.Notification.requestPermission !== "function" || window.Notification.permission === "denied";
    error.textContent = "";
    dialog.showModal();
    if (suggest && window.setTimeout) {
      presetTimer = window.setTimeout(expireSuggestions, Date.parse(preset.dataset.end) - Date.now());
    }
  });
  byId("alerts-close").addEventListener("click", () => dialog.close());
  stop.addEventListener("click", () => { update(null); dialog.close(); });
  byId("alerts-dismiss").addEventListener("click", () => { update(null); button.focus(); });

  desktop.addEventListener("change", async () => {
    if (!desktop.checked || permitted()) return;
    save.disabled = true;
    try {
      await window.Notification.requestPermission();
    } catch (_) {
      // Some browsers expose the API but disallow permission requests on local files.
    } finally {
      save.disabled = false;
      if (!permitted()) {
        desktop.checked = false;
        error.textContent = "Desktop notifications are unavailable. You can still set an in-page alert.";
      }
    }
  });

  byId("alerts-form").addEventListener("submit", event => {
    event.preventDefault();
    if (expireSuggestions()) return;
    const next = {
      above: above.value === "" ? null : Number(above.value),
      below: below.value === "" ? null : Number(below.value),
      desktop: desktop.checked && !!permitted(),
      armedAt: Date.now(),
      hit: null
    };
    if (!valid(next)) {
      error.textContent = "Enter at least one positive price. The upper level must exceed the lower level.";
      return;
    }
    update(next);
    dialog.close();
  });

  document.addEventListener("candle-quote", event => {
    const quote = event.detail;
    if (!quote || !positive(quote.price) || !Number.isFinite(quote.time)) return;
    const age = Date.now() - quote.time;
    if (age < 0 || age >= 1000) return;
    const time = new Date(quote.time).toISOString().slice(0, 19).replace("T", " ") + " UTC";
    const source = typeof quote.name === "string" ? quote.name : "Live feed";
    const price = usd(quote.price), label = source + " · " + time;
    if (tradePrice.textContent !== price) tradePrice.textContent = price;
    if (tradeSource.textContent !== label) tradeSource.textContent = label;
    // A warm standby trade can predate the most recent edit to the alert.
    if (!state || state.hit || quote.time < state.armedAt || !reached(state, quote.price)) return;
    update({...state, hit: {price: quote.price, source, time}});
    if (state.desktop === true && permitted()) {
      try {
        new window.Notification("Bitcoin price alert", {body: message.textContent});
      } catch (_) {
        // The banner and title still work if this device cannot show notifications.
      }
    }
  });
})();
