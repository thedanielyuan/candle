// Keep each hourly call, warning and deadline together across watch-page reloads.
(function () {
  "use strict";
  const buttons = Array.from(document.querySelectorAll("[data-call]"));
  if (!buttons.length) return;
  const panels = document.querySelectorAll("[data-pair]");
  const deadlines = Array.from(document.querySelectorAll("[data-until]"));
  const key = "candle.call:" + window.location.pathname;
  const byEnd = (a, b) => Date.parse(a.dataset.until) - Date.parse(b.dataset.until);
  const ordered = buttons.slice().sort(byEnd);
  const four = buttons.find(b => b.dataset.call === "4");
  const alarms = [];
  for (const button of ordered) {
    const flare = button.querySelector(".flare");
    if (flare) alarms.push({button, id: [button.dataset.call, button.dataset.until, flare.title].join("|")});
  }
  const active = b => b.dataset.expired !== "true";

  // A click overrides warnings already on screen. A new deadline or side can
  // take priority on reload without erasing the user's preferred window.
  let choice, selected;
  let seen = [];
  try {
    const saved = JSON.parse(window.sessionStorage.getItem(key));
    choice = buttons.find(b => b.dataset.call === saved?.call);
    if (choice && Array.isArray(saved.seen)) seen = saved.seen;
  } catch (_) {} // The controls also work without storage.

  function sync() {
    const now = Date.now();
    for (const element of deadlines) {
      // Never revive a window already expired at render time, even on a slow clock.
      if (active(element) && !(Date.parse(element.dataset.until) > now)) element.dataset.expired = "true";
    }
    const alarm = alarms.find(a => active(a.button) && !seen.includes(a.id));
    const fallback = four && active(four) ? four : ordered.find(active);
    const button = alarm?.button || choice || fallback || four || ordered[0];
    if (button === selected) return;
    const focusedPanel = document.activeElement?.closest?.("[data-pair]");
    selected = button;
    for (const tab of buttons) tab.setAttribute("aria-pressed", String(tab === button));
    for (const panel of panels) panel.hidden = panel.dataset.pair !== button.dataset.call;
    if (focusedPanel?.hidden) button.focus();
  }
  for (const button of buttons) {
    button.addEventListener("click", () => {
      choice = button;
      seen = alarms.map(a => a.id);
      sync();
      try { window.sessionStorage.setItem(key, JSON.stringify({call: button.dataset.call, seen})); }
      catch (_) {}
    });
  }
  for (const link of document.querySelectorAll(".warning-link") || []) {
    link.addEventListener("click", () => {
      const watch = document.getElementById(link.getAttribute("aria-controls"));
      watch.focus({preventScroll: true});
      watch.scrollIntoView({block: "nearest"});
    });
  }
  sync();
  setInterval(sync, 1000);
  document.addEventListener("visibilitychange", sync);
  window.addEventListener("pageshow", sync);
})();
