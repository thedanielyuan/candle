// Keep the close odds, alert state and expiry on the same clock across all tabs.
(function () {
  "use strict";
  const buttons = Array.from(document.querySelectorAll("[data-call]"));
  const panels = document.querySelectorAll("[data-pair]");
  const deadlines = document.querySelectorAll("[data-until]");
  function expire() {
    const now = Date.now();
    for (const element of deadlines) {
      element.dataset.expired = String(Date.parse(element.dataset.until) <= now);
    }
  }
  for (const button of buttons) {
    button.addEventListener("click", () => {
      expire();
      for (const tab of buttons) tab.setAttribute("aria-pressed", String(tab === button));
      for (const panel of panels) panel.hidden = panel.dataset.pair !== button.dataset.call;
    });
  }
  expire();
  setInterval(expire, 1000);
  document.addEventListener("visibilitychange", expire);
})();
