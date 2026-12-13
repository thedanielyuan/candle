/* Cached optical layers are independent of the price connection. */
(function () {
  "use strict";
  const scene = document.querySelector(".universe");
  if (!scene) return;
  const find = selector => scene.querySelector(selector);
  const disk = find(".eclipse");
  const pause = find("#still");
  const sky = find("#star-field"), planet = find("#planet");
  const glow = find("#plasma"), flare = find("#diamond");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const small = matchMedia("(max-width:850px)");
  const limit = (n, max) => Math.max(1, Math.min(max, Math.round(n)));
  let frozen = false, timer, resizeTimer, update = [], visible = true, last = "", base = "";
  let elapsed = 0, previous = 0;
  function animate() {
    clearTimeout(timer);
    if (document.hidden || frozen || reduce.matches || !visible || !scene.offsetWidth) return;
    const now = performance.now();
    elapsed += Math.min(250, now - (previous || now)) / 1000;
    previous = now;
    for (const paint of update) paint(elapsed);
    timer = setTimeout(animate, small.matches ? 200 : 83);
  }
  function draw() {
    if (!scene.offsetWidth) return;
    const mobile = small.matches;
    const selected = find('[data-call][aria-pressed="true"]');
    const warning = selected && selected.dataset.expired !== "true" ? selected.dataset.warning : "none";
    const pressure = Math.max(-1,Math.min(1,(Number(scene.dataset.pressure)-.5)*2));
    const state = {
      pressure, mobile, warning, reduced: reduce.matches,
      activity: Math.min(1,Math.max(0,Number(scene.dataset.range)/.08)),
      angle: 2.42 + Math.max(-.3, Math.min(.3, pressure * 1.6))
    };
    const scale = Math.min(devicePixelRatio || 1, mobile ? 1.6 : 1.3);
    const layout = [scene.clientWidth, scene.clientHeight, mobile, scale].join();
    if (base !== layout) {
      base = layout;
      for (const [el, paint] of [[sky, window.CandleSky],[planet,window.CandleLimb]]) {
        el.width = limit(el.clientWidth*scale, mobile ? 960 : 2000);
        el.height = limit(el.clientHeight*scale, 1350);
        paint(el,state);
      }
    }
    const size = limit(2 * disk.clientWidth * scale, mobile ? 740 : 1120);
    const key = [size,warning,state.reduced,mobile].join();
    if (last !== key) {
      last = key;
      glow.width = glow.height = flare.width = flare.height = size;
      update = [window.CandleCorona(glow,state),window.CandleDiamond(flare,state)].filter(f => typeof f === "function");
      scene.dataset.ready = "true";
      scene.dataset.light = warning;
    }
    pause.hidden = reduce.matches;
    animate();
  }
  function queue() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(draw, 100);
  }
  for (const node of scene.querySelectorAll(".node")) {
    node.addEventListener("click", () => {
      const orbit = node.closest(".orbit");
      const pick = node.getAttribute("aria-pressed") === "true" ? orbit.querySelector(".middle") : node;
      for (const item of orbit.querySelectorAll(".node")) item.setAttribute("aria-pressed", String(item === pick));
      orbit.querySelector(".focus strong").textContent = pick.dataset.price;
      orbit.querySelector(".orbital-label").textContent = pick.dataset.label;
      orbit.querySelector(".displacement").textContent = pick.dataset.shift;
    });
  }
  pause.addEventListener("click", () => {
    frozen = !frozen;
    pause.setAttribute("aria-pressed",String(frozen));
    pause.setAttribute("aria-label",frozen ? "Resume sky motion" : "Pause sky motion");
    pause.textContent = frozen ? "▶" : "Ⅱ";
    scene.classList.toggle("still", frozen);
    animate();
  });
  if (!glow.getContext || !glow.getContext("2d")) return;
  for (const b of scene.querySelectorAll("[data-call]")) {
    new MutationObserver(queue).observe(b,{attributes:true,attributeFilter:["aria-pressed","data-expired"]});
  }
  if (window.ResizeObserver) new ResizeObserver(queue).observe(scene);
  if (window.IntersectionObserver) new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    scene.classList.toggle("out-of-view", !visible);
    if (visible) draw();
    else clearTimeout(timer);
  }).observe(scene);
  window.addEventListener("resize",queue);
  window.addEventListener("hashchange",queue);
  document.addEventListener("visibilitychange",animate);
  reduce.addEventListener("change",draw);
  draw();
})();
