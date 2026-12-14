/* Cached optical layers are independent of the price connection. */
(function () {
  "use strict";
  const scene = document.querySelector(".universe");
  if (!scene) return;
  const find = selector => scene.querySelector(selector);
  const stage = find(".celestial"), disk = find(".eclipse");
  const pause = find("#still");
  const sky = find("#star-field"), planet = find("#planet");
  const glow = find("#plasma"), flare = find("#diamond");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const small = matchMedia("(max-width:850px)");
  const limit = (n, max) => Math.max(1, Math.min(max, Math.round(n)));
  const yieldToBrowser = () => window.scheduler?.yield?.() ?? new Promise(resolve => setTimeout(resolve, 0));
  let frozen = false, timer, resizeTimer, corona, diamond, visible = true;
  let drawing = false, pending = false;
  let base = "", exposure = "", contact = "";
  let elapsed = 0, previous = 0, maps;

  // These small textures are packaged with the report. Decode them only once,
  // off the critical path of the text, prices and horizon controls.
  async function texture(canvas) {
    if (!canvas.dataset.texture) return null;
    try {
      const bytes = Uint8Array.from(atob(canvas.dataset.texture), c => c.charCodeAt(0));
      const image = await createImageBitmap(new Blob([bytes], {type:"image/webp"}));
      const layer = document.createElement("canvas");
      layer.width = image.width;
      layer.height = image.height;
      const context = layer.getContext("2d");
      context.drawImage(image, 0, 0);
      image.close();
      return context.getImageData(0, 0, layer.width, layer.height);
    } catch {
      return null; // Procedural sky still works on older browsers.
    }
  }
  function animate() {
    clearTimeout(timer);
    if (document.hidden || frozen || reduce.matches || !visible || !scene.offsetWidth) {
      previous = 0;
      return;
    }
    const now = performance.now();
    elapsed += Math.min(250, now - (previous || now)) / 1000;
    previous = now;
    corona?.(elapsed);
    diamond?.(elapsed);
    timer = setTimeout(animate, small.matches ? 200 : 83);
  }
  async function draw() {
    if (drawing) {
      pending = true;
      return;
    }
    drawing = true;
    try {
      do {
        pending = false;
        if (!maps || document.hidden || !visible || !scene.offsetWidth) return;
        await paint();
      } while (pending);
    } finally {
      drawing = false;
    }
  }

  async function paint() {
    const mobile = small.matches;
    const pressure = Math.max(-1,Math.min(1,(Number(scene.dataset.pressure)-.5)*2));
    const box = stage.getBoundingClientRect();
    const moon = disk.getBoundingClientRect();
    const state = {
      mobile, reduced: reduce.matches, ...maps,
      centerX: (moon.left + moon.width / 2) / scene.clientWidth,
      centerY: (moon.top + moon.height / 2 - box.top - sky.offsetTop) / sky.clientHeight,
      diameter: moon.width / scene.clientWidth,
      activity: Math.min(1,Math.max(0,Number(scene.dataset.range)/.08)),
      angle: 2.42 + Math.max(-.3, Math.min(.3, pressure * 1.6))
    };
    const scale = Math.min(devicePixelRatio || 1, mobile ? 2 : 1.4);
    const layout = [sky.clientWidth, sky.clientHeight, planet.clientHeight, disk.clientWidth, mobile, scale].join();
    if (base !== layout) {
      base = layout;
      for (const [el, renderLayer] of [[sky, window.CandleSky],[planet,window.CandleLimb]]) {
        el.width = limit(el.clientWidth*scale, mobile ? 960 : 2000);
        el.height = limit(el.clientHeight*scale, 1740);
        renderLayer(el, state);
        await yieldToBrowser();
      }
    }
    const size = limit(2 * disk.clientWidth * scale, mobile ? 860 : 1190);
    const key = [size, state.reduced, mobile].join();
    // Only the diamond changes with a warning. Do not rebuild the sky and
    // corona (or reset their animation) when switching forecast windows.
    if (exposure !== key) {
      corona = await window.CandleCorona(glow, {...state, size, yieldToBrowser});
      exposure = key;
      scene.dataset.ready = "true";
    }
    const selected = find('[data-call][aria-pressed="true"]');
    const warning = selected && selected.dataset.expired !== "true" ? selected.dataset.warning : "none";
    if (contact !== key + warning) {
      flare.width = flare.height = size;
      diamond = window.CandleDiamond(flare, {...state, warning});
      contact = key + warning;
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
    node.disabled = false;
    node.addEventListener("click", () => {
      const orbit = node.closest(".orbit");
      const pick = node.getAttribute("aria-pressed") === "true" ? orbit.querySelector(".middle") : node;
      for (const item of orbit.querySelectorAll(".node")) item.setAttribute("aria-pressed", String(item === pick));
      orbit.querySelector(".focus strong").textContent = pick.dataset.price;
      orbit.querySelector(".orbital-label").textContent = pick.dataset.label;
      orbit.querySelector(".displacement").textContent = pick.dataset.shift;
      orbit.querySelector(".vs").hidden = !pick.dataset.shift;
    });
  }
  pause.addEventListener("click", () => {
    frozen = !frozen;
    pause.setAttribute("aria-pressed",String(frozen));
    pause.setAttribute("aria-label",frozen ? "Resume sky motion" : "Pause sky motion");
    scene.classList.toggle("still", frozen);
    animate();
  });
  if ([sky, planet, glow, flare].some(el => !el.getContext?.("2d"))) return;
  const lighting = new MutationObserver(draw);
  for (const b of scene.querySelectorAll("[data-call]")) {
    lighting.observe(b, {attributes:true, attributeFilter:["aria-pressed", "data-expired"]});
  }
  if (window.ResizeObserver) new ResizeObserver(queue).observe(sky);
  if (window.IntersectionObserver) new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    scene.classList.toggle("out-of-view", !visible);
    if (visible) draw();
    else animate(); // Stop the timer and reset the frame clock.
  }).observe(stage);
  window.addEventListener("resize",queue);
  window.addEventListener("hashchange",queue);
  document.addEventListener("visibilitychange",() => document.hidden ? animate() : draw());
  reduce.addEventListener("change",draw);
  Promise.all([texture(glow), texture(planet)]).then(([lunar, earth]) => {
    maps = {lunar, earth};
    draw();
  });
})();
