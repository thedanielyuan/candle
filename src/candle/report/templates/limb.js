/* A curved atmospheric limb against the sky. earth.webp contains two planes
   from NASA's Blue Marble / CPC cloud composite and 2016 Black Marble.
   Each row is at a constant projected depth on the globe. */
window.CandleLimb = function (canvas, state) {
  "use strict";
  const {width, height} = canvas;
  const {earth, mobile, centerX, diameter, angle} = state;
  const ctx = canvas.getContext("2d");
  const frame = ctx.createImageData(width, height), pixels = frame.data;
  const {min, max, sqrt, abs, exp, floor} = Math;
  const clamp = t => min(1, max(0, t));
  const gaussian = t => exp(-t * t);
  let seed = 129901;
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;

  const cx = (centerX + (mobile ? .045 : .082)) * width;
  const cy = .4 * height;
  const radius = max(width * (mobile ? .99 : 1.12), height * 4.2);
  const sunrise = (centerX + Math.cos(angle) * diameter * .47) * width;
  const unit = max(.65, height / 250);
  const w = earth?.width || 0, h = (earth?.height || 0) / 2;
  const lights = w * h * 4;
  function sample(u, v, plane) {
    if (!earth) return 0;
    const a = floor(u), b = floor(v), tx = u - a, ty = v - b;
    const i = plane + 4 * (a + b * w), j = i + 4 * w;
    const data = earth.data;
    return (data[i] * (1 - tx) + data[i+4] * tx) * (1 - ty)
         + (data[j] * (1 - tx) + data[j+4] * tx) * ty;
  }

  for (let x = 0; x < width; x++) {
    const dx = x + .5 - cx;
    const edge = cy + radius - sqrt(radius * radius - dx * dx);
    const theta = Math.asin(dx / radius);
    const azimuth = .5 + theta / 1.44;
    const visible = clamp((.5 - abs(azimuth - .5)) * 7);
    if (!visible) continue;
    const distance = (x - sunrise) / width;
    const hot = gaussian(distance / .045), gold = gaussian(distance / .116);
    const blue = .55 + .45 * gaussian(distance / .36);
    const illumination = blue * (.86 + .14 * gaussian((distance - .23) / .23));
    const glint = hot * .62 + gold * .38;
    const start = max(0, floor(edge - unit * 98));
    for (let y = start; y < height; y++) {
      const i = 4 * (y * width + x);
      const dy = cy + radius - (y + .5);
      const d = (radius - sqrt(dx * dx + dy * dy)) / unit;
      const a = abs(d), grain = 2.6 * (random() - .5);
      const rim = gaussian((d + 1.8) / 2.28);
      const warm = glint * exp(-a / 7) + .41 * gold * exp(-a / 24);
      let r, g, b;
      if (d < 0) {
        // Short wavelengths extend well above the thin, warm tangent.
        const air = exp(d / 11), haze = exp(d / 35);
        const alpha = min(1, 1.93 * air + .35 * haze) * clamp((d + 94) / 33);
        const gain = illumination / max(alpha, .001);
        r = gain * (22 * air + 5 * haze + 111 * rim + 221 * warm);
        g = gain * (104 * air + 40 * haze + 91 * rim + 108 * warm);
        b = gain * (203 * air + 112 * haze + 46 * rim - 60 * warm);
        pixels[i+3] = 255 * alpha * visible;
      } else {
        const u = min(w-1.001, max(0, (.5 + Math.atan2(dx, dy) / 1.44) * w));
        const v = min(h-1.001, d * unit * h / (.15 * radius));
        const surface = sample(u, v, 0);
        const clouds = clamp((surface - 82) / 157);
        const field = clamp((surface - 37) / 131);
        const relief = (surface - sample(u, max(0, v - 1.6), 0)) / 255;
        const puff = clamp(.25 * field + .84 * clouds + .5 * relief) * clamp(d / 6);
        const city = sample(u, v, lights) / 255;
        // Light gets through the lower cloud decks and glows into nearby haze.
        const fog = city > .015 ? sample(u, min(h - 1.001, v + 1.4), lights) / 255 : 0;
        const settlement = max(0, (city - .015) * (.72 + .6 * random()) + .22 * fog);
        const night = clamp((d - 16) / 38) * (1 - .72 * clouds) * settlement;

        const water = exp(-d / 37), sky = exp(-d / 7.2);
        const scatter = (1 - .61 * clouds) * sky;
        const light = illumination * (.15 + .85 * exp(-d / 59));
        r = 2 + illumination * (11 * water + 31 * scatter + 90 * rim + 176 * warm)
          + light * (8 * field + 122 * puff) + 240 * night;
        g = 5 + illumination * (59 * water + 86 * scatter + 64 * rim + 74 * warm)
          + light * (16 * field + 148 * puff) + 169 * night;
        b = 12 + illumination * (153 * water + 116 * scatter + 42 * rim - 45 * warm)
          + light * (36 * field + 193 * puff) + 90 * night;
        pixels[i+3] = 255 * visible;
      }
      pixels[i] = r + grain;
      pixels[i+1] = g + grain;
      pixels[i+2] = b + grain;
    }
  }
  ctx.putImageData(frame, 0, 0);
};
