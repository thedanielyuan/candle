/* Render the horizon directly at the supplied backing resolution. */
window.CandleLimb = function (canvas, state) {
  "use strict";
  const { width, height } = canvas;
  if (!width || !height) return;
  const ctx = canvas.getContext("2d");
  const frame = ctx.createImageData(width, height);
  const pixels = frame.data;
  const span = state.mobile ? 480 : 1500;
  const scale = height / (state.mobile ? 140 : 260);
  const apex = state.mobile ? .5 : .68;
  const radius = state.mobile ? 515 : 1950;
  const horizon = new Float32Array(width);
  let seed = 3051993;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const field = Float32Array.from({length: 65536}, () => random() - .5);
  function noise(x, y) {
    const a = Math.floor(x), b = Math.floor(y);
    let u = x - a, v = y - b;
    u *= u * (3 - 2 * u);
    v *= v * (3 - 2 * v);
    const i = (a + 256 * b) & 65535;
    const low = field[i] * (1 - u) + field[(i + 1) & 65535] * u;
    const high = field[(i + 256) & 65535] * (1 - u) + field[(i + 257) & 65535] * u;
    return low + (high - low) * v;
  }
  const clamp = t => Math.min(1, Math.max(0, t));
  const falloff = t => Math.exp(-t * t);
  const unit = state.mobile ? .65 : 1;
  for (let x = 0; x < width; x++) {
    const u = (x + .5) / width;
    const dx = (u - apex) * span;
    const edge = height * .42 + scale * (radius - Math.sqrt(radius * radius - dx * dx));
    horizon[x] = edge;
    const sun = falloff((u - .61) / .108);
    const glint = falloff((u - .61) / .026);
    const visibility = state.mobile ? 1 : clamp((u - .19) * 4.3);
    const daylight = (.58 + .42 * falloff((u - .72) / .34)) * (state.mobile ? 1 : clamp((u - .18) * 2.7));
    const start = Math.max(0, Math.floor(edge - scale * unit * 105));
    for (let y = start; y < height; y++) {
      const i = 4 * (y * width + x);
      const d = (y + .5 - edge) / (scale * unit);
      const grain = (random() - .5) * 4;
      const altitude = Math.abs(d);
      const rim = Math.exp(-altitude / 2.3);
      const flare = sun * Math.exp(-altitude / 9) + glint * Math.exp(-altitude / 4);
      const blue = Math.exp(-altitude / (d < 0 ? 11 : 26));
      const haze = Math.exp(-altitude / 38);
      let illumination = daylight;
      let cloud = 0;
      if (d < 0) {
        const alpha = Math.min(1, 1.6 * blue + .42 * haze) * clamp((105 + d) / 26);
        pixels[i+3] = 255 * alpha * visibility;
        illumination /= Math.max(.012, alpha);
      } else {
        pixels[i+3] = 255 * visibility;
        const fade = clamp((height - y) / (height * .28));
        illumination *= fade;
        if (d < 112) {
          // Squared distance to the tangent point compresses distant cloud banks.
          const s = dx / (unit * 56), t = Math.sqrt(d + .1) * .97;
          const a = s + .8 * noise(s, t), b = t + noise(s + 25, t);
          const banks = noise(a, b) + .55 * noise(a*2.1, b*2.1)
            + .36 * noise(a*5, b*5) + .23 * noise(a*12, b*12) + .15 * noise(a*24, b*24);
          cloud = clamp(banks * 1.9 + .08) * clamp(d / 6) * Math.exp(-d / 32);
        }
      }
      pixels[i]   = 2 + grain + illumination * (12*haze + 46*blue + 103*rim + 98*flare + 80*cloud);
      pixels[i+1] = 5 + grain + illumination * (42*haze + 113*blue + 63*rim + 40*flare + 92*cloud);
      pixels[i+2] = 13 + grain + illumination * (102*haze + 157*blue + 12*rim - 39*flare + 97*cloud);
    }
  }

  // Scatter lights along irregular coastlines, compressing each town vertically.
  const sx = width / span, sy = scale * unit;
  for (let region = 0; region < span / 85; region++) {
    const centre = random() * width;
    const distance = 31 + random() * 62;
    const slope = noise(region, 43) * 1.05;
    for (let town = 0; town < 14; town++) {
      const offset = random() * 126 - 63;
      const mid = centre + offset * sx;
      const depth = Math.max(19, distance + offset * slope + noise(offset / 45, region) * 22);
      for (let n = 0; n < 34; n++) {
        const size = n / 3 + 1;
        const x = mid + (random() - random()) * size * sx;
        const col = Math.round(x);
        if (col < 0 || col >= width) continue;
        const y = horizon[col] + (depth + (random() - random()) * size * .36) * sy;
        const light = (12 + random() ** 4 * 112) * clamp((height * .94 - y) / (height * .36));
        if (!light) continue;
        const r = Math.max(.62, sx * (.35 + random() * .62));
        for (let row = Math.max(0, Math.floor(y - r*2)); row <= Math.min(height-1, y + r*2); row++) {
          for (let k = Math.max(0, Math.floor(x - r*2)); k <= Math.min(width-1, x + r*2); k++) {
            const i = 4 * (row * width + k);
            const glow = light * falloff((k - x) / r) * falloff((row - y) / (.76*r));
            pixels[i] += glow;
            pixels[i+1] += glow * .73;
            pixels[i+2] += glow * .4;
          }
        }
      }
    }
  }
  ctx.putImageData(frame, 0, 0);
};
