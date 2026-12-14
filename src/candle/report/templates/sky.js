/* A distant field of stars behind interleaved lanes of dust. The seed fixes
   every star in the same place when the forecast or canvas density changes. */
(() => {
  "use strict";
  const {min, max, exp, floor, ceil, sqrt, abs} = Math;
  const square = x => x * x;
  const clamp = x => max(0, min(1, x));

  function generator(seed) {
    return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  }

  const grid = Float32Array.from({length:65536}, generator(2467));
  function noise(x, y) {
    const u = floor(x), v = floor(y);
    let a = x - u, b = y - v;
    a *= a * (3 - 2 * a);
    b *= b * (3 - 2 * b);
    const i = (u & 255) + ((v & 255) << 8);
    const j = ((u + 1) & 255) + ((v & 255) << 8);
    return (1 - b) * (grid[i] * (1 - a) + grid[j] * a) +
      b * (grid[(i + 256) & 65535] * (1 - a) + grid[(j + 256) & 65535] * a);
  }
  function cloud(u, v) {
    return .36 * noise(u,v) + .26 * noise(2.19*u,2.19*v)
      + .19 * noise(4.5*u,4.5*v) + .12 * noise(10*u,10*v) + .07 * noise(26*u,26*v);
  }

  // Compute the low-frequency scattering at lower resolution. Each cell
  // also holds stellar density, so even the faintest stars follow the dust.
  function dust(cols, rows, state) {
    const {centerX, centerY, mobile} = state;
    const out = new Float32Array((cols + 1) * (rows + 1) * 4);
    const spread = mobile ? 1.1 : 1.72;
    for (let j = 0, k = 0; j <= rows; j++) {
      for (let i = 0; i <= cols; i++, k += 4) {
        const x = i / cols, y = j / rows;
        const dx = (x - centerX) * spread, dy = (y - centerY) * (mobile ? 2.18 : 1.04);
        const s = 5.5 * (dx - .42 * dy), t = 6 * (dy + .63 * dx);
        const warp = cloud(s + 8,t) - .5;
        const filaments = cloud(s - 21 + 2.1 * warp, 2*t + 4 * warp);
        const knots = cloud(2*s + filaments, 3*t + 1.7*warp);
        const lane = t + .96 + 2.9 * warp + 1.25 * (knots - .5);
        const stars = exp(-.53 * square(lane));
        const extinction = .86 * exp(-7.5 * square(lane + 1.1 * (filaments - .5)));
        const mist = stars * square(filaments) * (1 - extinction) * (.56 + 1.3 * knots);
        const light = exp(-3.3 * (dx*dx + dy*dy)) * (.52 + .77 * filaments);
        const exposure = mobile ? exp(-3.8 * dy*dy) : clamp((x - .18) * 2.75);
        const dust = exposure * mist;
        const blue = exposure * light;
        out[k]   = 4 + 11 * blue + 68 * dust;
        out[k+1] = 8 + 26 * blue + 77 * dust;
        out[k+2] = 17 + 52 * blue + 95 * dust;
        out[k+3] = exposure * (1 - extinction) * (.14 + .86 * stars);
      }
    }
    return out;
  }

  const colours = [[1,.72,.51], [1,.89,.76], [1,.97,.92], [.91,.94,1],
    [.82,.9,1], [.75,.86,1], [.67,.82,1], [.58,.77,1]];
  function stars(pixels, w, h, field, cols, rows, state) {
    const rand = generator(29578);
    const {mobile, centerX, centerY} = state;
    const count = mobile ? 3800 : 13800;
    const scale = max(.85, min(1.8, sqrt(w * h / (mobile ? 290000 : 1070000))));
    for (let i = 0; i < count; i++) {
      const u = rand(), v = rand(), x = u * w, y = v * h;
      const magnitude = rand() ** 8;
      const density = field[4 * (floor(v * rows) * (cols + 1) + floor(u * cols)) + 3];
      const [r,g,b] = colours[floor(rand() * colours.length)];
      const dx = (u - centerX) * (mobile ? 1 : 1.7), dy = (v - centerY) * (mobile ? 2.18 : 1);
      const bright = i % (mobile ? 173 : 499) === 0;
      const veil = mobile ? clamp((.43 - abs(dy)) * 5) : clamp((u - .36) * 6);
      const falloff = clamp(1 - 1.2 * exp(-11 * (dx*dx + dy*dy)));
      const fade = (.22 + .78 * veil) * clamp((.93 - v) * 7) * falloff;
      const energy = rand(), chance = rand();
      if (bright ? veil < .55 : chance > .21 + .95 * density) continue;
      const peak = fade * (bright ? 242 : (20 + 167 * magnitude) * (.42 + .58 * energy));
      const sigma = (bright ? .63 : .28 + .24 * magnitude) * scale;
      const radius = ceil(bright ? 14 * scale : 3 * sigma);
      for (let py = max(0, floor(y - radius)); py <= min(h - 1, y + radius); py++) {
        for (let px = max(0, floor(x - radius)); px <= min(w - 1, x + radius); px++) {
          const a = px - x, b0 = py - y, d2 = a*a + b0*b0;
          let flux = exp(-.5 * d2 / (sigma * sigma));
          if (bright) {
            const d = sqrt(d2) / scale;
            const spike = min(abs(a + .1*b0), abs(b0 - .1*a));
            flux += .48 * exp(-d * .51) + .23 * exp(-d * .28 - spike * 2.6 / scale);
          }
          const k = 4 * (py * w + px);
          pixels[k] += peak * flux * r;
          pixels[k+1] += peak * flux * g;
          pixels[k+2] += peak * flux * b;
        }
      }
    }
  }

  window.CandleSky = (canvas, state) => {
    const {width:w, height:h} = canvas;
    const ctx = canvas.getContext("2d");
    const frame = ctx.createImageData(w, h);
    const pixels = frame.data;
    const cols = state.mobile ? 168 : 400, rows = state.mobile ? 420 : 224;
    const field = dust(cols, rows, state), stride = (cols + 1) * 4;
    const rand = generator(778);
    for (let y = 0; y < h; y++) {
      const v = y * rows / h, row = floor(v), fy = v - row;
      for (let x = 0; x < w; x++) {
        const u = x * cols / w, col = floor(u), fx = u - col;
        const start = row * stride + col * 4;
        const k = 4 * (y * w + x);
        const grain = (rand() - .5) * (3.8 + 11 * field[start+3]);
        for (let c = 0; c < 3; c++) {
          const a = start + c, b = a + stride;
          pixels[k+c] = grain + (1 - fy) * ((1 - fx) * field[a] + fx * field[a + 4]) +
            fy * ((1 - fx) * field[b] + fx * field[b + 4]);
        }
        pixels[k+3] = 255;
      }
    }
    stars(pixels, w, h, field, cols, rows, state);
    ctx.putImageData(frame, 0, 0);
  };
})();
