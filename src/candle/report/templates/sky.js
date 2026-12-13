(() => {
  'use strict';

  // Fixed celestial coordinates keep the sky still as the forecast changes.
  function generator(seed) {
    return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  }
  const random = generator(2467);
  const grid = Float32Array.from({length: 65536}, random);
  function noise(x, y) {
    const u = Math.floor(x), v = Math.floor(y);
    let a = x - u, b = y - v;
    a *= a * (3 - 2 * a);
    b *= b * (3 - 2 * b);
    const i = (u & 255) + ((v & 255) << 8);
    const j = ((u + 1) & 255) + ((v & 255) << 8);
    return (1 - b) * (grid[i] * (1 - a) + grid[j] * a) +
      b * (grid[(i + 256) & 65535] * (1 - a) + grid[(j + 256) & 65535] * a);
  }

  const fields = new Map();
  function nebula(mobile) {
    if (fields.has(mobile)) return fields.get(mobile);
    const cols = mobile ? 156 : 360, rows = mobile ? 320 : 216;
    const stride = (cols + 1) * 3;
    const field = new Float32Array(stride * (rows + 1));
    for (let j = 0; j <= rows; j++) {
      const y = j / rows;
      for (let i = 0; i <= cols; i++) {
        const x = i / cols, k = j * stride + i * 3;
        const dx = (x - (mobile ? .5 : .72)) * (mobile ? .94 : 1.64);
        const dy = (y - (mobile ? .485 : .4)) * (mobile ? 2.1 : 1);
        const light = Math.exp(-6 * (dx * dx + dy * dy));
        const vignette = 1 - .5 * ((x - .5) ** 2 + (y - .5) ** 2);

        // A tilted band of starlight, broken up by winding lanes of cold dust.
        const u = x * (mobile ? 4 : 8), v = y * (mobile ? 8 : 5);
        const warp = noise(u, v) - .5;
        const lane = y + .77 * x - .89 + .14 * warp + .05 * noise(u * 4, v * 4);
        const grains = .5 * noise(u * 3, v * 3) + .3 * noise(u * 9, v * 9)
          + .2 * noise(u * 26, v * 26);
        const dust = Math.exp(-850 * (lane + .05 * grains) ** 2);
        const haze = Math.exp(-49 * lane * lane) * (1 - .87 * dust) *
          grains * grains * (mobile ? .7 : Math.min(1, 2 * x));
        const sky = (light * (1 + .12 * warp) + .04) * vignette;
        field[k] = 3 + 30 * sky + 17 * haze;
        field[k + 1] = 6 + 49 * sky + 20 * haze;
        field[k + 2] = 15 + 86 * sky + 26 * haze;
      }
    }
    const result = {field, cols, rows, stride};
    fields.set(mobile, result);
    return result;
  }

  // Approximate stellar colours from cool K through hot B class.
  const colours = [[1,.72,.51], [1,.89,.76], [1,.97,.92], [.91,.94,1],
    [.82,.9,1], [.75,.86,1], [.67,.82,1], [.58,.77,1]];

  function stars(data, w, h, mobile) {
    const rand = generator(57983);
    const scale = Math.max(.8, Math.sqrt(w * h / (mobile ? 335000 : 1250000)));
    const count = mobile ? 950 : 4100;
    for (let i = 0; i < count; i++) {
      const u = rand(), v = rand(), x = u * w, y = v * h;
      const magnitude = rand() ** 7;
      const [r, g, b] = colours[Math.floor(rand() * colours.length)];
      const hero = i % 389 === 0;
      const quiet = mobile ? v < .27 : u < .39 && v > .17 && v < .63;
      if (hero && quiet) continue;
      const fade = Math.min(1, Math.max(0, (.88 - v) * 7)) * (quiet ? .43 : 1);
      const peak = fade * (hero ? 245 : (13 + 167 * magnitude) * (.35 + .65 * rand()));
      const sigma = (hero ? .78 : .32 + .29 * magnitude) * scale;
      const radius = Math.ceil(hero ? 10 * scale : 3 * sigma);
      for (let py = Math.max(0, Math.floor(y - radius)); py <= Math.min(h - 1, y + radius); py++) {
        for (let px = Math.max(0, Math.floor(x - radius)); px <= Math.min(w - 1, x + radius); px++) {
          const dx = px - x, dy = py - y, d2 = dx * dx + dy * dy;
          let flux = Math.exp(-.5 * d2 / (sigma * sigma));
          if (hero) {
            const distance = Math.sqrt(d2) / scale;
            flux += .41 * Math.exp(-distance * .55) +
              .33 * Math.exp(-distance * .31 - Math.min(Math.abs(dx), Math.abs(dy)) * 3 / scale);
          }
          const k = 4 * (py * w + px);
          data[k] += peak * flux * r;
          data[k + 1] += peak * flux * g;
          data[k + 2] += peak * flux * b;
        }
      }
    }
  }

  window.CandleSky = (canvas, state) => {
    const {width: w, height: h} = canvas;
    if (!w || !h) return;
    const ctx = canvas.getContext('2d');
    const frame = ctx.createImageData(w, h);
    const {data} = frame;
    const mobile = Boolean(state.mobile);
    const {field, cols, rows, stride} = nebula(mobile);
    const rand = generator(778);
    for (let y = 0; y < h; y++) {
      const v = y * rows / h, row = Math.floor(v), fy = v - row;
      for (let x = 0; x < w; x++) {
        const u = x * cols / w, col = Math.floor(u), fx = u - col;
        const start = row * stride + col * 3;
        const k = 4 * (y * w + x);
        const grain = (rand() - .5) * 4;
        for (let c = 0; c < 3; c++) {
          const a = start + c, b = a + stride;
          data[k + c] = grain + (1 - fy) * ((1 - fx) * field[a] + fx * field[a + 3]) +
            fy * ((1 - fx) * field[b] + fx * field[b + 3]);
        }
        data[k + 3] = 255;
      }
    }
    stars(data, w, h, mobile);
    ctx.putImageData(frame, 0, 0);
  };
})();
