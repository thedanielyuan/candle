/* One exposure for the Moon and inner corona, one for the moving outer strands. */
window.CandleCorona = async function (canvas, state) {
  "use strict";
  const ctx = canvas.getContext("2d");
  const size = state.size, centre = size / 2, radius = size / 4;
  if (!ctx || !size) return;
  const {angle, activity, reduced, lunar} = state;
  const {cos, sin, exp, abs, max, min, sqrt, floor} = Math;
  const turn = 2 * Math.PI, count = 4096, mask = count - 1, rad = count / turn;
  const clamp = x => min(1, max(0, x));

  // Periodic noise keeps each strand continuous across 0/2π. A warning
  // change or resize leaves the positions of the magnetic features intact.
  let seed = 2671;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  function sample(table, x) {
    const k = floor(x), a = table[k & mask];
    return a + (table[(k + 1) & mask] - a) * (x - k);
  }
  function noise(n) {
    const knots = new Float32Array(n), values = new Float32Array(count);
    for (let i = 0; i < n; i++) knots[i] = random();
    for (let i = 0; i < count; i++) {
      const x = i * n / count, k = floor(x), f = x - k;
      values[i] = knots[k] + (knots[(k + 1) % n] - knots[k]) * f * f * (3 - 2 * f);
    }
    return values;
  }
  const banks = noise(27), folds = noise(83), plumes = noise(197);
  const threads = noise(563), grain = noise(1379);
  const field = () => new Float32Array(count);
  const flux = field(), bend = field(), strands = field(), limb = field();
  const arches = field(), chromosphere = field(), twist = field();
  const alignment = field(), granules = field();

  // The open field at the poles fans out. At lower latitudes the field
  // gathers into asymmetric, tapering helmet streamers. Longitude, angular
  // width, intensity and lean of each group. Angles are in radians.
  const streamers = [
    [-2.87, .19, .51, .19], [-2.55, .159, .99, .10], [-2.00, .29, .24, .03],
    [-1.36, .14, .23, -.02], [-.89, .15, .78, -.16], [-.63, .17, .38, -.14],
    [-.19, .16, .35, .12], [.31, .21, 1.04, .13], [.66, .13, .51, .15],
    [1.35, .25, .12, -.09], [1.99, .19, .59, -.22], [2.49, .28, .59, .04]
  ];
  // Bundles of closed field lines, seen edge-on under the streamers.
  // Each group has a longitude, angular width, height in lunar radii and lean.
  const activeRegions = [
    [-2.71, .22, .14, 1.1], [-1.91, .23, .16, -.42], [-.85, .16, .12, .51],
    [.40, .20, .22, -.64], [1.24, .11, .07, .51],
    [1.94, .18, .15, -.74], [2.92, .11, .09, .53]
  ];
  const centreLine = field(), slope = field(), elongation = field(), arcade = field();
  // Small, broken hydrogen prominences at the foot of selected streamers.
  const prominences = [
    [-2.61, .052, .038], [-2.56, .019, .037], [-1.09, .029, .024],
    [-.38, .044, .048], [.43, .019, .025], [.54, .042, .047],
    [1.75, .028, .019], [1.87, .046, .044], [2.98, .023, .029]
  ];
  for (let i = 0; i < count; i++) {
    const a = i / rad - (i >= count / 2 ? turn : 0);
    let strength = 0, sweep = 0;
    for (const [axis, width, power, lean] of streamers) {
      const g = power * exp((cos(a - axis) - 1) / (width * width));
      strength += g;
      sweep += g * (sin(a - axis) + lean);
    }
    let closest = 2;
    for (const [axis, width, height, lean] of activeRegions) {
      const offset = a - axis;
      const t = (offset - turn * Math.round(offset / turn)) / width;
      if (abs(t) < closest) {
        closest = abs(t);
        centreLine[i] = t;
        slope[i] = lean;
        elongation[i] = 1 / height;
        arcade[i] = clamp(2.6 * (1.71 - abs(t))) * (.48 + .68 * banks[i]);
      }
    }
    flux[i] = (.055 + strength) * (.43 + .78 * banks[i] + .34 * folds[i]);
    bend[i] = rad * (1.68 * sweep + .066 * sin(3 * a + .65) + .026 * (banks[i] - .5));
    twist[i] = -111 * exp((cos(a + 2.47) - 1) * 15)
      + 132 * exp((cos(a - .42) - 1) * 9) + 54 * sin(4 * a);
    alignment[i] = .5 + .5 * cos(a - angle);
    const fibre = .21 * folds[i] + .29 * plumes[i] + .32 * threads[i] + .18 * grain[i];
    strands[i] = .24 + .38 * fibre + 8.8 * fibre ** 5;
    limb[i] = .65 * threads[i] + .35 * grain[i] - .5;
    chromosphere[i] = max(0, folds[i] + plumes[i] + threads[i] - 1.77);
    for (const [axis, span, height] of prominences) {
      const u = (a - axis) / span;
      if (abs(u) < 1) arches[i] = height * sqrt(1 - u * u) * (.58 + .44 * plumes[i] + .41 * threads[i]);
    }
    granules[i] = max(0, threads[i] * .67 + grain[i] * .64 + .29 * folds[i] - .77);
  }

  // Integrate the thinnest filaments over the pixel footprint before
  // tracing them through the corona. This prevents a dotted moiré on phones.
  const filtered = field();
  const footprint = min(3.3, .40 * rad / radius);
  for (let i = 0; i < count; i++) {
    filtered[i] = .44 * strands[i] + .28 * (sample(strands, i - footprint) + sample(strands, i + footprint));
  }

  const rock = new Float32Array(65536);
  for (let i = 0; i < rock.length; i++) rock[i] = random() - .5;
  function terrain(x, y) {
    const ix = floor(x), iy = floor(y), u = x - ix, v = y - iy;
    const k = (ix + iy * 256) & 65535;
    return (1 - v) * ((1 - u) * rock[k] + u * rock[(k + 1) & 65535])
      + v * ((1 - u) * rock[(k + 256) & 65535] + u * rock[(k + 257) & 65535]);
  }
  // Sample the embedded near-side projection at low exposure. If decoding
  // failed, project noise onto a sphere for the faint earthlit silhouette.
  function earthshine(x, y, r2) {
    if (lunar) {
      const {width, height, data} = lunar;
      const u = clamp(.5 + .5 * x) * (width - 1), v = clamp(.5 + .5 * y) * (height - 1);
      const ix = min(width - 2, floor(u)), iy = min(height - 2, floor(v));
      const a = u - ix, b = v - iy;
      const p = (iy * width + ix) * 4, q = p + width * 4;
      const albedo = (1 - b) * (data[p] * (1 - a) + data[p + 4] * a)
        + b * (data[q] * (1 - a) + data[q + 4] * a);
      return (.47 + .89 * r2) * max(0, (albedo - 112) * .155);
    }
    const s = 6 / (1 + sqrt(max(0, 1 - r2)));
    const a = x * s, b = y * s;
    const stone = terrain(a * 7, b * 7) + .61 * terrain(a * 17, b * 17) + .43 * terrain(a * 43, b * 43);
    const seas = clamp(2.7 * terrain(a, b) + 1.1 * terrain(2.4 * a, 2.4 * b) + .64 * stone + .24 - .56 * y);
    return (.38 + .62 * r2) * (13 + 8 * stone - 11 * seas);
  }

  function layer() {
    const c = document.createElement("canvas");
    c.width = c.height = size;
    return c.getContext("2d");
  }
  // Keep a single still exposure on reduced motion or if the browser
  // cannot allocate the two backing canvases.
  const veil = reduced ? null : layer(), base = veil && layer();
  const plate = ctx.createImageData(size, size), plasma = base?.createImageData(size, size);
  const pixels = plate.data, haze = plasma?.data;
  const nx = cos(angle), ny = sin(angle);
  const gain = .71 + activity * .65;
  function expose(from, to) {
    for (let y = from, p = 4 * size * from; y < to; y++) {
      const dy = (y + .5 - centre) / radius;
      for (let x = 0; x < size; x++, p += 4) {
        const dx = (x + .5 - centre) / radius;
        const r2 = dx * dx + dy * dy;
        if (r2 >= 4) continue;
        const d = sqrt(r2) - 1;
        const u = d > -.02 ? rad * Math.atan2(dy, dx) : 0;
        const i = Math.round(u) & mask;
        const edge = clamp(d * radius + .5 + .94 * limb[i]);
        const dust = (random() - .5) * 3.1;
        if (edge < 1) {
          const surface = earthshine(dx, dy, r2) + dust;
          const leak = d < -.15 ? 0 : exp(min(0, d) * 44) * (6 + 6 * (dx * nx + dy * ny));
          pixels[p] = 2 + surface + leak;
          pixels[p + 1] = 5 + surface + .79 * leak;
          pixels[p + 2] = 11 + surface + .61 * leak;
          pixels[p + 3] = 255;
          if (!edge) continue;
        }

        // Bright bundles of closed loops enclose darker cavities. Surrounding
        // streamers curve around them as they rise away from the limb.
        const h = max(0, d);
        const smoke = terrain(dx * 9, dy * 9) + .48 * terrain(dx * 19, dy * 19)
          + .22 * terrain(dx * 45, dy * 45);
        let flow = 0, canopy = 0, cavity = 0;
        if (arcade[i] && h * elongation[i] < 2.20) {
          const alt = h * elongation[i];
          const centreAt = sample(centreLine, u);
          const offset = (centreAt + slope[i] * alt) * (1 + .28 * alt);
          const q = sqrt(offset * offset + alt * alt * (1.07 + .23 * centreAt));
          const shell = q + .104 * smoke;
          const envelope = sample(arcade, u);
          const bundle = envelope * exp(-13 * (shell - .91) ** 2);
          const line = sample(filtered, shell * 123 + 13 * alt + 10 * offset);
          const crossing = sample(filtered, shell * 162 + 17 * alt - 15 * offset);
          canopy = bundle * (.042 + .152 * line + .077 * crossing) * (1 - h * 1.87);
          cavity = .54 * arcade[i] * clamp(2 * (.97 - q));
          flow = 63 * envelope * offset * (q / sqrt(offset * offset + .06) - 1) * exp(-.93 * q * q);
        }
        // Follow two overlapping sheets back to their footpoints on the Sun.
        const bendAt = u + smoke * 4;
        const drift = sample(bend, bendAt) * h / (.225 + h);
        const curl = sample(twist, u) * h * h / (.18 + h);
        const front = u + drift + flow + curl + 6 * smoke + 20 * h * (sample(folds, u + 83 * h) - .5);
        const rear = u + 1.31 * drift + .34 * flow + .55 * curl
          - 95 * h + 26 * h * sample(plumes, u - 76 * h);
        const a = sample(filtered, front), b = sample(filtered, rear + 719);
        const fan = sample(flux, front), sheet = sample(flux, rear);
        const tail = clamp((1 - h) / (.29 + .22 * banks[i]));
        const feather = tail * tail * (3 - 2 * tail);
        const stream = exp(-5.58 * h / (.26 + fan * (.57 + .84 * sample(banks, front + 501))));
        const rays = (.46 * fan * a + .32 * sheet * b) * stream * (1 - cavity);
        const inner = (.28 + 1.38 * fan + .53 * b) / (1 + 12.4 * h) ** 2;
        // Restrict the highest-frequency texture to the bright edge.
        const glints = h < .11 ? 16 * sample(granules, u + 21 * h) ** 2 * exp(-69 * h) : 0;
        const white = (2.47 + 3.45 * alignment[i] + 2.87 * limb[i]) / (1 + 75 * h) ** 2 + glints;
        const hazeLight = .243 / (1 + 3.5 * h) ** 2;
        const light = feather * (white + gain * (rays + inner + hazeLight + canopy) * (1 + .52 * smoke));
        let arc = 0, red = 0;
        if (h < .08) {
          const loop = sample(arches, u + 237 * h);
          if (loop) arc = (.7 + .58 * grain[i])
            * (exp(-236 * abs(h - loop)) + .51 * exp(-310 * abs(h - .6 * loop)));
          red = .64 * clamp(arc * (.41 + .85 * plumes[i]) + 1.7 * chromosphere[i] * exp(-100 * h));
        }
        const opacity = 1 - exp(-light - red);
        const warm = exp(-5.4 * h) * (.84 + .28 * alignment[i]);
        const colour = warm * exp(-.54 * light);
        // The white core exposes first, then the gold inner skirt and the
        // cooler, optically thin outer sheets. Leave the sky visible through it.
        const r = 211 + 44 * min(1, warm * 2 + red);
        const g = 253 - 99 * colour - 118 * red;
        const bl = 255 - 211 * colour - 77 * red;
        pixels[p] = pixels[p] * (1 - edge) + r * edge;
        pixels[p + 1] = pixels[p + 1] * (1 - edge) + g * edge;
        pixels[p + 2] = pixels[p + 2] * (1 - edge) + bl * edge;
        pixels[p + 3] = 255 * (1 - edge + edge * opacity) + dust * feather;
        if (haze && h > .016) {
          haze[p] = 255;
          haze[p + 1] = 220;
          haze[p + 2] = 196;
          haze[p + 3] = 61 * feather * clamp((h - .016) * 25) * (rays + arc + canopy);
        }
      }
    }
  }

  // Leave room for trades, input and deadlines while building the exposure.
  // Finish a row before yielding so the seeded grain stays deterministic.
  let tick = performance.now();
  for (let y = 0; y < size; y += 24) {
    expose(y, min(y + 24, size));
    if (y + 24 < size && performance.now() - tick > 10) {
      await state.yieldToBrowser();
      tick = performance.now();
    }
  }
  // Keep the previous exposure in place during a resize.
  canvas.width = canvas.height = size;
  if (!base) {
    ctx.putImageData(plate, 0, 0);
    return;
  }
  base.putImageData(plate, 0, 0);
  veil.putImageData(plasma, 0, 0);

  function update(seconds) {
    const t = seconds * (.51 + activity * .46);
    ctx.save();
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(base.canvas, 0, 0);
    ctx.translate(centre, centre);
    ctx.rotate(.006 * sin(.73 * t) + .002 * sin(1.47 * t));
    ctx.scale(1 + .008 * sin(.46 * t), 1 + .008 * cos(.52 * t));
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = .42 + .18 * sin(t) + .08 * sin(2.13 * t);
    ctx.drawImage(veil.canvas, -centre, -centre);
    ctx.restore();
  }
  update(0);
  return update;
};
