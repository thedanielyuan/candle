/* The moon and the two exposures of the corona share a fixed optical centre. */
window.CandleCorona = function (canvas, state) {
  "use strict";
  const ctx = canvas.getContext("2d");
  const size = canvas.width, centre = size / 2, radius = size / 4;
  if (!ctx || !size) return () => {};
  const {activity, pressure, angle, warning, reduced} = state;
  const heat = activity + (warning === "none" ? 0 : .28);
  const tau = Math.PI * 2, samples = 4096, mask = samples - 1;
  const {sin, cos, exp, sqrt} = Math;

  // Periodic value noise keeps even the thinnest plasma strands joined at 0/2π.
  let seed = 2671;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  function noise(n) {
    const knots = Float32Array.from({length: n}, random);
    return Float32Array.from({length: samples}, (_, i) => {
      const x = i * n / samples, k = x | 0, f = x - k;
      return knots[k] + (knots[(k + 1) % n] - knots[k]) * f * f * (3 - f * 2);
    });
  }
  const clouds = noise(23), plumes = noise(79), threads = noise(319);
  const fine = noise(Math.min(1571, Math.round(5.4 * radius)));
  const field = () => new Float32Array(samples);
  const drift = field(), flux = field(), rays = field(), loops = field(), tint = field();
  const poles = [
    // Longitude, angular width, strength. Neighbouring lines converge at altitude.
    [-2.76, .23, .57], [-1.94, .29, 1], [-1.39, .12, .49], [-.75, .22, .8],
    [-.16, .27, .63], [.55, .22, .36], [1.24, .21, .56], [1.83, .33, .88],
    [2.23, .13, .52], [3.06, .25, .94]
  ];
  const prominences = [
    // Longitude, angular half-width, height above the limb in lunar radii.
    [-2.1, .046, .036], [-.46, .027, .018], [.76, .044, .025],
    [1.63, .032, .02], [2.94, .053, .046]
  ];
  for (let i = 0; i < samples; i++) {
    const a = i * tau / samples, alignment = cos(a - angle);
    const axis = a - .12 * pressure;
    let strength = 0, bend = 0;
    for (const [longitude, width, power] of poles) {
      const offset = sin(axis - longitude);
      const weight = power * exp((cos(axis - longitude) - 1) * 2 / (width * width));
      strength += weight;
      bend += offset * weight;
    }
    flux[i] = .16 + strength * (.52 + .57 * clouds[i]) + .15 * plumes[i];
    drift[i] = (2.28 * bend + .048 * sin(3 * axis + .7) + .027 * (clouds[i] - .5)) * samples / tau;
    const density = .23 * plumes[i] + .31 * threads[i] + .46 * fine[i];
    rays[i] = .21 + 4.7 * density * density * density;
    tint[i] = warning === "dump" ? 1 : warning === "pump" ? -1 :
      warning === "both" ? sin(axis) : -.1 * pressure;
    // A few compact, broken arches rise out of the chromosphere.
    if (alignment < .94) {
      for (const [a0, span, h] of prominences) {
        const u = (axis - a0 - (a > Math.PI ? tau : 0)) / span;
        if (Math.abs(u) < 1) loops[i] = h * (.68 + .44 * heat) * sqrt(1 - u * u) * (.69 + .45 * threads[i]);
      }
    }
  }

  function layer() {
    const c = document.createElement("canvas");
    c.width = c.height = size;
    return c.getContext("2d");
  }
  const base = layer(), veil = layer();
  const plate = base.createImageData(size, size), plasma = veil.createImageData(size, size);
  const rgb = plate.data, fire = plasma.data;
  function sample(values, x) {
    const k = Math.floor(x), l = values[k & mask];
    return l + (values[(k + 1) & mask] - l) * (x - k);
  }
  const sx = cos(angle), sy = sin(angle);
  // Integrate the overlapping emissions once, with fractional coverage at the limb.
  for (let y = 0, p = 0; y < size; y++) {
    const dy = (y + .5 - centre) / radius;
    for (let x = 0; x < size; x++, p += 4) {
      const dx = (x + .5 - centre) / radius;
      const d = sqrt(dx * dx + dy * dy) - 1;
      if (d >= 1) continue;
      const grain = (random() - .5) * 3.3;
      const edge = Math.min(1, Math.max(0, d * radius + .54));
      if (edge < 1) {
        const shade = (1 + d) * (1 + d) * (4 + 2 * (dx * sx + dy * sy));
        const leak = exp(34 * d) * (3 + 4 * (dx * sx + dy * sy));
        rgb[p] = 3 + shade + leak + grain;
        rgb[p + 1] = 6 + shade + leak * .73 + grain;
        rgb[p + 2] = 16 + shade + leak * .51 + grain;
        rgb[p + 3] = 255;
        if (!edge) continue;
      }

      // Follow curved field lines through two sheets of plasma at different depths.
      const u = Math.atan2(dy, dx) * samples / tau;
      const i = Math.round(u) & mask;
      const winding = drift[i] * d / (.31 + d);
      const a = u + winding + 39 * d * (sample(plumes, u + 103 * d) - .5);
      const b = u + 1.12 * winding - 31 * d + 5 * sample(threads, u + 173 * d);
      const plume = sample(flux, a);
      const strand = sample(rays, a), wisp = sample(rays, b + 317);
      const h = d < .09 ? sample(loops, u + 340 * d) : 0;
      const arc = h ? (.16 + fine[i]) *
        (exp(-460 * Math.abs(d - h)) + .43 * exp(-320 * Math.abs(d - .6 * h))) : 0;
      const envelope = Math.min(1, (1 - d) * 2.5);
      const light = plume * (.56 + heat * .38) * exp(-d * 8.2 / (.5 + plume)) * envelope;
      const corona = light * (.15 + .29 * strand + .11 * wisp);
      const limb = exp(-d * 63) * (1.19 + .71 * strand) + 3.2 * exp(-d * 195);
      const glow = (.34 + .17 * clouds[i]) * exp(-4.7 * d) * envelope + .57 * exp(-24 * d);

      // The hottest strands wash out to white, leaving the colour in the outer halo.
      const exposure = glow + limb + corona + .78 * arc;
      const colour = tint[i] * (.56 + .62 * plume) * (tint[i] > 0 ? 1.15 : .73);
      const green = 255 - (147 + 82 * colour + 78 * arc) * exp(-.66 * exposure);
      const blue = 255 - (209 - 5 * colour) * exp(-.42 * exposure);
      const alpha = 1 - exp(-exposure);
      rgb[p] = rgb[p] * (1 - edge) + 255 * edge;
      rgb[p + 1] = rgb[p + 1] * (1 - edge) + edge * green;
      rgb[p + 2] = rgb[p + 2] * (1 - edge) + edge * blue;
      rgb[p + 3] = 255 * (1 - edge + edge * alpha) + grain * envelope;

      if (d < .008) continue;
      fire[p] = 255;
      fire[p + 1] = 137 - 77 * colour;
      fire[p + 2] = 61 - 11 * colour;
      fire[p + 3] = 255 * Math.min(1, (d - .008) * 43) * (.2 * light * wisp + .5 * arc);
    }
  }
  base.putImageData(plate, 0, 0);
  veil.putImageData(plasma, 0, 0);

  // Only the optically thin layer moves. Keep the silhouette fixed to the subpixel.
  function update(seconds) {
    const t = seconds * (.64 + heat * .83);
    const scale = 1 + .006 * sin(.61 * t);
    ctx.save();
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(base.canvas, 0, 0);
    ctx.translate(centre, centre);
    ctx.rotate(.006 * sin(.77 * t) + .002 * sin(1.63 * t));
    ctx.scale(scale, scale);
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = .39 + (.13 + .14 * heat) * sin(t) + .06 * sin(2.17 * t);
    ctx.drawImage(veil.canvas, -centre, -centre);
    ctx.restore();
  }
  update(0);
  return reduced ? () => {} : update;
};
