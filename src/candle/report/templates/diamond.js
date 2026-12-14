/* Last light through the lunar valleys and the camera's response to it. */
window.CandleDiamond = function (canvas, state) {
  "use strict";
  const ctx = canvas.getContext("2d"), r = canvas.width / 4;
  if (!ctx || !r) return;
  const {activity, angle, warning, reduced} = state;
  const {min, max, cos, sin, atan2, exp, floor, ceil} = Math;
  const nx = cos(angle), ny = sin(angle);
  const cx = (2 + nx) * r, cy = (2 + ny) * r;
  const alert = warning !== "none", power = .77 + .53 * activity + (alert ? .22 : 0);
  const clamp = x => max(0, min(1, x));

  // Only the small tile near the contact point has to change over time.
  const left = max(0, floor(cx - r)), top = max(0, floor(cy - r));
  const width = min(canvas.width, ceil(cx + r)) - left;
  const height = min(canvas.height, ceil(cy + r)) - top;
  const plate = ctx.createImageData(width, height), pixels = plate.data;
  const count = 1024, beads = new Float32Array(count), scatter = new Float32Array(count);
  const pupil = new Float32Array(count), mask = count - 1;

  // Each narrow gap in the silhouette creates a sharp bead of light and a
  // softer, wider reflection. Keep a few distinct valleys on both sides.
  for (const [position, halfWidth, energy] of [
    [-.354, .005, .37], [-.273, .013, 1.46], [-.212, .005, .49],
    [-.16, .011, .94], [-.143, .003, .58], [-.095, .006, 1.55],
    [-.068, .009, .99], [-.032, .02, 2.1], [.006, .032, 3.35],
    [.064, .015, 1.67], [.104, .005, .86], [.122, .009, 1.2],
    [.174, .015, .98], [.224, .006, .59], [.307, .012, 1.43], [.326, .004, .42]
  ]) {
    for (let i = 0; i < count; i++) {
      const z = ((i + .5) / count - .5 - position) / halfWidth;
      beads[i] += energy * exp(-z * z);
      scatter[i] += energy * exp(-z * z * .16);
    }
  }
  // Weak diffraction around the intense contact. The main reflections are
  // narrow, with several overlapping, softer sidelobes in each direction.
  const reflections = [
    [-.04, .011, .54], [.47, .014, .22], [1.04, .017, .38],
    [1.64, .021, .23], [2.29, .028, .28], [2.88, .012, .22]
  ];
  for (let i = 0; i < count; i++) {
    const a = i * 2 * Math.PI / count;
    const ripple = .91 + .17 * sin(27 * a) + .16 * cos(51 * a) + .10 * sin(118 * a);
    for (const [axis, spread, energy] of reflections) {
      const t = sin(a - axis) / spread;
      pupil[i] += ripple * energy * (exp(-t * t) + .28 * exp(-.071 * t * t));
    }
  }

  for (let j = 0, p = 0; j < height; j++) {
    const y = (j + top + .5 - cy) / r;
    for (let i = 0; i < width; i++, p += 4) {
      const x = (i + left + .5 - cx) / r;
      const d2 = x * x + y * y;
      if (d2 >= 1) continue;
      // Signed offset from the curved limb (zero along the entire arc),
      // and distance along its tangent, both measured in lunar radii.
      const gap = nx * x + ny * y + .5 * d2;
      const along = nx * y - ny * x;
      const k = floor((along + .5) * count);
      const phase = atan2(y, x) * count / (2 * Math.PI);
      const bin = floor(phase), f = phase - bin;
      const low = pupil[bin & mask], high = pupil[(bin + 1) & mask];
      const ray = low + (high - low) * f;
      const visibility = .11 + .89 * clamp(.74 + gap * 7);
      const fade = (1 - d2) ** 2;
      const falloff = 1 / (1 + d2 * 18 + 19 * gap * gap);
      const glint = .0063 / (.00023 + d2) * (.47 + .53 * visibility);
      const aperture = ray * falloff * (.54 + .46 * visibility);
      let direct = glint;
      let spill = visibility * (2.03 * falloff + .27 / (1 + d2 * 4));
      spill += .34 * falloff + .59 * ray * falloff;
      // The last patch of visible photosphere tapers across the rim, broken
      // into individual beads by intervening peaks on the Moon.
      if (k >= 0 && k < count && Math.abs(gap) < .13) {
        const crescent = max(0, 1 - 13 * along * along);
        const z = gap / (.006 + .48 / r);
        const valley = (gap - .002) / (.007 + .012 * crescent + .26 / r);
        direct += 7 * beads[k] * exp(-z * z) + 3.4 * crescent ** 2 * exp(-valley * valley);
        spill += 1.03 * scatter[k] * exp(-3500 * gap * gap);
        const knot = min(Math.abs(along + .273), Math.abs(along - .307));
        direct += 1.32 * exp(-2110 * (knot * knot + gap * gap));
      }

      // The aperture disperses light a little to either side. Expose each
      // channel separately so the saturated core remains white in all states.
      const red = warning === "both" ? clamp(.5 - 4 * along) : warning === "dump" ? 1 : 0;
      direct *= power * fade;
      spill *= power * fade * (alert ? 1.26 - .21 * red : 1);
      const spectral = power * fade * aperture;
      const far = clamp(d2 * 7);
      const blueRay = .51 * (pupil[(bin + 2) & mask] - ray) * power * fade * falloff;
      const redRay = .54 * (pupil[(bin - 1) & mask] - ray) * power * fade * falloff;
      let exposureR = direct + spill + spectral * (1.26 + .24 * far) + redRay;
      let exposureG = .99 * direct + spill * (alert ? .31 - .238 * red : .51) + 1.46 * spectral;
      let exposureB = .98 * direct + spill * (alert ? .018 : .116) + spectral * (1.48 - .49 * far) + blueRay;
      if (d2 < .38 && along > -.01) {
        // A weak secondary reflection in the lens. The soft, displaced arcs
        // separate towards their outer edge as refraction varies by wavelength.
        const u = nx * x + ny * y + .244;
        const fringe = Math.sqrt(u * u + along * along * 1.14);
        const rim = power * clamp(.09 + along * 9) * .54;
        exposureR += .052 * rim * exp(-1740 * (fringe - .125) ** 2);
        exposureG += .086 * rim * exp(-1610 * (fringe - .115) ** 2);
        exposureB += .109 * rim * exp(-920 * (fringe - .102) ** 2);
      }
      const redChannel = 1 - exp(-exposureR);
      const green = 1 - exp(-exposureG);
      const blue = 1 - exp(-exposureB);
      const peak = max(redChannel, green, blue);
      if (peak < 1 / 510) continue;
      // Preserve transparency when screen blending over the dark disc.
      pixels[p] = 255 * redChannel / peak;
      pixels[p + 1] = 255 * green / peak;
      pixels[p + 2] = 255 * blue / peak;
      pixels[p + 3] = 255 * peak;
    }
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (reduced) {
    ctx.putImageData(plate, left, top);
    return;
  }
  const tile = document.createElement("canvas");
  tile.width = width;
  tile.height = height;
  const backing = tile.getContext("2d");
  if (!backing) {
    ctx.putImageData(plate, left, top);
    return;
  }
  backing.putImageData(plate, 0, 0);
  function update(seconds) {
    const t = seconds * (alert ? 1.28 : .87);
    const shimmer = .045 * sin(1.7 * t) + .025 * cos(3.1 * t) + .014 * sin(4.7 * t);
    ctx.save();
    ctx.clearRect(left - 2, top - 2, width + 4, height + 4);
    ctx.drawImage(tile, left, top);
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = .10 + shimmer + (alert ? .08 * (1 + cos(t)) : 0);
    const slip = (.004 * sin(t) + .002 * sin(2.1 * t)) * r;
    ctx.translate(-ny * slip, nx * slip);
    ctx.drawImage(tile, left, top);
    ctx.restore();
  }
  update(0);
  return update;
};
