/* Baily's beads and lens scatter, in units of the lunar radius. */
(function () {
  "use strict";

  window.CandleDiamond = function (canvas, state) {
    const {angle, activity, pressure, warning, reduced} = state;
    const r = canvas.width / 4;
    const ctx = canvas.getContext("2d");
    if (!ctx || !r) return () => {};
    const nx = Math.cos(angle), ny = Math.sin(angle);
    const x = nx * 1.012, y = ny * 1.012;
    const alert = warning !== "none";
    const red = warning === "dump", dual = warning === "both";
    const glow = red ? "#ff3323" : dual ? "#ff562a" : alert ? "#ff960e" : "#ff822c";
    const light = red ? "#ff6136" : alert ? "#ffb428" : "#ffc243";
    const hot = red ? "#ffb482" : "#ffedb0";
    const spread = .94 + .22 * activity + (alert ? .1 : 0);

    // A steep central peak with long, soft wings. The outermost stop is
    // transparent in the same hue, so even the faintest scatter stays warm.
    function bloom(cx, cy, width, height, rotation, color, strength) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rotation);
      ctx.scale(width, height);
      const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
      g.addColorStop(0, color);
      g.addColorStop(.14, color + "c0");
      g.addColorStop(.34, color + "70");
      g.addColorStop(.64, color + "24");
      g.addColorStop(1, color + "00");
      ctx.fillStyle = g;
      ctx.globalAlpha = strength;
      ctx.fillRect(-1, -1, 2, 2);
      ctx.restore();
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.setTransform(r, 0, 0, r, 2*r, 2*r);
    ctx.globalCompositeOperation = "lighter";

    // The Moon blocks scattered sunlight, but not reflections inside the lens.
    ctx.save();
    ctx.beginPath();
    ctx.rect(-2, -2, 4, 4);
    ctx.arc(0, 0, 1, 0, Math.PI * 2);
    ctx.clip("evenodd");
    bloom(1.08*nx, 1.08*ny, 1.04*spread, 1.14*spread, angle, glow, .79);
    bloom(x, y, .53*spread, .67*spread, angle, light, .59);
    bloom(x, y, .31, .38, angle, hot, .57);
    ctx.restore();

    // A faint image of the aperture along the optical axis. Offset the
    // blue and copper rims slightly to separate the two wavelengths.
    for (const [d, size, color, opacity] of [
      [.71, .079, "#77c7ff", .021], [.701, .079, "#ff8858", .023],
      [-1.35, .132, "#79cbff", .016], [-1.364, .132, glow, .018]
    ]) {
      const ghost = ctx.createRadialGradient(d*nx, d*ny, 0, d*nx, d*ny, size);
      ghost.addColorStop(0, color + "20");
      ghost.addColorStop(.71, color + "58");
      ghost.addColorStop(.88, color);
      ghost.addColorStop(1, color + "00");
      ctx.globalAlpha = opacity;
      ctx.fillStyle = ghost;
      ctx.fillRect(d*nx-size, d*ny-size, size*2, size*2);
    }
    ctx.globalAlpha = 1;

    // Light passing through an irregular chain of valleys at the limb.
    let seed = 729;
    const random = () => (seed = seed*16807 % 2147483647) / 2147483647;
    for (let i = 0; i < 58; i++) {
      const offset = (random()-.5)*.76;
      const a = angle + offset;
      const size = .002 + .015 * random()**3;
      const power = (1 - Math.abs(offset)*1.25) * (.5 + random()*.5);
      const bx = Math.cos(a)*.998, by = Math.sin(a)*.998;
      bloom(bx, by, size*3.3, size*5.5, a, glow, power*.75);
      bloom(bx, by, size*1.24, size*2.2, a, "#ffffea", power);
    }
    bloom(x, y, .48*spread, .54*spread, angle, glow, .74);
    bloom(x, y, .25, .29, angle, light, .68);
    bloom(x, y, .125, .174, angle, hot, .74);
    for (let i = 0; i < 6; i++) {
      const a = .19 + i*Math.PI/6;
      bloom(x, y, .13 + random()*.21, .004 + random()*.006, a, hot, .14);
    }

    // Fade the widest scattering before it meets the square tile boundary.
    const fade = ctx.createRadialGradient(0, 0, 1.77, 0, 0, 2);
    fade.addColorStop(0, "#fff");
    fade.addColorStop(1, "#fff0");
    ctx.globalCompositeOperation = "destination-in";
    ctx.fillStyle = fade;
    ctx.fillRect(-2, -2, 4, 4);

    // Keep the static optics, restoring just the narrow band that shimmers.
    const left = Math.max(0, Math.floor((2+x-1.28)*r));
    const top = Math.max(0, Math.floor((2+y-.42)*r));
    const band = document.createElement("canvas");
    band.width = Math.min(canvas.width-left, Math.ceil(2.56*r)+2);
    band.height = Math.min(canvas.height-top, Math.ceil(.84*r)+2);
    band.getContext("2d").drawImage(canvas, -left, -top);
    ctx.restore();

    function update(t) {
      const pulse = alert ? .5 + .5*Math.cos(t*2.6) : 0;
      const shimmer = .035*Math.sin(t*1.7) + .014*Math.sin(t*4.1);
      const reach = .91 + .06*activity + shimmer + .045*pulse;
      ctx.save();
      ctx.clearRect(left, top, band.width, band.height);
      ctx.drawImage(band, left, top);
      ctx.setTransform(r, 0, 0, r, (2+x)*r, (2+y)*r);
      ctx.globalCompositeOperation = "lighter";
      if (alert) bloom(0, 0, .4, .39, angle, dual ? "#ff3628" : glow, .2+.31*pulse);
      bloom(0, 0, .086, .117, angle, "#fffde9", .89+shimmer);
      // Anamorphic streaks stay horizontal as the source moves around the rim.
      bloom(.036*pressure, .005, 1.18*reach, .014, 0, glow, .44+shimmer);
      bloom(-.12, -.005, .81*reach, .005, 0, "#98ccff", .083);
      bloom(0, 0, .63*reach, .049, 0, light, .36+.14*pulse);
      bloom(0, 0, .55*reach, .012, 0, light, .81+shimmer);
      bloom(0, 0, .26*reach, .005, 0, "#fff8d8", .97);
      ctx.restore();
    }
    update(0);
    return reduced ? () => {} : update;
  };
})();
