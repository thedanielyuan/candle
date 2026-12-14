/* Only completed hourly closes from the report snapshot feed this chart. */
(function () {
  "use strict";
  const svg = document.getElementById("terrain-chart");
  if (!svg) return;
  const tip = document.getElementById("terrain-tip");
  const figure = svg.closest(".terrain");
  const buttons = figure.querySelectorAll("[data-terrain-period]");
  const series = JSON.parse(document.getElementById("price-series").textContent);
  const end = Date.parse(figure.dataset.closeTime) / 1000;
  const hours = {"24H":24, "7D":168, "30D":720};
  const currency = digits => new Intl.NumberFormat("en-US", {
    style:"currency", currency:"USD", minimumFractionDigits:digits, maximumFractionDigits:digits
  });
  const price = currency(0), exact = currency(2);
  const format = options => new Intl.DateTimeFormat("en-GB", {timeZone:"UTC", ...options});
  const date = format({day:"numeric", month:"short"});
  const clock = format({hour:"2-digit", minute:"2-digit"});
  const path = points => points.map(([x,y],i) => (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1)).join("");
  let period = "7D", samples = [], points = [], current = -1, cursor;

  // Each uninterrupted run owns its filled area. Even the faint edge of a
  // shadow must stop at a missing close. Reuse the original samples verbatim.
  function ridge(segment, id, base, weight) {
    if (segment.length === 1) {
      const [x,y] = segment[0];
      return `<circle cx="${x}" cy="${y}" r="2" fill="var(--accent)"/>`;
    }
    const line = path(segment);
    const ground = `${line}V${base}H${segment[0][0]}Z`;
    return `<defs><clipPath id="${id}"><path d="${ground}"/></clipPath></defs>
      <g class="fill" clip-path="url(#${id})">
        <rect width="100%" height="${base}" fill="url(#terrain-fill)"/>
        <path d="${line}" stroke="var(--accent)" stroke-width="7" stroke-linejoin="round" opacity=".08" fill="none"/>
      </g>
      <path class="ridge" d="${line}" stroke-width="${weight}"/>`;
  }

  function draw() {
    const width = svg.clientWidth, height = svg.clientHeight;
    hide();
    cursor = null;
    points = [];
    svg.replaceChildren();
    if (!width || !height) return;
    const start = end - hours[period]*3600;
    samples = (series[period] || []).filter(([t,p]) => t>=start && t<=end && Number.isFinite(p) && p>0);
    if (samples.length < 2) {
      const message = "Not enough hourly closes for this period.";
      svg.innerHTML = `<text x="50%" y="50%" text-anchor="middle">${message}</text>`;
      svg.setAttribute("aria-label",message);
      return;
    }
    const mobile = width <= 760;
    const prices = samples.map(s=>s[1]);
    const high = Math.max(...prices), low = Math.min(...prices);
    const span = Math.max(high-low,high*.001,1);
    const top = 34, base = height-29, bottom = base-31;
    const digits = price.format(high).length;
    const tag = 14 + digits*(mobile?6.8:7.4);
    const right = width - tag - (mobile?9:16);
    const x = t => 6 + (t-start)/(end-start)*(right-6);
    const y = p => top + (.5+((high+low)/2-p)/span)*(bottom-top);
    points = samples.map(([t,p])=>[x(t),y(p)]);

    const [lastX,lastY] = points.at(-1);
    let markup = `<defs>
      <linearGradient id="terrain-fill" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${top}" y2="${base}">
        <stop stop-color="var(--accent)" stop-opacity=".24"/>
        <stop offset="1" stop-color="var(--accent)" stop-opacity=".01"/>
      </linearGradient>
      <clipPath id="terrain-sky"><rect width="${width}" height="${base}"/></clipPath>
    </defs>
    <g clip-path="url(#terrain-sky)">`;
    // Leave room for the last price on the scale, even on a small phone.
    const rough = span / (mobile ? 3 : 5);
    const unit = 10**Math.floor(Math.log10(rough));
    const step = Math.max(1,[1,1.5,2,2.5,3,4,5,6,8,10].find(n=>n*unit>=rough)*unit);
    const labelX = width - tag/2;
    for (let p=Math.ceil(low/step)*step;p<=high;p+=step) {
      if (Math.abs(y(p)-lastY) <= 22) continue;
      markup += `<path d="M6 ${y(p)}H${right}" class="rule"/>
        <text x="${labelX}" y="${y(p)+4}" text-anchor="middle">${price.format(p)}</text>`;
    }
    const tick = {"24H":4,"7D":24,"30D":120}[period];
    const skip = (right-6)*tick/hours[period] < 64 ? 2 : 1;
    let axis = "";
    for (let i=0;i<=hours[period];i+=tick) {
      const t = end-i*3600, tx = x(t);
      markup += `<path d="M${tx} 10V${base}" class="interval"/>`;
      // On narrow plots preserve both end dates and thin only the interior labels.
      if (i !== hours[period] && (i % (skip*tick) || hours[period]-i < skip*tick)) continue;
      const label = (period==="24H"?clock:date).format(t*1000);
      const anchor = tx < 28 ? "start" : "middle";
      axis += `<text x="${tx}" y="${height-7}" text-anchor="${anchor}">${label}</text>`;
    }
    const weight = samples.length > right ? 1.45 : mobile ? 1.85 : 2.25;
    let first = 0;
    for (let i=1;i<=samples.length;i++) {
      if (i<samples.length && samples[i][0]-samples[i-1][0]===3600) continue;
      markup += ridge(points.slice(first,i),"terrain-segment-"+first,base,weight);
      first = i;
    }
    if (low!==high) {
      for (const [value,sign] of [[high,-1],[low,1]]) {
        const [a,b] = points[prices.indexOf(value)];
        const label = (sign<0?"High ":"Low ") + price.format(value);
        const half = label.length*(mobile?3.4:3.7);
        const tx = Math.max(half,Math.min(right-half,a));
        markup += `<circle cx="${a}" cy="${b}" r="3.4" stroke="var(--bg)" stroke-width="1.5" fill="var(--ink)"/>
          <path d="M${a} ${b+sign*5}L${tx} ${b+sign*14}" stroke="var(--dim)" opacity=".75"/>
          <text class="extreme" x="${tx}" y="${b+sign*22+3.5}" text-anchor="middle">${label}</text>`;
      }
    }
    markup += `<g transform="translate(${lastX} ${lastY})">
      <circle r="8" fill="var(--accent)" fill-opacity=".18"/>
      <circle r="4.5" fill="var(--accent)" stroke="var(--bg)" stroke-width="1.5"/>
    </g>
    <rect x="${width-tag}" y="${lastY-12}" width="${tag}" height="24" rx="4" fill="var(--accent)" fill-opacity=".12"/>
    <text class="latest" x="${labelX}" y="${lastY+4}" text-anchor="middle">${price.format(prices.at(-1))}</text>`;
    svg.innerHTML = markup+`</g>${axis}
      <g class="terrain-cursor" visibility="hidden" pointer-events="none">
        <line y1="4" y2="${base}" stroke="var(--ink)" stroke-dasharray="3 3"/>
        <circle r="5" fill="var(--ink)" stroke="var(--bg)" stroke-width="2"/>
      </g>`;
    cursor = svg.querySelector(".terrain-cursor");
    svg.setAttribute("aria-label",`${period} Bitcoin hourly closes. ${samples.length} observations from ${price.format(low)} to ${price.format(high)}. Use arrow keys to explore.`);
  }

  function hide() {
    if (cursor) cursor.setAttribute("visibility","hidden");
    tip.hidden = true;
    current = -1;
  }
  function show(index) {
    if (!cursor) return;
    current = Math.max(0,Math.min(index,points.length-1));
    const [x,y] = points[current], [t,p] = samples[current];
    cursor.setAttribute("visibility","visible");
    cursor.setAttribute("transform",`translate(${x} 0)`);
    cursor.querySelector("circle").setAttribute("cy",y);
    tip.innerHTML = `${date.format(t*1000)} · ${clock.format(t*1000)} UTC<b>${exact.format(p)}</b>`;
    tip.hidden = false;
    const left = x<svg.clientWidth/2 ? x+12 : x-tip.offsetWidth-12;
    tip.style.left = Math.max(0,Math.min(svg.clientWidth-tip.offsetWidth,left))+"px";
    tip.style.top = (y<svg.clientHeight/2 ? svg.clientHeight-tip.offsetHeight-20 : 5)+"px";
  }
  function probe(event) {
    if (!points.length) return;
    const x = event.clientX-svg.getBoundingClientRect().left;
    let i=0;
    while (i+1<points.length && (points[i][0]+points[i+1][0])/2<x) i++;
    if (i!==current) show(i);
  }
  for (const button of buttons) button.addEventListener("click",()=>{
    period = button.dataset.terrainPeriod;
    for (const other of buttons) other.setAttribute("aria-pressed",String(button===other));
    draw();
  });
  svg.addEventListener("pointermove",probe);
  svg.addEventListener("pointerdown",probe);
  svg.addEventListener("pointerleave",e=>{ if (e.pointerType!=="touch") hide(); });
  svg.addEventListener("pointercancel",hide);
  svg.addEventListener("blur",hide);
  svg.addEventListener("focus",()=>{ if (svg.matches(":focus-visible")) show(points.length-1); });
  svg.addEventListener("keydown",e=>{
    if (e.key==="Escape") return hide();
    const keys = {Home:0, End:points.length-1, ArrowLeft:current<0?points.length-1:current-1, ArrowRight:current+1};
    if (Object.hasOwn(keys,e.key)) { e.preventDefault(); show(keys[e.key]); }
  });
  document.addEventListener("pointerdown",e=>{ if (current>=0 && !svg.contains(e.target)) hide(); });
  const disclosure = figure.closest?.("details");
  if (disclosure) disclosure.addEventListener("toggle", () => disclosure.open ? draw() : hide());
  if (!disclosure || disclosure.open) draw();
  if (window.ResizeObserver) new ResizeObserver(draw).observe(svg);
  else {
    window.addEventListener("resize",draw);
    window.addEventListener("hashchange",draw);
  }
})();
