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

  // Keep the line and its projected contour texture inside the same set of
  // uninterrupted hourly closes. Even the background must not fill a missing hour.
  function ridge(segment, id, peak, base, mobile) {
    if (segment.length === 1) {
      const [x,y] = segment[0];
      return `<circle cx="${x}" cy="${y}" r="2" fill="var(--accent)"/>`;
    }
    const line = path(segment);
    const ground = `${line}V${base}H${segment[0][0]}Z`;
    const count = mobile ? 21 : 40;
    let contours = "";
    for (let i=1; i<=count; i++) {
      const z = (i/count)**1.19;
      const row = segment.map(([x,y]) => [x + (x-peak)*z*.15, y + (base-y)*z]);
      contours += `<path d="${path(row)}" stroke-opacity="${.5*(1-z)**1.5}"/>`;
    }
    // The price line always contains every close. Thin only the decorative mesh.
    const step = Math.max(1,Math.ceil(segment.length/180));
    const mesh = segment.filter((_,i) => i%step === 0).map(([x,y]) => path([[x,y],[x+(x-peak)*.15,base]])).join("");
    return `<defs><clipPath id="${id}"><path d="${ground}"/></clipPath></defs>
      <path d="${ground}" fill="url(#terrain-fill)"/>
      <g clip-path="url(#${id})" fill="none" stroke="#f4b275" stroke-width=".72">
        ${contours}<path d="${mesh}" stroke-opacity=".14"/>
      </g>
      <g fill="none" stroke-linecap="round" stroke-linejoin="round">
        <path class="glow" d="${line}" stroke="#f28c3e" stroke-width="${mobile?8:15}" opacity=".42" style="filter:blur(${mobile?8:15}px)"/>
        <path class="glow" d="${line}" stroke="#ffab63" stroke-width="${mobile?3:5}" opacity=".86" style="filter:blur(3px)"/>
        <path class="ridge" d="${line}" stroke="url(#terrain-hot)" stroke-width="${mobile?1.8:2.6}"/>
      </g>`;
  }

  function marker(x, y, value, mobile) {
    return `<g transform="translate(${x} ${y})">
      <ellipse opacity=".78" fill="url(#terrain-sun)" rx="${mobile?43:140}" ry="${mobile?43:120}"/>
      <g stroke="var(--accent)" fill="none" stroke-width=".9">
        <circle r="${mobile?13:22}" opacity=".65"/>
        <circle r="${mobile?26:49}" stroke-dasharray="2 4" opacity=".68" class="orbit"/>
        <circle r="${mobile?50:80}" stroke-dasharray="68 19 18 31" opacity=".4" class="orbit"/>
        <circle r="${mobile?72:118}" opacity=".2"/>
      </g>
      <circle r="${mobile?8:12}" fill="#ffb762"/>
      <circle r="${mobile?4:6}" fill="#fff9e6"/>
      ${mobile?"":`<rect x="13" y="-13" width="78" height="26" rx="4" fill="#192946"/>
        <text class="latest" x="52" y="4" text-anchor="middle">${price.format(value)}</text>`}
    </g>`;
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
    const top = mobile ? 30 : 43, base = height-30, bottom = base-(mobile?30:38);
    const right = width - (mobile?27:Math.max(96,width*.073));
    const prices = samples.map(s=>s[1]);
    const high = Math.max(...prices), low = Math.min(...prices);
    const span = Math.max(high-low,high*.001,1);
    const x = t => 4 + (t-start)/(end-start)*(right-4);
    const y = p => top + (.5+((high+low)/2-p)/span)*(bottom-top);
    points = samples.map(([t,p])=>[x(t),y(p)]);

    const peak = x(samples[prices.indexOf(high)][0]);
    const [lastX,lastY] = points.at(-1);
    let markup = `<defs>
      <linearGradient id="terrain-fill" x2="0" y2="1">
        <stop stop-color="#ffc486" stop-opacity=".34"/><stop offset=".38" stop-color="#ff9955" stop-opacity=".27"/><stop offset="1" stop-color="#559eff" stop-opacity="0"/>
      </linearGradient>
      <linearGradient id="terrain-hot" x2="0" y2="${bottom}" gradientUnits="userSpaceOnUse" y1="${top}">
        <stop stop-color="#ffe3b7"/><stop offset=".7" stop-color="#ffad67"/><stop offset="1" stop-color="#ffbc70"/>
      </linearGradient>
      <radialGradient id="terrain-sun">
        <stop stop-color="#fff3de" stop-opacity=".85"/><stop offset=".07" stop-color="#ffbf7d" stop-opacity=".55"/>
        <stop offset=".32" stop-color="#f9954b" stop-opacity=".18"/><stop offset="1" stop-color="#609eff" stop-opacity="0"/>
      </radialGradient>
      <clipPath id="terrain-sky"><rect width="${width}" height="${base}"/></clipPath>
    </defs>
    <g clip-path="url(#terrain-sky)">
      <ellipse cx="${peak}" cy="${top+40}" rx="${width*.42}" ry="${height}" fill="url(#terrain-sun)" opacity=".18"/>
      <ellipse cx="${lastX}" cy="${lastY}" rx="${width*.37}" ry="${height*.8}" fill="url(#terrain-sun)" opacity=".55"/>`;
    if (!mobile) {
      const unit = 10**Math.floor(Math.log10(span/5));
      const step = Math.max(1,[1,1.5,2,2.5,3,4,5,6,8,10].find(n=>n*unit>=span/5)*unit);
      for (let p=Math.ceil(low/step)*step;p<=high;p+=step) {
        if (Math.abs(y(p)-lastY) <= 19) continue;
        markup += `<path d="M0 ${y(p)}H${right+12}" stroke="var(--dim)" stroke-opacity=".2" stroke-dasharray="2 4"/>
          <text x="${right+22}" y="${y(p)+4}">${price.format(p)}</text>`;
      }
    }
    const tick = {"24H":4,"7D":24,"30D":120}[period];
    const minor = {"24H":1,"7D":mobile?3:1,"30D":mobile?12:6}[period];
    let axis = "";
    for (let i=0;i<=hours[period];i+=minor) {
      const t = end-i*3600, tx = x(t);
      if (i%tick===0) {
        markup += `<path d="M${tx} 12V${base}" stroke="var(--dim)" stroke-opacity=".15" stroke-dasharray="2 6"/>`;
        if (tx>25 && (!mobile || i%(2*tick)===0)) {
          const label = (period==="24H"?clock:date).format(t*1000).toUpperCase();
          axis += `<text x="${tx}" y="${height-8}" text-anchor="middle" class="${i===0?"latest":""}">${label}</text>`;
        }
      }
      markup += `<path d="M${tx} ${base}v${i%tick===0?-9:-3}" stroke="var(--ink)" stroke-opacity="${i%tick===0 ? .45 : .23}"/>`;
    }
    let first = 0;
    for (let i=1;i<=samples.length;i++) {
      if (i<samples.length && samples[i][0]-samples[i-1][0]===3600) continue;
      markup += ridge(points.slice(first,i),"terrain-segment-"+first,peak,base,mobile);
      first = i;
    }
    markup += marker(lastX,lastY,prices.at(-1),mobile);
    if (low!==high) {
      for (const [value,sign] of [[high,-1],[low,1]]) {
        const [a,b] = points[prices.indexOf(value)];
        const labelX = Math.max(34,Math.min(width-34,a));
        markup += `<circle cx="${a}" cy="${b}" r="3.5" stroke="#081630" stroke-width="1.5" fill="var(--ink)"/>
          <path d="M${a} ${b+sign*5}L${labelX} ${b+sign*13}" stroke="var(--ink)"/>
          <text class="extreme" x="${labelX}" y="${b+sign*20+3.5}" text-anchor="middle">${price.format(value)}</text>`;
      }
    }
    svg.innerHTML = markup+`</g>${axis}
      <g class="terrain-cursor" visibility="hidden" pointer-events="none">
        <line y1="4" y2="${base}" stroke="var(--ink)" stroke-dasharray="3 3"/>
        <circle r="5" fill="var(--ink)" stroke="#081630" stroke-width="2"/>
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
