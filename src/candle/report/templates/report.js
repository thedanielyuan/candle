(function () {
  "use strict";

  // ---- Local time next to every UTC time of day ------------------------------------
  var dayFmt = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric", month: "short" });
  var timeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" });
  document.querySelectorAll("time[data-local]").forEach(function (el) {
    var t = new Date(el.getAttribute("datetime"));
    if (isNaN(t.getTime()) || t.getTimezoneOffset() === 0) return;
    var sameDay = t.getUTCDate() === t.getDate() && t.getUTCMonth() === t.getMonth();
    var span = document.createElement("span");
    span.className = "local";
    span.textContent = " (" + (sameDay ? "" : dayFmt.format(t) + ", ") + timeFmt.format(t) + " your time)";
    el.appendChild(span);
  });

  // ---- Crosshair and tooltip for every chart ---------------------------------------
  // Each figure names a JSON payload: points in order along one axis, each with a
  // position f (0..1 of the plot box), a title, rows [value, label, key?] and dots
  // [position on the other axis, css class].
  function nearest(points, f) {
    var lo = 0, hi = points.length - 1;
    while (hi - lo > 1) {
      var mid = (lo + hi) >> 1;
      if (points[mid].f < f) lo = mid; else hi = mid;
    }
    return Math.abs(points[lo].f - f) <= Math.abs(points[hi].f - f) ? lo : hi;
  }

  function fillTip(tip, point) {
    tip.textContent = "";
    var title = document.createElement("div");
    title.className = "tip-title";
    title.textContent = point.title;
    tip.appendChild(title);
    point.rows.forEach(function (row) {
      var line = document.createElement("div");
      line.className = "tip-row";
      if (row[2]) {
        var key = document.createElement("span");
        key.className = "tip-key sw-line " + row[2];
        line.appendChild(key);
      }
      var value = document.createElement("b");
      value.textContent = row[0];
      var label = document.createElement("span");
      label.textContent = row[1];
      line.appendChild(value);
      line.appendChild(label);
      tip.appendChild(line);
    });
  }

  function attach(svg, data, tip, fig) {
    var box = svg.getAttribute("data-plot").split(" ").map(Number);
    var x0 = box[0], y0 = box[1], x1 = box[2], y1 = box[3];
    var horizontal = data.axis === "x";
    var points = data.points;
    var xhair = svg.querySelector(".xhair");
    var dots = svg.querySelectorAll(".hdot");
    var current = -1;

    function toSvg(clientX, clientY) {
      var p = svg.createSVGPoint();
      p.x = clientX;
      p.y = clientY;
      return p.matrixTransform(svg.getScreenCTM().inverse());
    }
    function toClient(x, y) {
      var m = svg.getScreenCTM();
      return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
    }
    function hide() {
      current = -1;
      svg.classList.remove("is-active");
      tip.hidden = true;
    }
    function show(i) {
      current = i;
      var point = points[i];
      var px = horizontal ? x0 + point.f * (x1 - x0) : x0;
      var py = horizontal ? y0 : y0 + point.f * (y1 - y0);
      if (xhair) {
        if (horizontal) {
          xhair.setAttribute("x1", px); xhair.setAttribute("x2", px);
          xhair.setAttribute("y1", y0); xhair.setAttribute("y2", y1);
        } else {
          xhair.setAttribute("x1", x0); xhair.setAttribute("x2", x1);
          xhair.setAttribute("y1", py); xhair.setAttribute("y2", py);
        }
      }
      for (var k = 0; k < dots.length; k++) {
        var dot = point.dots[k];
        if (!dot) { dots[k].setAttribute("class", "hdot"); continue; }
        dots[k].setAttribute("class", "hdot on " + dot[1]);
        if (horizontal) {
          dots[k].setAttribute("cx", px);
          dots[k].setAttribute("cy", y1 - dot[0] * (y1 - y0));
        } else {
          dots[k].setAttribute("cx", x0 + dot[0] * (x1 - x0));
          dots[k].setAttribute("cy", py);
        }
      }
      svg.classList.add("is-active");
      fillTip(tip, point);
      tip.hidden = false;
      var figBox = fig.getBoundingClientRect();
      var anchor = toClient(px, py);
      var left, top;
      var w = tip.offsetWidth, h = tip.offsetHeight;
      var right = fig.clientWidth - w - 6, bottom = fig.clientHeight - h - 6;
      if (horizontal) {
        left = anchor.x - figBox.left + 14;
        if (left > right) left = anchor.x - figBox.left - w - 14;
        top = toClient(px, y0).y - figBox.top;
        // A narrow screen may have no room on either side. Then put the
        // readout above or below the selected dot, clear of the price.
        if (left < 6 && point.dots.length) {
          var y = toClient(px, y1 - point.dots[0][0] * (y1 - y0)).y - figBox.top;
          top = y > h + 20 ? y - h - 14 : y + 14;
        }
      } else {
        left = toClient(x1, py).x - figBox.left - w;
        top = anchor.y - figBox.top + 14;
        if (top > bottom) top = anchor.y - figBox.top - h - 14;
      }
      tip.style.left = Math.max(6, Math.min(right, left)) + "px";
      tip.style.top = Math.max(6, Math.min(bottom, top)) + "px";
    }

    function explore(e) {
      var p = toSvg(e.clientX, e.clientY);
      var f = horizontal ? (p.x - x0) / (x1 - x0) : (p.y - y0) / (y1 - y0);
      if (f < -0.03 || f > 1.03) { hide(); return; }
      var i = nearest(points, f);
      if (i !== current) show(i);
    }
    svg.addEventListener("pointerdown", explore);
    svg.addEventListener("pointermove", explore);
    svg.addEventListener("pointercancel", hide);
    svg.addEventListener("pointerleave", function (e) {
      if (e.pointerType !== "touch") hide();
    });
    document.addEventListener("pointerdown", function (e) {
      if (current >= 0 && !svg.contains(e.target)) hide();
    });
    window.addEventListener("resize", function () {
      if (current >= 0) hide();
    });
    svg.addEventListener("focus", function () {
      if (current < 0 && svg.matches(":focus-visible")) show(points.length - 1);
    });
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", function (e) {
      var i = current < 0 ? points.length - 1 : current;
      var step = e.shiftKey ? 10 : 1;
      var back = horizontal ? "ArrowLeft" : "ArrowUp";
      var fwd = horizontal ? "ArrowRight" : "ArrowDown";
      if (e.key === back) i = Math.max(0, i - step);
      else if (e.key === fwd) i = Math.min(points.length - 1, i + step);
      else if (e.key === "Home") i = 0;
      else if (e.key === "End") i = points.length - 1;
      else if (e.key === "Escape") { hide(); return; }
      else return;
      e.preventDefault();
      show(i);
    });
  }

  document.querySelectorAll("figure[data-hover]").forEach(function (fig) {
    var source = document.getElementById("hover-" + fig.getAttribute("data-hover"));
    var tip = fig.querySelector(".tip");
    if (!source || !tip) return;
    var data = JSON.parse(source.textContent);
    if (!data.points.length) return;
    fig.querySelectorAll("svg.chart-svg").forEach(function (svg) { attach(svg, data, tip, fig); });
  });
})();
