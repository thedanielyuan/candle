"""The price landscape uses completed hours even if the streamed quote changes."""

import shutil
import subprocess
from datetime import datetime
from importlib import resources

import pytest

from candle.report import fmt
from candle.report.render import _environment


def test_history_names_the_snapshot_exchange_and_reuses_the_market_series():
    html = _environment().get_template("terrain.html.j2").render(
        market={"exchange": "Bitstamp BTC/USD", "as_of": "2026-12-13T14:00:00Z"},
        fmt=fmt, utc=datetime.fromisoformat,
    )
    assert "Bitstamp BTC/USD" in html and "13 Dec, 14:00 UTC" in html
    assert '<script' not in html and "data-live" not in html
    assert 'data-terrain-period="7D" aria-controls="terrain-chart" aria-pressed="true"' in html
    assert 'data-terrain-period="24H"' in html and 'data-terrain-period="30D"' in html


def test_history_cursor_switches_periods_and_preserves_gaps():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = resources.files("candle.report").joinpath("templates", "terrain.js")
    harness = """
const assert = require("node:assert/strict");
function element(dataset={}) {
  return {dataset, style:{}, addEventListener(k,f){this[k]=f}, setAttribute(k,v){this[k]=v},
          replaceChildren(){}, matches:()=>true, getBoundingClientRect:()=>({left:0})};
}
const closeTime="2026-12-13T14:00:00Z", t=Date.parse(closeTime)/1000;
const closes=[[t-14400,101000],[t-10800,102000],[t-3600,99000],[t,100000.55]];
const data={"7D":[...closes,[t+3600,105000]], "24H":[[t-3600,100000.55],closes.at(-1)], "30D":[]};
const buttons=["24H","7D","30D"].map(terrainPeriod=>element({terrainPeriod}));
const details=element(), win=element();
const figure={dataset:{closeTime},querySelectorAll:()=>buttons,closest:()=>details};
const tip={style:{},offsetWidth:140,offsetHeight:60};
const cursor={...element(),querySelector:()=>element()};
const svg={...element(),closest:()=>figure,querySelector:()=>cursor,clientWidth:320,clientHeight:170};
const nodes={"price-series":{textContent:JSON.stringify(data)},"terrain-chart":svg,"terrain-tip":tip};
const doc={...element(),getElementById:id=>nodes[id]};
new Function("document","window",require("node:fs").readFileSync(process.argv[1],"utf8"))(doc,win);
assert.equal(svg.innerHTML,undefined);
details.open=true;
details.toggle();
assert.equal(svg.innerHTML.match(/class="ridge"/g).length,2);
assert.equal(svg.innerHTML.match(/clipPath id="terrain-segment/g).length,2);
assert(!svg.innerHTML.includes("$105,000"));
svg.focus();
assert(tip.innerHTML.includes("$100,000.55"));
const key=key=>svg.keydown({key,preventDefault(){}});
key("Home");
assert(tip.innerHTML.includes("$101,000.00"));
key("ArrowRight");
assert(tip.innerHTML.includes("$102,000.00"));
key("Escape");
assert(tip.hidden);
svg.pointerdown({pointerType:"touch",clientX:320});
svg.pointerleave({pointerType:"touch"});
assert(!tip.hidden && parseFloat(tip.style.left)+tip.offsetWidth<=svg.clientWidth);
svg.pointercancel();
assert(tip.hidden);
details.open=false;
details.toggle();
svg.clientWidth=1440;
details.open=true;
details.toggle();
assert(svg.innerHTML.includes('width="1440"'));
svg.clientWidth=1220;
win.resize();
assert(svg.innerHTML.includes('width="1220"'));
buttons[0].click();
assert.equal(buttons[0]["aria-pressed"],"true");
assert(!/NaN|Infinity/.test(svg.innerHTML));
assert(svg.innerHTML.includes("$100,001"));
buttons[2].click();
key("End");
assert(tip.hidden && svg.innerHTML.includes("Not enough hourly closes"));
"""
    result = subprocess.run([node, "-e", harness, str(script)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
