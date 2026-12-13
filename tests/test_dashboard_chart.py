"""Exercise the shipped SVG forecast and cursor in Node without a browser or network."""

import shutil
import subprocess
from importlib import resources

import pytest

NODE = shutil.which("node")
SCRIPT = resources.files("candle.report").joinpath("templates", "dashboard.js")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = """
const assert = require("node:assert/strict");
function node(dataset = {}) {
  return {dataset, children:[], attrs:{}, style:{}, querySelector(){},
    classList:{toggle(){}}, matches:()=>true, getBoundingClientRect:()=>({left:0}),
    appendChild(el){this.children.push(el)}, append(...els){this.children.push(...els)},
    replaceChildren(...els){this.children=els}, addEventListener(k,fn){this[k]=fn},
    setAttribute(k,v){this.attrs[k]=v}, getAttribute(k){return this.attrs[k]}};
}
const tip = Object.assign(node(), {offsetWidth:152, offsetHeight:87});
const svg = Object.assign(node(), {id:"forecast-chart", clientWidth:330, clientHeight:225,
  parentNode:{querySelector:()=>tip}});
const origin = "2026-12-12T00:00:00Z", t = Date.parse(origin)/1000;
const samples = [[t-14400,99980],[t-10800,99999],[t-3600,99990],[t,100000]];
const projection = Array.from({length:8}, (_,n)=>[100000-500*n,100000+100*n,100000+600*n]);
const json = value=>({textContent:JSON.stringify(value)});
const nodes = {"price-series":json({"7D":samples,"30D":samples}), projection:json(projection),
  "site-config":json({origin}), "forecast-end":node(), "forecast-chart":svg,
  "price-history":{...node(),parentNode:node()}};
const buttons = ["1","7"].map(days=>node({days}));
const cards = buttons.map(b=>node({outlook:b.dataset.days,available:"true",
  target:new Date((t+b.dataset.days*86400)*1000).toISOString()}));
const doc = {createElementNS:()=>node(),createElement:()=>node(),getElementById:key=>nodes[key],
  querySelector:()=>node(),addEventListener(){},
  querySelectorAll:s=>({"[data-days]":buttons,"[data-outlook]":cards}[s]||[])};
const source = require("node:fs").readFileSync(process.argv[1],"utf8");
new Function("document","window","location","setInterval",source)(doc,node(),new URL("file:///index.html"),()=>{});
const key = key=>svg.keydown({key,preventDefault(){}});
const read = ()=>tip.children.map(el=>el.textContent||el).join(" ");
const marks = name=>svg.children.filter(el=>el.attrs.class?.split(" ").includes(name));
"""


def run_chart(checks):
    out = subprocess.run([NODE, "-e", HARNESS + checks, str(SCRIPT)], capture_output=True, text=True, timeout=10)
    assert out.returncode == 0, out.stderr


def test_horizon_switches_without_bridging_missing_hours_or_forecasts():
    run_chart("""
      assert.equal(marks("trace").length, 2);
      assert.deepEqual(marks("price-tag").map(tag=>tag.children.at(-1).textContent),
                       ["$100,600", "$100,100", "$99,500"]);
      svg.focus();
      assert(read().includes("Median $100,100"));
      key("ArrowLeft");
      assert(read().includes("$100,000.00"));
      svg.clientWidth = 720;
      buttons[1].click();
      key("End");
      assert(read().includes("Median $100,700"));
      key("ArrowLeft");
      assert(read().includes("Interpolated median $100,600"));
      cards[1].dataset.available = "false";
      buttons[1].click();
      assert.equal(marks("price-tag").length,0);
      key("End");
      assert(read().includes("$100,000.00"));
    """)


def test_touch_and_keyboard_keep_readout_in_bounds_and_allow_dismissal():
    run_chart("""
      for (const x of [0,165,330]) {
        svg.pointerdown({clientX:x,pointerType:"touch"});
        svg.pointerleave({pointerType:"touch"});
        assert(!tip.hidden);
        assert.equal(marks("crosshair")[0].attrs.visibility,"visible");
        const left = parseFloat(tip.style.left), top = parseFloat(tip.style.top);
        assert(left>=0 && left+tip.offsetWidth<=svg.clientWidth);
        assert(top>=0 && top+tip.offsetHeight<=svg.clientHeight);
      }
      assert(read().includes("80% range $99,500 – $100,600"));
      svg.pointercancel();
      assert(tip.hidden);
      key("Home");
      assert(read().includes("$99,980.00"));
      key("Escape");
      assert(tip.hidden);
      assert.equal(marks("crosshair")[0].attrs.visibility,"hidden");
    """)
