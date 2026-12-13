"""The dashboard's quote hero follows the stream without creating its own requests."""
from datetime import datetime
from importlib import resources
import json
import shutil
import subprocess

import pytest

from candle.report import fmt
from candle.report.render import _environment
from tests.helpers_report import parse_html


@pytest.mark.parametrize(("value", "expected"), [
    (47883.74, "data-live-price>$47,883<span>.74</span>"),
    (102345.6, "data-live-price data-wide>$102,345<span>.60</span>"),
])
def test_saved_quote_uses_cents_and_marks_the_source_and_time_without_javascript(value, expected):
    html = _environment().get_template("quote.html.j2").render(
        config={"spotPrice": value}, market={"change_24h": None},
        price={"time": {"iso": "2026-12-13T14:01:02Z"}, "source": "Binance BTCUSDT live ticker"},
        fmt=fmt, utc=datetime.fromisoformat,
    )
    parsed = parse_html("<!DOCTYPE html>" + html)
    assert expected in html
    assert "BTC-USD" in parsed.text and "Binance BTCUSDT" in parsed.text
    assert "As of" in parsed.text and "13 Dec, 14:01 UTC" in parsed.text
    assert "live ticker" not in parsed.text and "data-live-change hidden" in html
    for attr in ("data-live-price", "data-live-change", "data-live-source", "data-live-status"):
        assert html.count(attr) == 1
    assert "data-taker-flow" not in html
    assert '<svg class="spot-token"' in html
    assert 'data-trade-bars' in html and '<i ' not in html


def test_price_and_rolling_taker_volume_follow_only_the_active_trade_sequence():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = resources.files("candle.report").joinpath("templates", "quote.js").read_text(encoding="utf-8")
    harness = """
const assert = require("node:assert/strict");
const price = {textContent:"$42,123.08", childElementCount:0, dataset:{},
  toggleAttribute(k,v){this[k]=v},
  replaceChildren(dollars,cents){this.cents=cents.textContent;this.childElementCount=1;
                                this.textContent=dollars+this.cents;}};
let live=true;
const flow={}, status={classList:{contains:()=>live}};
const bars = {children:[], get childElementCount(){return this.children.length;},
              appendChild(child){this.children.push(child); return child;},
              replaceChildren(){this.children=[];}};
const hero = {querySelector:query=>({
  "[data-live-price]":price, "[data-live-status]":status, "[data-trade-bars]":bars
})[query]};
const events = {};
const document = {querySelector:query=>({".spot-hero":hero, "[data-taker-flow]":flow})[query],
                  createElement:()=>({style:{},dataset:{}}),
                  addEventListener:(type,handler)=>events[type]=handler};
let paint;
const window = {addEventListener:document.addEventListener,
                requestAnimationFrame(fn){assert(!paint); paint=fn; return 1;},
                cancelAnimationFrame(){paint=null;}};
function frame(){const fn=paint;paint=null;fn()}
let refresh, now = Date.now(), id=0;
class MutationObserver { constructor(fn){refresh=fn} observe(){} }
const run = new Function("document","window","MutationObserver","Date",script);
run(document,window,MutationObserver,{now:()=>now});
assert.equal(price.textContent,"$42,123.08");
assert.equal(price.cents,".08");
assert.equal(price["data-wide"],false);
function tick(extra={}) {
  events["candle-quote"]({detail:{id:++id,name:"Coinbase",time:now,price:42123+id,
                                 size:1,takerSide:"sell",...extra}});
}
function sell(n){for(let j=0;j<n;j++)tick()}
sell(9);
assert(!flow.textContent);
assert.equal(bars.childElementCount,0); // no animation frame yet
frame();
assert.equal(bars.childElementCount,9);
assert.equal(bars.children[0].dataset.side,"sell");
tick({takerSide:"buy",size:27});
assert.equal(flow.textContent,"Buyers initiated 75% of volume in the last 10 trades.");
assert.equal(price.dataset.tick,"up");
frame();
assert.equal(bars.children[0].style.transform,"scaleY("+Math.sqrt(1/27)+")");
assert.equal(bars.children[9].style.transform,"scaleY(1)");
assert.equal(bars.children[9].dataset.side,"buy");
sell(30);
frame();
assert.equal(bars.childElementCount,14);
assert(bars.children.every(b=>b.dataset.side==="sell"));
assert.equal(flow.textContent,"Sellers initiated 100% of volume in the last 30 trades.");
id++;
tick(); // one missed trade
frame();
assert(!flow.textContent && bars.childElementCount===1);
sell(9);
assert(flow.textContent);
tick({name:"Kraken"});
frame();
assert(!flow.textContent && !price.dataset.tick && bars.childElementCount===1);
sell(10);
assert(flow.textContent);
now+=1000;
tick();
assert(!flow.textContent);
sell(9);
assert(flow.textContent);
tick({takerSide:null});
frame();
assert(!flow.textContent && bars.children.at(-1).dataset.side==="");
sell(10);
assert(flow.textContent);
tick({size:0});
assert(!flow.textContent && !paint && !bars.childElementCount);
sell(10);
live=false;
price.childElementCount=0;
price.textContent="$100,000.09";
refresh(); // retired price or HTTP snapshot
assert(!flow.textContent && !price.dataset.tick && price["data-wide"]);
assert(!paint && !bars.childElementCount);
assert.equal(price.cents,".09");
price.childElementCount=0;
price.textContent="$99,999.98";
refresh();
assert(!price["data-wide"] && price.cents === ".98");
live=true;
sell(10);
assert(flow.textContent);
events.visibilitychange();
assert(!flow.textContent);
sell(10);
tick({time:now-1000});
assert(!flow.textContent);
events.pagehide();
"""
    result = subprocess.run(
        [node, "-e", f"const script={json.dumps(script)};\n" + harness], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
