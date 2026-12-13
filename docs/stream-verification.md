# BTC/USD trade stream checks

The page opens three public WebSockets together. It prefers [Coinbase
matches](https://docs.cdp.coinbase.com/exchange/websocket-feed/channels#matches-channel),
then [Kraken trades](https://docs.kraken.com/exchange/api-reference/spot-websocket-v2/trade),
then [Bitstamp live trades](https://www.bitstamp.net/websocket/v2/). No keys or accounts
are needed. Each exchange has its own prices and trade IDs. Switching exchanges can
move the displayed price.

The selected stream processes individual trades, including each trade in a Kraken
batch. Each standby retains just its newest eligible trade. On disconnection or expiry,
a standby trade can take over immediately if it is still under one second old and
doesn't move exchange time backwards. Device time determines freshness. Heartbeats,
initial snapshots and REST responses cannot trigger price alerts. A quiet market,
exchange outage, suspended tab or inaccurate clock can leave gaps and missed alerts.

## Two local checks on 13 December 2026

These overlapping runs used the actual page script and public feeds in Node 24.15,
with a minimal simulated page. They measure selected trade events and the Live badge.
A browser can paint fewer individual changes than the script processes.

| Observation | Normal | Simulated Coinbase interruption |
| --- | ---: | ---: |
| Start UTC | 14:57:08 | 14:57:04 |
| Duration | 180 s | 120 s |
| Selected trades | 3,360 | 1,615 |
| First selected trade | 576 ms | 245 ms |
| 95th percentile trade age at selection | 328 ms | 73 ms |
| Longest interval between selected trades | 720 ms | 8,720 ms |
| Intervals over one second | 0 | 11 |
| Time marked Live, including startup | 99.68% | 81.38% |
| REST snapshots displayed | 0 | 1 |

The normal run selected all 3,360 Coinbase matches received, with no observed trade ID
jumps. This short sample cannot establish continuous availability or complete delivery.

For the middle 40 seconds of the second run, the harness closed Coinbase locally and
withheld messages from subsequent Coinbase connections. It counted 723 withheld
matches and nine ID jumps across reconnects. The first selected standby trade followed
the cut by 307 ms. Coinbase returned 111 ms after delivery resumed. The run selected
1,506 Coinbase, 100 Kraken and nine Bitstamp trades. Even with both standbys
connected, intervals longer than a second remained.

## Eclipse in Chromium

On 13 December 2026 at 15:40:04 UTC, a 120-second local browser run of the generated
page selected 1,190 trades (1,185 Coinbase, five Kraken). The first arrived after
677 ms. The displayed price matched every selected trade to the cent. The quote changed
760 times. Five intervals reached one second and the longest was 1,141 ms. Maximum
trade age at selection was 941 ms. No adjacent same-venue ID jumps were observed.
Venue changes prevent a continuous sequence check across the handoffs.

## Reproduce

From the project root with the project environment installed and Node 22 or newer,
run the offline tests first. The last two commands contact public price feeds only.
Market activity, network latency and clock accuracy affect the results.

```sh
.venv/bin/python -m pytest tests/test_price_stream_js.py tests/test_alerts_js.py tests/test_site_js.py
PYTHON=.venv/bin/python node scripts/verify_stream.mjs 180
PYTHON=.venv/bin/python node scripts/verify_stream.mjs 120 --failover
```

The live check exits unsuccessfully if a venue supplies no trades, no trade is
selected, or the interrupted run cannot demonstrate both takeover and recovery.
A venue can be quiet for an entire short run.
