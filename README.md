# Candle

> **Local model update** · [Tide v1 and its measured accuracy](TIDE.md) cover the current
> `forecast`, `hourly`, `backtest` and `dashboard` commands. Tide forecasts BTC/USDT
> and an eight-asset crypto basket. The older ensemble descriptions below document
> previous releases. The hosted page can differ from this local checkout.

[Open Candle](https://thedanielyuan.github.io/candle/) to follow Bitcoin trades and see
Candle’s experimental forecasts for **1, 4 and 24 hours**. Choose a window to see the
odds of a higher close, an 80% closing range and warnings about sharp moves. The
separate daily forecast below covers 1, 7 and 30 days.

Candle trains and runs its own models locally using public data. You can use the
dashboard and run the models without an account, API key, prepaid credits or paid
inference service.

**Check the exchange and time.** The browser streams BTC/USD trades. Forecasts normally
start from the last completed Binance BTC/USDT hourly close. USDT can differ from USD,
and prices vary across exchanges. A new trade changes the quote while the forecast
keeps its original reference price and deadline.

**Not financial advice.** Past tests informed the model design. Only new forecasts
can show whether the results hold up. See [Limitations](#limitations).

[Eclipse on desktop](docs/design/eclipse-final/desktop.png) · [Phone](docs/design/eclipse-final/phone.png) · [Design studies](docs/design/README.md) · [Model card](docs/model-card.md)

## Local quick start

From the project directory, use [uv](https://docs.astral.sh/uv/) and the checked-in
lockfile. The project requires Python 3.12 or newer and pins 3.13 for local development.

```sh
uv sync --locked
.venv/bin/candle dashboard --open          # build and open the dashboard once
.venv/bin/candle dashboard --watch --open  # refresh until Ctrl+C
```

On macOS, double-click **Candle Dashboard.command** to start watch mode. Keep the
terminal open for updates. The first run downloads market data and runs the backtest,
which can take several minutes. Later runs reuse the cache. Local commands never publish.

## Standalone Bitcoin price forecast

Run `.venv/bin/candle mirror` to fit [Mirror](docs/mirror.md) directly to Binance BTC/USDT
candles. It reports a median closing price, an 80% range and the chance of a higher close
at 1 hour, 4 hours, 24 hours, 7 days and 30 days. It runs independently of the dashboard
and needs no pretrained weights. In January–November 2026 tests, its median price errors
were close to those of predicting an unchanged price.

## Experimental hourly outlook

All three estimates use the same starting close but answer different questions.

| Estimate | What to read |
| --- | --- |
| Direction | Probability the closing price at the deadline will be higher than the starting close. A flat close counts with the lower side. |
| Closing range | The 10th and 90th percentiles aim to contain 80% of closing prices. Bitcoin can move outside the range before the deadline and still finish inside it. |
| Sharp move | Probability that a high or low reaches a specified level **at any time** in the window. Either, both or neither level can be reached. |

### Reading sharp move risk

| Window from hourly close | Upper level (pump) | Lower level (dump) |
| --- | ---: | ---: |
| 1 hour | +1% | −1% |
| 4 hours | +2% | −2% |
| 24 hours | +5% | −5% |

Candle flags each side independently at a 20% probability of touching its level.
A warning means elevated risk. The two probabilities need not add up to 100%.
The terms “pump” and “dump” describe price moves alone. They tell you nothing about
the cause or the exact time of a move. The full window starts at the hourly close,
so a late forecast can arrive after a touch.

**Price alerts** are separate. Set an upper or lower USD price, or both. The first
qualifying trade on the selected [live stream](#live-prices-and-alerts) triggers a
banner and disarms both levels. Desktop notifications need browser support and opt-in.
Keep the tab open. Stream gaps, sleep and suspended tabs can cause missed alerts.

### Comparing hourly models

Candle fits six new models and compares them with even odds, continuation of the
previous move and two earlier Candle models. For each horizon it averages the two
models with the lowest development probability error for direction and selects a
pair separately for sharp moves. The direction pair also supplies the closing range.
Candle adjusts the direction probabilities toward or away from 50% using the
development results.

The [evaluation protocol](docs/lab/protocol.md) separates development in 2023–2025
from evaluation in January–November 2026. Earlier work already used aggregate 2026
results. The new comparison refits the benchmarks on common training and test
windows. The older replays below used different windows and cutoffs.

The [frozen ensemble](docs/model-card.md) hit **52.21% at 1h, 52.97% at 4h and
47.15% at 24h**. No direction improvement over v2 survived the comparison tests.
The 1h sharp-move probabilities improved over v2, though about 69% of alerts missed.
The headline reads **No edge right now** unless the favored side exceeds 55% and its
historical probability band has at least 50 moves and a 95% lower accuracy bound
above 50%. Only the 1h band from 55% to under 60% qualified in this test.

The source audits cover [spot flow](docs/lab/flow.md), [book depth](docs/lab/depth.md),
[perpetuals](docs/lab/perp.md), [on-chain activity](docs/lab/chain.md),
[stablecoins](docs/lab/stable.md), [macro markets](docs/lab/macro.md),
[sentiment](docs/lab/sentiment.md) and [sessions](docs/lab/sessions.md).
The contest uses completed hourly prices, volumes, taker flow and calendar features.

| Earlier test | Last close included (UTC) | What it measured |
| --- | --- | --- |
| [Original direction test](docs/phase-3-forecast-plan.md) | 11 Dec 2026, 22:00 | The seven-input logistic regression (v1) against reversing the preceding move and a model using only its sign. |
| [Direction v2](docs/direction-results.md) | 12 Dec 2026, 22:00 | v2 kept v1 at 1h, averaged it with a reversal estimate at 4h and used reversal alone at 24h. The 24h advantage over even odds was uncertain. |
| [Sharp-move warnings](docs/warning-results.md) | 12 Dec 2026, 22:00 | Separate upper and lower logistic regressions beat historical frequencies on probability error, but most warnings were false alarms. |

V1 uses volatility-scaled returns, buyer-initiated volume shares, relative volume
and the close’s position within the hourly range. V2 is a comparison model. Its
reversal estimate uses the historical success rate of predicting a higher close
after a decline of the same duration and an at-or-below close otherwise. The earlier
warning models used high-low ranges, recent returns, UTC hour and weekend status.
See the [research review](docs/forecast-research.md) for the input tests, local model
comparisons and limits of the free data.

The earlier replays start in 2021. Test windows begin on fixed UTC boundaries, every
hour for 1h, every four hours for 4h and at midnight for 24h. Direction accuracy excludes
flat closes and gives even odds half credit. Brier score measures the mean squared
error of a probability, including flat closes. Lower is better. An hourly issue
schedule produces overlapping 4h and 24h windows, so live counts differ from replay.

```sh
.venv/bin/candle hourly                       # review cached results and live scores
.venv/bin/candle hourly --diagnostics --json  # run historical comparisons
.venv/bin/python scripts/replay_warnings.py --as-of 2026-12-12T22:00Z
```

These checks read the local cache without issuing forecasts. The
[direction replay instructions](docs/direction-results.md#reproduce-offline)
show how to fix either cutoff. Updated candles can change a replay. Missing bars
invalidate affected paths. The Bitstamp fallback lacks the buyer-initiated volume
needed by the hourly direction models. The daily ensemble can still run.

### Forward tracking

**Track record** separates historical tests from forecasts recorded as they were
issued. Keep watch mode running to collect a local record. Candle saves the first
forecast issued within five minutes of each hourly close per model in
`artifacts/shadow.jsonl`. Late forecasts can still appear on the page. Reopening the
page, refreshing news or running `candle report` cannot fill in a missed hour.

Scoring requires complete bars through the deadline. The record distinguishes
pending forecasts from missing data. Hourly highs and lows include any touch between
the starting close and publication. They cannot establish whether a warning preceded
the move. New model versions have separate records.

### Testing new market inputs

**Market** shows the source and timestamp for each reading. **News** shows the
keyword classification of recent headlines. In **Track record → Market inputs under
evaluation**, each test adds one reading to the original seven-input v1 model.
The baseline stays fixed across these experiments. A gain against v1 needs a new
comparison with the current hourly model before it can justify changing a forecast.

| Input | What the experiment measures |
| --- | --- |
| [Coinbase BTC-USD](https://docs.cdp.coinbase.com/api-reference/advanced-trade-api/rest-api/public/get-public-product-book) | Bid minus ask size divided by their sum across the best 20 prices on each side. Orders can be cancelled. |
| [OKX open interest](https://www.okx.com/docs-v5/en/#public-data-rest-api-get-open-interest) | Outstanding BTC-USDT perpetual exposure in BTC. The total alone cannot tell which direction traders favor. |
| [Deribit liquidation trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument) | Share of sampled BTC perpetual dollar volume with a liquidation flag. Successive samples of up to 1,000 trades can overlap. |
| [Bitcoin transactions](https://mempool.space/blocks) | Fraction of non-coinbase transactions with at least 100 BTC in gross outputs in one sampled block. Outputs can include [change](https://developer.bitcoin.org/devguide/transactions.html#transaction-fees-and-change) and internal transfers. Owners and trading intent are unknown. |
| [The Commoner Bitcoin ETF Tracker by TFTC](https://www.tftc.io/bitcoin-etf-flows) | Latest reported US spot Bitcoin ETF net flow in USD. Data provided by SoSoValue. Session dates may precede publication or revision. |
| Headline tone | Positive minus negative titles divided by the number of eligible Bitcoin titles over 24 hours, up to 12. Keyword matching can miss context. |
| [BLS](https://www.bls.gov/schedule/) and [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) calendar | Number of scheduled CPI, PPI, jobs and FOMC releases in the next 24 hours. The FOMC time assumes the usual 2 pm Eastern slot. Partial calendars stay out of the experiment. |

Candle timestamps a snapshot when requests finish. At each close the test uses
the latest snapshot already received. Missing, expired and failed readings stay
out of the matched sample. Revisions are visible only from the time Candle
receives them. The numerical research log excludes headline text, links and
transaction identifiers. Earlier readings cannot be reconstructed by reloading
today's data.

Order book, open interest and liquidation readings expire after 15 minutes. A
snapshot received at 12:03 misses the 12:00 close and expires before 13:00. The local
ten-minute watcher can capture these readings before a close. At the 12 December
2026 22:00 UTC cutoff, the [local archive](docs/forecast-research.md#which-public-inputs-merit-collection)
had 95 snapshots, only 17 eligible closes for each of those three inputs and 19–24
for the others. None had enough data for a fit.

**Eligible hours** count hourly closes with valid model inputs and a timely reading.
Both models train on the same examples and predict the same later closes. A monthly
fit needs 2,160 completed training examples per input and horizon in the preceding
two years. That requires at least 90 days at one valid example per hour. Repeated
checks within an hour do not shorten this period. Scores remain pending until later
test windows finish. The table shows the change in Brier score after adding the
input and the number of non-overlapping tests. Negative values indicate smaller
probability errors in that sample. Small improvements across many comparisons can
occur by chance. Check performance on further unseen data before adopting an input.

```sh
.venv/bin/candle intelligence --refresh       # check feeds and log a snapshot
.venv/bin/candle intelligence --evaluate      # compare observed signals offline
.venv/bin/candle intelligence --evaluate --json
```

## Commands

Use `.venv/bin/candle` or `uv run candle` for the commands below. Run
`candle COMMAND --help` for the options on a specific command.

| command | what it does |
|---|---|
| `candle mirror [--no-update] [--as-of UTC] [--backtest START] [--json]` | Refresh only the hourly BTC data and forecast with Mirror. A historical cutoff reads the cache offline. The optional backtest compares median errors against the starting close on non-overlapping windows. |
| `candle dashboard [--watch] [--open] [--no-update] [--json] [--jobs N] [--no-tsfm]` | Runs the forecast pipeline and prints intraday risk and headlines. `--json` adds `direction`, `shadow`, `intraday`, `market`, `news`, `intelligence` and `intelligence_evaluation` to the regular forecast summary. Watch mode requires online, non-JSON output. |
| `candle hourly [--diagnostics] [--json]` | Evaluate the hourly model and its live record from the cache. Optional diagnostics refit the model without each group of inputs. This command writes no forecasts. |
| `candle intelligence [--refresh] [--evaluate] [--json]` | Read cached market context. Add `--refresh` for online collection or `--evaluate` to replay archived observations. Neither option issues price forecasts. |
| `candle update [--full] [--source NAME]...` | Fetches new rows from each source and prints the state of the cache. `--full` rebuilds tables from the start of their history. |
| `candle backtest [--start DATE] [--models a,b,c] [--jobs N] [--fresh] [--no-tsfm]` | Walk-forward backtest of every model, the ensemble and the benchmarks from `--start` (default 2016-01-01), then a leaderboard per horizon and a plain conclusion. Completed blocks are cached and reused; `--fresh` recomputes everything. |
| `candle forecast [--no-update] [--json] [--open] [--jobs N] [--no-tsfm]` | Updates the data (unless `--no-update`), brings the backtest up to the latest daily close, forecasts from the newest complete hourly bar, appends to the ledger, writes the report and the public page. `--json` prints only JSON; `--open` opens the report. |
| `candle report [--open]` | Re-renders `reports/latest.html` and the public page from the saved results without running any model. |
| `candle status` | Shows how fresh each data table is and which results exist. |

Global options: `-v/--verbose` logs each step on stderr; `--version`. Commands exit with code 1 and a
one-line message for expected problems (no data yet, stale prices, unknown model names) and code 2 for
usage errors. `python -m candle` works the same as `candle`.

Incremental updates keep the original exchange. If that exchange is unreachable,
`candle update --full --source btc_1h` rebuilds the entire hourly table, trying
Binance first and falling back to Bitstamp.

## How the daily forecast is made

1. **Data** from `candle update` includes hourly BTC/USDT from Binance (back-adjusted with Bitstamp daily closes
   before 2017-08), on-chain activity and valuation (Coin Metrics), perpetual funding (Binance),
   implied volatility (Deribit DVOL), the Fear & Greed index, stocks / dollar / gold / rates (Yahoo
   Finance), stablecoin supply (DefiLlama) and Wikipedia page views. Stored under `data/raw/`.
2. **Features** use about 130 indicators per daily bar, with publication lags for delayed sources.
   Later data revisions can still affect the backtest.
3. **Models** produce 199 quantiles of the log return for every horizon.

   | role | models | used for |
   |---|---|---|
   | benchmark | `rw_hist`, `rw_ewma` | the yardsticks every score is measured against |
   | member | `garch`, `har`, `gbm_vol`, `gbm_q` | combined into the ensemble |
   | challenger | `gbm_ridge`, `gbm_tilt`, `chronos` | scored, never part of the forecast |
   | ensemble | `ens_equal`, `ens_weighted` | equal and accuracy-weighted averages of the members |
   | final | `final` | `ens_weighted` with its ranges recalibrated to its recent record for the daily forecast |

4. **Backtest** runs refit each model every 30 days on data up to that day and forecast each
   following day's origin (00:00 UTC closes). Scores are the CRPS (lower is better), its skill
   against both benchmarks with a Diebold-Mariano p-value, interval coverage, and the direction hit
   rate next to the rate of always saying "up". The report and the command line give one verdict per
   horizon: "a small but clear edge" only when `final` beats both benchmarks with p < 0.001, "a small
   edge, on modest evidence" when it beats both with p < 0.05, and otherwise "no demonstrable edge",
   naming the benchmark it cannot be told apart from.
5. **Live forecasts** fit each model once on the daily data up to the last 00:00 UTC close and
   forecast from the newest complete hourly bar (a dataset whose daily bars close at that hour). The
   members are combined and calibrated with the ensemble state as of that midnight. Prices are
   `close * exp(quantile)`; targets are exactly 1, 7 and 30 days after the origin.

Daily model fitting happens in worker processes (`--jobs`, default: all cores but two); PyTorch-based
Chronos runs in its own serial lane. The `candle` process itself never imports PyTorch or LightGBM.

## Files

Everything lives under the project directory, or under `$CANDLE_HOME` if set.

```
data/raw/                      raw tables (one parquet file + metadata per source)
data/raw/news.json             last successful snapshot of Bitcoin headlines
data/raw/intelligence.json     latest market readings, source details and display timestamps
artifacts/intelligence.jsonl   append-only numerical snapshots with UTC receipt times
artifacts/backtest/            block cache of the walk-forward backtest (one file per model and 30-day block)
artifacts/runs/<run id>/       the current backtest run: run.json (configuration, data range, code and
                               library versions, ensemble configuration, the test of the median
                               against no change, timings), failures.json, ensemble forecasts and
                               weight history, the ensemble state used live, and the evaluation tables
artifacts/current.json         which run is current (replaced atomically when a run completes)
artifacts/live/forecast.json   forecasts, calibration, hourly market snapshot, intraday risk, issue-time news
artifacts/ledger.jsonl         daily forecasts, one JSON line per hourly origin
artifacts/shadow.jsonl         timely hourly experiments and sharp-move estimates, one JSON line per model and origin
reports/latest.html            the latest report; reports/forecast-<UTC time>.html keeps each issued one
reports/site/index.html        the dashboard, rewritten with every forecast and report
reports/bitcoin-prices.csv     completed OHLCV bars with UTC close times, market and period
```

The block cache is keyed on a fingerprint of the model code (`candle/core.py` and `candle/models/*.py`),
the walk-forward engine (`candle/backtest/engine.py` and `_engine_worker.py`) and the installed
versions of the libraries that compute forecasts (numpy, pandas, scipy, statsmodels, arch, lightgbm,
scikit-learn, torch, chronos-forecasting, transformers), so changing a model or upgrading one of those
libraries starts a fresh backtest automatically; each cached block is also checked against the data
it was computed from, so revised data is recomputed where it matters. Once a new run is published,
cached blocks made under an older fingerprint are deleted (the backtest says how much it removed). A
saved run made with another ensemble configuration is also redone.

### The ledger

`artifacts/ledger.jsonl` gets one record per live origin (the hour the forecast starts from); running
`candle forecast` again in the same hour does not add a second one. Each record holds the issue and
origin times, the origin price, tool and model versions, the ensemble weights and, per horizon, the
target time, the chance of finishing higher and quantiles at 2.5, 5, 10, 25, 50, 75, 90, 95 and 97.5%
as both log returns and prices. A horizon *matures* once the hourly bar closing at its target time is
in the data; the report and `candle forecast` then show matured counts, 50/80/95% range hit rates,
mean pinball loss and direction hits next to the always-up rate. Unreadable lines are skipped with a
warning, never fatal.

New entries also include an `intraday` list when sufficient data exists. It records the
original probabilities, thresholds and closing ranges. The live ledger summary scores
the daily forecasts. The separate intraday table shows historical walk-forward results.

### `candle forecast --json`

```json
{
  "issued_at": "2026-12-11T03:20:00Z", "origin": "2026-12-11T03:00:00Z", "origin_price": 92000.0,
  "spot": {"price": 92050.0, "time": "...", "source": "..."},
  "model": "final",
  "horizons": [{"days": 1, "target_time": "...", "median": 0, "lo_80": 0, "hi_80": 0, "lo_95": 0,
                "hi_95": 0, "prob_up": 0.52, "always_up_rate": 0.53}, ...],
  "track_record": [{"days": 1, "issued": 1, "matured": 0, "coverage_80": null, "hit_rate": null,
                    "always_up_rate": null, "pinball": null, "next_due": "..."}, ...],
  "backtest": {"run_id": "...", "start": "...", "end": "...",
               "horizons": [{"days": 1, "n": 0, "crps_skill_vs_rw_ewma": 0, "p_value_vs_rw_ewma": 0,
                             "crps_skill_vs_rw_hist": 0, "p_value_vs_rw_hist": 0, "coverage_50": 0,
                             "coverage_80": 0, "coverage_90": 0, "coverage_95": 0, "hit_rate": 0,
                             "hit_rate_se": 0, "hit_ci_low": 0, "hit_ci_high": 0,
                             "always_up_hit_rate": 0, "p_value_vs_always_up": 0}, ...]},
  "failures": [{"model": "...", "phase": "...", "message": "..."}],
  "report": "/path/to/reports/forecast-20261211T032000Z.html",
  "site": "/path/to/reports/site/index.html",
  "ledger": {"appended": true, "records": 1}
}
```

Forecast prices follow the cached exchange pair, normally Binance BTC/USDT or
Bitstamp BTC/USD on fallback. The issue-time `spot` quote has its own source.
Missing values are `null`. Times use UTC ISO 8601.

## The public page

### GitHub Pages

After the [owner-approved cutover](docs/cutover.md), the public [Candle repository](https://github.com/thedanielyuan/candle) holds the
engine, tests and workflow on `main`, and historical data and numerical logs on
`state`. [GitHub Pages](https://thedanielyuan.github.io/candle/) serves a validated
Actions artifact containing just `index.html`. The generated dashboard stays out of `main`. Design studies live under [docs/design](docs/design/README.md).
Both branches belong to the same repository. See the
[public history audit](docs/public-audit.md) for data sources and publication scope.

The [refresh workflow](https://github.com/thedanielyuan/candle/actions/workflows/refresh.yml)
checks for a current UTC forecast at 1 and 19 minutes past each hour. It runs on
public `thedanielyuan/candle` from `main` only. An existing current-hour page skips
the build. A visible HTTPS tab checks for an updated file every two minutes.
Live quotes update separately. Leave the tab open for price alerts.

[GitHub schedules](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
can be delayed, dropped or disabled after 60 days without repository activity.
Check forecast time separately from quote time. Late runs cannot backfill the
five-minute live evaluation window. A missing hourly close, invalid page or failed
state update prevents deployment and leaves the last good forecast in place.

### Operating the hosted dashboard

- Set **Settings → Pages → Source** to **GitHub Actions** and allow deployments
  from `main` in the `github-pages` environment. Use only
  [standard public runners](https://docs.github.com/en/billing/concepts/product-billing/github-actions)
  and [public Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
  Leave cache storage at the included limit. The artifact expires after one day.
  No deploy key, custom token or paid service is needed.
- **Run workflow** on `main` with **Refresh even when this hour is already published**
  to retry or roll out a change. The first run per repository or numerical profile
  can take longer. Caches are disposable and scoped to the repository. The workflow
  uses `--no-tsfm`, which skips the optional Chronos comparison.
- The public `state` branch holds seed Parquet files and metadata under `data/raw`.
  Under `artifacts` it tracks only `ledger.jsonl`, `shadow.jsonl` and
  `intelligence.jsonl`. Use an audited copy of that branch. Never add local reports,
  credentials or browser data. The [state check](scripts/stage_state.py) requires
  unchanged byte prefixes and limits new text to model labels and timestamps. Review
  its allowlist when changing versions or log formats. The workflow pushes normally
  to `state` and fails on concurrent edits. Local logs remain independent.
- Hourly raw data and compatible backtests have separate cache keys. Deleting
  caches leaves the logs intact. Hosted runners can miss Binance futures funding.
  **Market → Market signals → 8h funding** marks observations older than 12 hours
  at forecast time as stale. The model treats them as missing after three days.
- The [validator](scripts/validate_pages.py) checks freshness and content. Only
  the deploy job gets Pages and OIDC write permissions. **Disable workflow** stops
  new updates. The last successful snapshot remains available until unpublished.

### Page contents

`reports/site/index.html` contains all charts, forecasts, headlines and scripts in one file.
The daily forecast chart connects estimates between forecast dates. Under **Market**, the history
chart samples hourly closes for 24H, 7D and 30D, daily closes for 1Y and weekly
closes for All. The separate CSV includes every available hourly bar and earlier Bitstamp
daily OHLCV data without back-adjustment. Exchange outages can leave gaps. Sharp moves in
the historical list compare closes in overlapping windows, so one move can appear several times.

### Live prices and alerts

While the page is visible or an alert is armed, the browser opens three BTC/USD
WebSockets at once. It prefers [Coinbase matches](https://docs.cdp.coinbase.com/exchange/websocket-feed/channels#matches-channel),
then [Kraken trades](https://docs.kraken.com/exchange/api-reference/spot-websocket-v2/trade),
then [Bitstamp live trades](https://www.bitstamp.net/websocket/v2/). It processes individual
trades on the selected exchange and keeps the newest eligible trade on each standby.
A switch can move the price because the exchanges have different order books.

**Live** means the exchange trade time is less than one second old by your device’s
clock. If the trade expires or the connection drops, a fresh standby trade can take
over as long as exchange time does not move backwards. Otherwise the last trade
shows **As of**. Even with both standbys connected, there can be gaps. See the
[stream checks](docs/stream-verification.md) for observed timing, an interruption
test and commands to reproduce both runs.

The browser reconnects automatically. During an outage it checks for USD snapshots
about every 30 seconds, trying Coinbase, Kraken and CoinGecko in order. **Snapshot**
shows fetch time because responses can be cached. If every source fails, the last
price stays visible. Only selected live trades can trigger price alerts. Heartbeats,
opening snapshots and REST responses cannot. Alert settings use the tab’s session
storage when available.

### Local updates

`--watch` refreshes forecasts and input comparisons after each hourly close.
It checks headlines, order book, open interest and liquidation trades about every ten
minutes. To limit downloads, a fresh block sample, ETF reading or calendar can be
reused for 55 minutes, four hours or six hours respectively.
`--watch --open` opens the file with `?watch=1` so the visible tab reloads the saved page
every two minutes, except while editing an alert or protecting one that could not be saved.
Stop the process with Ctrl+C and close the watch tab to stop reloading. A normal snapshot
does not refresh forecasts on its own. A warning appears after the first hourly window ends.

## Network access

`candle update` refreshes market data. Online `candle dashboard` and `candle forecast` also
fetch an issue-time quote (Binance BTC/USDT, then Coinbase, Kraken or Bitstamp
BTC/USD) and Bitcoin headlines from
CoinDesk, Cointelegraph, Decrypt and Bitcoin Magazine. Feeds are deduplicated and filtered
to up to 12 recent Bitcoin/BTC titles. The published forecast excludes news. The separate
market experiment records its numerical headline score. Cached news is marked stale after six hours, after a day without
a new headline or on a failed refresh. Headlines older than seven days are excluded at
render time. Use `--no-update` for cached market data and headlines. The browser
reads headlines from the page. Article links open the original publisher.

Online forecasts, watch refreshes and `candle intelligence --refresh` also
contact the public sources in [Testing new market inputs](#testing-new-market-inputs).
The browser reads those snapshots from the generated page. The command
`candle intelligence` without `--refresh` uses only local files, including during
evaluation.

The HTTP user agent is `candle/0.1`. To enable the optional Chronos comparison, run
`uv sync --locked --extra tsfm` and use `.venv/bin/candle`. The first run downloads its
weights (`amazon/chronos-3-mini`, about 93 MB) anonymously from huggingface.co into the local Hugging
Face cache. `--no-tsfm` leaves Chronos out; if PyTorch is not installed it is left out automatically.
`candle hourly`, `candle report` and `candle status` never touch the network. The public page, once opened in a browser,
fetches the live price itself (see [The public page](#the-public-page)).

## Limitations

- **The daily ensemble has no demonstrated ability to call direction.** Bitcoin rose more often than it fell, so a forecast
  that leans "up" scores a hit rate above 50% from that drift alone. No model has beaten simply
  always saying "up" with statistical significance in that daily backtest. Read the chance of finishing higher as "the range
  is centred slightly above today's price", not as a call.
- **The skill is small, and it is in the width of the range.** In the 2016–2026 backtest the final
  forecast's CRPS skill against the recent-volatility benchmark (`rw_ewma`) and the long-run-history
  benchmark (`rw_hist`) is +1.0% and +3.4% at 1 day (both p < 0.001): a small but clear edge; +1.4%
  and +2.3% at 7 days (both p = 0.001): a small edge, on modest evidence; and +2.3% (p = 0.005) and
  +1.2% (p = 0.27) at 30 days: no demonstrable edge, because at 30 days it cannot be told apart from
  `rw_hist`. Its median is no more accurate than assuming the price stays where it is (typical miss
  2.28% against 2.29% at 1 day, 6.53% against 6.57% at 7 days, 15.32% against 15.56% at 30 days;
  p = 0.13, 0.30 and 0.33).
- **Ranges adapt slowly to a change of regime.** The final calibration looks back four years, so
  after calm years the ranges can be too narrow when turbulence returns: in 2026 the 30-day 80%
  range held only about 63% of the time (every model, the benchmarks included, fell short that year).
- **30-day evidence is thin.** Ten years of daily origins give only about 130 non-overlapping 30-day
  periods, so 30-day coverage and skill figures are uncertain.
- **The calibration setting was strengthened after seeing the backtest.** The prior that pulls the final
  forecast's spread factors towards 1 (`calib_prior_n` in `candle/backtest/ensemble.py`) was 15 in the
  first full backtest and was raised to 60 after it and an independent audit. With 15, at 30 days the
  calibration step made the ranges of `ens_weighted` about 13% narrower for a CRPS gain of 0.44% that
  cannot be told from noise (p = 0.46), and the 30-day 80% ranges held 77.8% of the time instead of
  83.2%, with 7.3% of outcomes below the 5% quantile. With 60 the step narrows them by about 7.5%,
  they hold 79.9% of the time, and 6.8% of outcomes fall below the 5% quantile. Because the setting
  was chosen with this backtest in view, the calibration it reports for the final forecast benefits
  slightly from hindsight; `ens_weighted`, which has no such setting, is scored next to it.
- **The design was developed with this history in view.** Which models to use, and their settings,
  were chosen by people who could see Bitcoin's past. Each replay limits the training window to
  earlier observations. This cannot remove hindsight from model design. Only forecasts
  logged prospectively can provide a fully out-of-sample record.
- **The live `rw_hist` uses history from 2017-08 only.** Datasets anchored at an hour other than
  midnight cannot use the older Bitstamp daily series, so the `rw_hist` shown beside today's forecast
  draws on less history than the backtested one. It is a benchmark and does not feed the forecast.
- **Data is stored as latest revised, not as first published.** On-chain data, stablecoin supply and
  Yahoo futures closes can be revised after the fact; the backtest sees the revised values, a mild
  look-ahead only partly offset by publication lags.
- **USD and USDT can diverge.** Forecasts display the nominal exchange price without a
  currency conversion. The standard series uses Binance BTC/USDT from August 2017 and
  back-adjusted Bitstamp BTC/USD daily prices before then. Browser alerts use USD trades.
- **Chronos' score is optimistic twice over**: its pretraining data runs to 2025-01-15, so most of
  the backtest may be in its training set, and its settings were chosen on this same history.
  `candle backtest` also reports its skill on origins after 2025-01-15 only; it is a challenger and
  never part of the forecast.
- **Not financial advice.** Nothing here tells anyone to buy, sell or hold anything.

## Development

```sh
uv run pytest -n 8                              # fast suite (no network)
HF_HUB_OFFLINE=1 uv run pytest -n 6 -m slow     # slow suite: engine processes, end-to-end runs
uv run pytest -m network                        # live endpoints
```

The end-to-end tests run the whole pipeline and the command line on synthetic data in a temporary
`CANDLE_HOME`, without network.
