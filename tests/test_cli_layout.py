"""Table layout at any width: no command ever cuts a value short with an ellipsis.

The commands run through Typer's CliRunner, as in ``test_cli_commands``, on fakes of the pipeline
steps (no model is run).  CliRunner's output is not a terminal, so the CLI prints at its fixed
piped width; the terminal cases make Rich treat the output as a terminal (``TTY_COMPATIBLE=1``)
and give it its width in ``COLUMNS``, which is how a terminal's width reaches the console.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, data, pipeline
from candle.backtest.engine import BlockFailure
from candle.config import Settings, get_settings
from candle.data import UpdateResult
from candle.data.store import TableStore

from .helpers_pipeline import SYNTH_NOW, write_raw_cache

runner = CliRunner()
NOW = pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(minutes=10)
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TABLE_LINE = tuple("┏┃┡│└")
CELL_SEPARATOR = re.compile(r"[│┃]")
PIPED_WIDTH = 140


def _env(columns: int | None, terminal: bool) -> dict[str, str | None]:
    """The environment for one run: a terminal of ``columns`` columns, or a pipe."""
    return {
        "COLUMNS": None if columns is None else str(columns),
        "TTY_COMPATIBLE": "1" if terminal else None,
        "FORCE_COLOR": None,
        "TTY_INTERACTIVE": None,
    }


#: (environment, width the tables must fit in)
WIDTHS = pytest.mark.parametrize(
    "env, width",
    [
        (_env(80, terminal=True), 80),
        (_env(60, terminal=True), 60),
        (_env(110, terminal=True), 110),
        (_env(None, terminal=False), PIPED_WIDTH),
        (_env(60, terminal=False), PIPED_WIDTH),  # piped output keeps its own width
    ],
    ids=["terminal-80", "terminal-60", "terminal-110", "piped", "piped-COLUMNS-60"],
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CANDLE_HOME", str(tmp_path))
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline, "utc_now", lambda: NOW)
    yield tmp_path
    get_settings.cache_clear()


def _run(args: list[str], env: dict[str, str | None]) -> str:
    result = runner.invoke(cli.app, args, env=env)
    assert result.exit_code == 0, result.output
    return ANSI.sub("", result.stdout)


def _table_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(TABLE_LINE)]


def _cells(text: str) -> set[str]:
    """Every table cell, as printed on one line."""
    return {cell.strip() for line in _table_lines(text) for cell in CELL_SEPARATOR.split(line)}


def _assert_whole(text: str, width: int, values: list[str]) -> None:
    """Nothing is cut, every table fits in ``width``, and every value is one whole cell."""
    assert "…" not in text, text
    lines = _table_lines(text)
    assert lines and max(len(line) for line in lines) <= width, text
    cells = _cells(text)
    missing = [v for v in values if v not in cells]
    assert not missing, f"not printed whole: {missing}\n{text}"


# --------------------------------------------------------------------------------------
# candle forecast
# --------------------------------------------------------------------------------------


def _horizon(days, target, median, lo_80, hi_80, lo_95, hi_95, prob_up, always_up):
    return {"days": days, "target_time": target, "median": median, "lo_80": lo_80, "hi_80": hi_80,
            "lo_95": lo_95, "hi_95": hi_95, "prob_up": prob_up, "always_up_rate": always_up}  # fmt: skip


FORECAST = {
    "issued_at": "2026-12-11T10:04:00Z",
    "origin": "2026-12-11T10:00:00Z",
    "origin_price": 46_880.0,
    "spot": {"price": 46_912.0, "time": "2026-12-11T10:03:00Z", "source": "Binance"},
    "model": "final",
    "horizons": [
        _horizon(1, "2026-12-12T10:00:00Z", 46_939.0, 44_649.0, 49_301.0, 42_132.0, 51_349.0, 0.52, 0.52),
        _horizon(7, "2026-12-18T10:00:00Z", 47_210.0, 41_870.0, 53_064.0, 38_905.0, 57_118.0, 0.53, 0.54),
        _horizon(30, "2027-01-10T10:00:00Z", 47_802.0, 36_455.0, 62_377.0, 31_020.0, 72_946.0, 0.55, 0.57),
    ],
    "track_record": [{"days": 1, "matured": 0, "next_due": "2026-12-12T03:00:00Z"}],
    "backtest": {
        "start": "2016-01-01T00:00:00Z",
        "end": "2026-12-10T00:00:00Z",
        "horizons": [{"days": 1, "n": 3990, "crps_skill_vs_rw_ewma": 0.0100, "p_value_vs_rw_ewma": 2e-6,
                      "crps_skill_vs_rw_hist": 0.0341, "p_value_vs_rw_hist": 1e-9, "coverage_80": 0.792}],
    },  # fmt: skip
    "failures": [],
    "report": "/tmp/candle/reports/latest.html",
    "site": "/tmp/candle/reports/site/index.html",
    "ledger": {"appended": True, "records": 3},
}

FORECAST_VALUES = [
    "horizon", "by", "median", "80% range", "95% range", "P(higher)", "always up",
    "1 day", "2026-12-12 10:00 UTC", "$46,939", "$44,649 - $49,301", "$42,132 - $51,349", "52%",
    "7 days", "2026-12-18 10:00 UTC", "$47,210", "$41,870 - $53,064", "$38,905 - $57,118", "53%", "54%",
    "30 days", "2027-01-10 10:00 UTC", "$47,802", "$36,455 - $62,377", "$31,020 - $72,946", "55%", "57%",
]  # fmt: skip


def _fake_forecast(monkeypatch):
    monkeypatch.setattr(pipeline, "run_forecast", lambda settings, options, **kw: SimpleNamespace(summary=FORECAST))


@WIDTHS
def test_forecast_prints_every_value_whole(home, monkeypatch, env, width):
    _fake_forecast(monkeypatch)
    text = _run(["forecast", "--no-update"], env)
    _assert_whole(text, width, FORECAST_VALUES)
    assert "Bitcoin: $46,912 at 2026-12-11 10:03 UTC (Binance)" in text


# --------------------------------------------------------------------------------------
# candle backtest
# --------------------------------------------------------------------------------------

MODELS = [("final", "final"), ("ens_weighted", "ensemble"), ("ens_equal", "ensemble"), ("garch", "member"),
          ("har", "member"), ("gbm_vol", "member"), ("chronos", "challenger"), ("rw_ewma", "benchmark"),
          ("rw_hist", "benchmark")]  # fmt: skip
P_VALUES = [0.0004, 0.031, 0.42, 0.0009, 0.0072, 0.18]
FAILURE = BlockFailure(
    model="gbm_vol",
    block_start=pd.Timestamp("2024-03-04", tz="UTC"),
    train_end=pd.Timestamp("2024-03-03", tz="UTC"),
    phase="predict",
    exc_type="LightGBMError",
    message="Check failed: (num_data) > (0) at /Users/runner/work/LightGBM/LightGBM/src/io/dataset.cpp, line 39",
    traceback="",
)


def _board() -> pd.DataFrame:
    rows = []
    for h in (1, 7, 30):
        for i, (model, role) in enumerate(MODELS):
            rows.append({
                "model": model, "role": role, "horizon": h, "n": 3990 - h, "crps": (0.0151 + 0.0002 * i) * math.sqrt(h),
                "skill_vs_rw_ewma": 0.0123 - 0.0031 * i, "p_vs_rw_ewma": P_VALUES[i % 6],
                "skill_vs_rw_hist": 0.0341 - 0.0047 * i, "p_vs_rw_hist": P_VALUES[(i + 2) % 6],
                "coverage_80": 0.792 - 0.004 * i, "coverage_95": 0.948 - 0.003 * i,
                "hit_rate": 0.521 + 0.002 * i, "always_up_hit_rate": 0.532, "hit_vs_up_pvalue": P_VALUES[(i + 4) % 6],
            })  # fmt: skip
    return pd.DataFrame(rows)


def _p(x: float) -> str:
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _board_values(board: pd.DataFrame) -> list[str]:
    values = ["model", "role", "CRPS", "vs rw_ewma", "p", "vs rw_hist", "80% held", "95% held", "hit rate",
              "always up", "p vs up"]  # fmt: skip
    for _, r in board.iterrows():
        values += [r["model"], r["role"], f"{100 * r['crps']:.3f}", f"{100 * r['coverage_80']:.1f}%",
                   f"{100 * r['coverage_95']:.1f}%", f"{100 * r['hit_rate']:.1f}%",
                   f"{100 * r['always_up_hit_rate']:.1f}%", _p(r["hit_vs_up_pvalue"])]  # fmt: skip
        for b in ("rw_ewma", "rw_hist"):
            if r["model"] != b:
                values += [f"{100 * r[f'skill_vs_{b}']:+.2f}%", _p(r[f"p_vs_{b}"])]
    return values + ["gbm_vol", "2024-03-04", "predict"]


def _fake_backtest(monkeypatch, home):
    run = SimpleNamespace(
        run_id="20261211T044642Z-ef66a1",
        path=home / "artifacts" / "runs" / "20261211T044642Z-ef66a1",
        meta={
            "window": {"start": "2016-01-01T00:00:00Z", "end": "2026-12-10T00:00:00Z"},
            "config": {"members": ["garch", "har", "gbm_vol"]},
            "timings": {"walk": 42.0, "ensemble": 3.0},
        },
    )
    timings = pd.DataFrame({"computed": [12, 12, 12], "cached": [3, 3, 3], "failed": [0, 0, 1]},
                           index=["garch", "har", "gbm_vol"])  # fmt: skip
    walk = SimpleNamespace(timings=timings, failures=[FAILURE], wall_seconds=42.0)
    outcome = SimpleNamespace(saved=run, walk=walk)
    board = _board()
    chronos = [{"days": h, "n": 690 - h, "crps_skill_vs_rw_ewma": 0.0081, "p_value_vs_rw_ewma": 0.012,
                "crps_skill_vs_rw_hist": 0.0213, "p_value_vs_rw_hist": 0.0004} for h in (1, 7, 30)]  # fmt: skip
    monkeypatch.setattr(pipeline, "run_backtest", lambda settings, options, **kw: outcome)
    monkeypatch.setattr(pipeline, "leaderboard_table", lambda r: board)
    monkeypatch.setattr(pipeline, "conclusions", lambda r: ["1 day: final's CRPS shows a small but clear edge."])
    monkeypatch.setattr(pipeline, "chronos_after_cutoff", lambda r: chronos)
    return board


@WIDTHS
def test_backtest_prints_every_value_whole(home, monkeypatch, env, width):
    board = _fake_backtest(monkeypatch, home)
    text = _run(["backtest", "--no-tsfm"], env)
    _assert_whole(text, width, _board_values(board))
    for h in ("1 day", "7 days", "30 days"):
        assert f"{h} ahead: every model on the" in text
    assert "Conclusion" in text and "a small but clear edge" in text


# --------------------------------------------------------------------------------------
# candle status (and candle update, which prints the same table)
# --------------------------------------------------------------------------------------

ERROR = "binance: unreachable [GET https://data-api.binance.vision/api/v3/klines] (ConnectError)"


def _status_values(home) -> list[str]:
    status = data.status(Settings(home=home), now=NOW)
    values = ["source", "required", "rows", "newest", "age", "state"]
    for name, r in status.iterrows():
        values += [name, f"{int(r['rows']):,}", pd.Timestamp(r["last"]).strftime("%Y-%m-%d %H:%M"),
                   f"{r['age_hours']:.1f} h", r["state"]]  # fmt: skip
    return values


def _cache_with_an_error(home) -> None:
    write_raw_cache(home)
    store = TableStore(Settings(home=home).raw_dir, "btc_1h")
    store.write_meta({**store.read_meta(), "last_error": ERROR})


@WIDTHS
def test_status_prints_every_value_whole(home, env, width):
    _cache_with_an_error(home)
    text = _run(["status"], env)
    _assert_whole(text, width, _status_values(home))
    assert "Ledger: empty" in text


@WIDTHS
def test_update_prints_every_value_whole(home, monkeypatch, env, width):
    t = pd.Timestamp("2021-01-01 02:00", tz="UTC")
    results = [UpdateResult("btc_1d_bitstamp", True, 12, 1_234_567, t, t, 0.1, None),
               UpdateResult("dvol", True, 0, 1000, t, t, 12.3, "deribit: 3 days missing (kept)")]  # fmt: skip

    def fake_update(names=None, *, full=False, settings=None):
        _cache_with_an_error(home)
        return {r.name: r for r in results}

    monkeypatch.setattr(data, "update", fake_update)
    monkeypatch.setattr(cli, "update_market", lambda *a, **kw: dict.fromkeys(range(8)))
    text = _run(["update"], env)
    values = ["result", "rows added", "seconds", "btc_1d_bitstamp", "ok", "ok, with warning", "1,234,567",
              "2021-01-01 02:00", "12.3"]  # fmt: skip
    _assert_whole(text, width, values + _status_values(home))


# --------------------------------------------------------------------------------------
# wide output is as it was
# --------------------------------------------------------------------------------------

WIDE_FORECAST = """\
Bitcoin: $46,912 at 2026-12-11 10:03 UTC (Binance)
Forecast issued 2026-12-11 10:04 UTC from the hourly close at 2026-12-11 10:00 UTC ($46,880); model: final (calibrated ensemble).
┏━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ horizon ┃ by                   ┃  median ┃         80% range ┃         95% range ┃ P(higher) ┃ always up ┃
┡━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩
│ 1 day   │ 2026-12-12 10:00 UTC │ $46,939 │ $44,649 - $49,301 │ $42,132 - $51,349 │       52% │       52% │
│ 7 days  │ 2026-12-18 10:00 UTC │ $47,210 │ $41,870 - $53,064 │ $38,905 - $57,118 │       53% │       54% │
│ 30 days │ 2027-01-10 10:00 UTC │ $47,802 │ $36,455 - $62,377 │ $31,020 - $72,946 │       55% │       57% │
└─────────┴──────────────────────┴─────────┴───────────────────┴───────────────────┴───────────┴───────────┘
P(higher): the forecast's chance of a close above the starting price. Always up: how often the price did close higher over that horizon in the backtest. The tool has shown no ability to call direction beyond that base rate.

Track record of live forecasts (ledger):
  3 forecasts issued, none matured yet; the first result is due 2026-12-12 03:00 UTC.
Backtest 2016-01-01 to 2026-12-10, CRPS skill vs rw_ewma and rw_hist: 1 day +1.0% (p<0.001) and +3.4% (p<0.001), a small but clear edge. 80% ranges held 79.2%.
Report: /tmp/candle/reports/latest.html
Public page: /tmp/candle/reports/site/index.html
Not financial advice. The ranges describe uncertainty; they are not a prediction of direction and not a recommendation to do anything."""

WIDE_STATUS = """\
Data cache
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃ source          ┃ required ┃   rows ┃ newest           ┃    age ┃ state ┃ last error ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│ btc_1h          │ yes      │ 17,533 │ 2021-01-01 02:00 │  1.2 h │ ok    │            │
│ btc_1d_bitstamp │          │  1,307 │ 2020-12-31 00:00 │ 27.2 h │ ok    │            │
│ onchain         │          │  2,192 │ 2020-12-31 00:00 │ 27.2 h │ ok    │            │
│ funding         │          │  1,438 │ 2021-01-01 00:00 │  3.2 h │ ok    │            │
│ dvol            │          │  6,795 │ 2021-01-01 02:00 │  1.2 h │ ok    │            │
│ fng             │          │  1,063 │ 2021-01-01 00:00 │  3.2 h │ ok    │            │
│ macro           │          │    784 │ 2020-12-31 00:00 │ 27.2 h │ ok    │            │
│ stablecoins     │          │  1,157 │ 2020-12-31 00:00 │ 27.2 h │ ok    │            │
│ wiki            │          │  2,011 │ 2020-12-31 00:00 │ 27.2 h │ ok    │            │
└─────────────────┴──────────┴────────┴──────────────────┴────────┴───────┴────────────┘"""

WIDE_BOARD = """\
1 day ahead: every model on the 3,989 origins all of them share
┏━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┓
┃ model        ┃ role       ┃  CRPS ┃ vs rw_ewma ┃      p ┃ vs rw_hist ┃      p ┃ 80% held ┃ 95% held ┃ hit rate ┃ always up ┃ p vs up ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━┩
│ final        │ final      │ 1.510 │     +1.23% │ <0.001 │     +3.41% │  0.420 │    79.2% │    94.8% │    52.1% │     53.2% │   0.007 │
│ ens_weighted │ ensemble   │ 1.530 │     +0.92% │  0.031 │     +2.94% │ <0.001 │    78.8% │    94.5% │    52.3% │     53.2% │   0.180 │
│ ens_equal    │ ensemble   │ 1.550 │     +0.61% │  0.420 │     +2.47% │  0.007 │    78.4% │    94.2% │    52.5% │     53.2% │  <0.001 │
│ garch        │ member     │ 1.570 │     +0.30% │ <0.001 │     +2.00% │  0.180 │    78.0% │    93.9% │    52.7% │     53.2% │   0.031 │
│ har          │ member     │ 1.590 │     -0.01% │  0.007 │     +1.53% │ <0.001 │    77.6% │    93.6% │    52.9% │     53.2% │   0.420 │
│ gbm_vol      │ member     │ 1.610 │     -0.32% │  0.180 │     +1.06% │  0.031 │    77.2% │    93.3% │    53.1% │     53.2% │  <0.001 │
│ chronos      │ challenger │ 1.630 │     -0.63% │ <0.001 │     +0.59% │  0.420 │    76.8% │    93.0% │    53.3% │     53.2% │   0.007 │
│ rw_ewma      │ benchmark  │ 1.650 │          - │      - │     +0.12% │ <0.001 │    76.4% │    92.7% │    53.5% │     53.2% │   0.180 │
│ rw_hist      │ benchmark  │ 1.670 │     -1.25% │  0.420 │          - │      - │    76.0% │    92.4% │    53.7% │     53.2% │  <0.001 │
└──────────────┴────────────┴───────┴────────────┴────────┴────────────┴────────┴──────────┴──────────┴──────────┴───────────┴─────────┘"""

WIDE_FAILED = """\
Failed blocks (these origins have no forecast from that model)
┏━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ model   ┃ block start ┃ phase   ┃ error                                                                                                  ┃
┡━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ gbm_vol │ 2024-03-04  │ predict │ LightGBMError: Check failed: (num_data) > (0) at                                                       │
│         │             │         │ /Users/runner/work/LightGBM/LightGBM/src/io/dataset.cpp, line 39                                       │
└─────────┴─────────────┴─────────┴────────────────────────────────────────────────────────────────────────────────────────────────────────┘"""


def _plain(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines())


def _block(text: str, first: str) -> str:
    """The lines from the one starting with ``first`` to the end of that table."""
    lines = _plain(text).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(first))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("└"))
    return "\n".join(lines[start : end + 1])


@pytest.mark.parametrize("env", [_env(None, terminal=False), _env(110, terminal=True)], ids=["piped", "terminal-110"])
def test_wide_output_is_unchanged(home, monkeypatch, env):
    _fake_forecast(monkeypatch)
    assert _plain(_run(["forecast", "--no-update"], env)) == WIDE_FORECAST
    write_raw_cache(home)
    assert _block(_run(["status"], env), "Data cache") == WIDE_STATUS
    if env["TTY_COMPATIBLE"] is None:  # the leaderboard needs more than 110 columns
        _fake_backtest(monkeypatch, home)
        backtest = _run(["backtest", "--no-tsfm"], env)
        assert _block(backtest, "Failed blocks") == WIDE_FAILED
        assert _block(backtest, "1 day ahead") == WIDE_BOARD
