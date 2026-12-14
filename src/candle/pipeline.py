"""Candle's public forecast, verification and reporting entry points.

The default workflow is Tide. No registry, historical competition, ensemble state
or legacy live ledger participates. The original research routines below remain
available for explicit historical experiments and compatibility with saved runs.

Historical research workflow:

* :func:`archived_backtest` builds the midnight dataset, runs every selected forecaster through
  :func:`candle.backtest.engine.walk_forward` (worker processes, block cache), combines the
  ensemble members with :func:`candle.backtest.ensemble.run`, fits the ensemble state as of the
  last midnight origin, scores everything with :func:`candle.backtest.metrics.evaluate`,
  publishes the result as one run directory and then removes cached blocks made with an older
  :func:`code_fingerprint` (:func:`prune_block_cache`).
* :func:`archived_forecast` refreshes the data, brings that run up to the latest midnight origin
  (reusing it untouched when nothing changed), fits every forecaster once on the midnight
  dataset and predicts the live origin from a dataset anchored at the newest hourly close
  (:func:`candle.backtest.engine.fit_predict`), combines and calibrates with the saved state,
  computes the separate hourly risk estimates, writes the live forecast, appends it to the
  ledger and renders the report and dashboard.
* :func:`build_report_data` assembles the report input from saved artifacts only, so
  ``candle report`` re-renders without running a model.

Process rules: this process never imports PyTorch or LightGBM. Registered forecasters run
in engine workers. The hourly historical replay runs locally. The live daily forecast uses the
same forecasters, ensemble and calibration code as the backtest; only the anchor hour of the
dataset it predicts from differs.

Artifact layout (under ``settings.artifacts_dir``)::

    backtest/                         the engine's block cache (one parquet file per model and block),
                                      keyed on :func:`code_fingerprint`
    runs/<run_id>/                    one completed backtest run, written in full, then published
        run.json                      what ran, on which data and code, library versions, the
                                      ensemble configuration, the median-vs-no-change test, timings
        failures.json                 every failed block, with its traceback
        closes.parquet                daily closes of the midnight dataset (the outcomes)
        ensemble_forecasts.parquet    ens_equal, ens_weighted and final (one row per origin and horizon)
        ensemble_history.parquet      every ensemble state of the walk (weights, CRPS, spread factors)
        ensemble_state.json           the state fitted as of the last midnight origin (used live)
        evaluation/<name>/<table>.parquet   metrics.evaluate tables: rw_ewma, rw_hist (benchmarks)
                                      and, when the backtest reaches past it, the same after
                                      Chronos' training cutoff (rw_ewma_post_cutoff, rw_hist_post_cutoff)
    current.json                      which run is current; replaced atomically once a run is complete
    live/forecast.json                the latest live forecast: every model at the live origin
    ledger.jsonl                      every live forecast ever issued (see :mod:`candle.ledger`)
    shadow.jsonl                      on-time experimental hourly forecasts, separate from the daily ensemble

Member forecasts are not copied out of the block cache: ``backtest/`` is itself an artifact.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import __version__, data
from .config import Settings
from .core import (
    BASELINES,
    CHALLENGERS,
    HORIZONS,
    INTERVALS,
    QUANTILE_LEVELS,
    Dataset,
    ForecastSet,
    level_index,
    utc_timestamp,
)
from .data import DataMissing, SourceError, UpdateResult
from .features import build_dataset
from .intelligence import get_intelligence
from .market import market_snapshot, price_history
from .news import get_news
from .report import SCHEMA_VERSION, render_report, render_site, validate_report_data
from .report.takeaways import Edge, edge_verdict
from .tide import service as tide

if TYPE_CHECKING:
    from .backtest.engine import BlockFailure, WalkForwardResult
    from .backtest.ensemble import EnsembleState
    from .backtest.metrics import Evaluation
    from .models import Factory


# Keep the historical Python hooks available without loading their dependencies
# in the current forecasting process.
def walk_forward(*args, **kwargs):
    from .backtest.engine import walk_forward as run
    return run(*args, **kwargs)


def fit_predict(*args, **kwargs):
    from .backtest.engine import fit_predict as run
    return run(*args, **kwargs)


def forecast_direction(*args, **kwargs):
    from .direction import forecast_direction as run
    return run(*args, **kwargs)


def record_and_score(*args, **kwargs):
    from .shadow import record_and_score as run
    return run(*args, **kwargs)

__all__ = [
    "BacktestOptions",
    "BacktestOutcome",
    "ForecastOptions",
    "ForecastOutcome",
    "PipelineError",
    "Reporter",
    "SavedRun",
    "artifact_status",
    "backtest_headline",
    "build_report_data",
    "check_hourly_data",
    "chronos_after_cutoff",
    "code_fingerprint",
    "conclusions",
    "dataset_digest",
    "ensure_backtest",
    "forecast_summary",
    "forecaster_versions",
    "hourly_review",
    "intelligence_review",
    "indicators",
    "leaderboard_table",
    "library_versions",
    "live_dataset",
    "load_live",
    "load_raw",
    "load_run",
    "midnight_dataset",
    "newest_hourly_close",
    "refresh_headlines",
    "render_latest_report",
    "role_of",
    "run_backtest",
    "run_forecast",
    "select_factories",
    "utc_now",
]

log = logging.getLogger("candle.pipeline")

#: Layout versions of run.json / current.json and of live/forecast.json.
RUN_FORMAT = 1
LIVE_FORMAT = 1

#: Benchmarks every score is reported against; the first is the report's benchmark.
BENCHMARKS: tuple[str, ...] = ("rw_ewma", "rw_hist")
PRIMARY_BENCHMARK = BENCHMARKS[0]
#: First origin after Chronos-3's stated training cutoff (2025-01-15).
CHRONOS_CUTOFF_START = "2025-01-16"
#: Forecasters that need the optional PyTorch extra.
TSFM_MODELS: tuple[str, ...] = ("chronos",)
#: The tables of a :class:`~candle.backtest.metrics.Evaluation`.
EVAL_TABLES: tuple[str, ...] = ("scores", "common_scores", "by_year", "calibration", "pit_hist", "rolling")
#: Display order of roles (the report's ``ROLES``).
ROLE_ORDER: tuple[str, ...] = ("final", "ensemble", "member", "challenger", "benchmark")
#: Daily closes handed to the report; matured one-day backtest forecasts shown in it.
HISTORY_DAYS = 400
RECENT_FORECASTS = 120

_HOUR = pd.Timedelta(hours=1)
_DAY = pd.Timedelta(days=1)
_Z90 = float(ndtri(0.9))
_VERSIONED_PACKAGES = (
    "numpy", "pandas", "scipy", "statsmodels", "arch", "lightgbm", "scikit-learn", "pyarrow", "torch",
    "chronos-forecasting", "transformers",
)  # fmt: skip
#: Libraries whose versions are part of :func:`code_fingerprint`: the ones the forecasters
#: and the engine compute with (a new version can change a cached block's numbers).
FINGERPRINT_LIBRARIES: tuple[str, ...] = (
    "numpy", "pandas", "scipy", "statsmodels", "arch", "lightgbm", "scikit-learn", "torch",
    "chronos-forecasting", "transformers",
)  # fmt: skip
#: Engine source files that are part of :func:`code_fingerprint`, relative to the package.
FINGERPRINT_ENGINE_FILES: tuple[str, ...] = ("backtest/engine.py", "backtest/_engine_worker.py")

#: Short names of the raw tables, for the report's source list.
SOURCE_LABELS: dict[str, str] = {
    "btc_1h": "Bitcoin hourly price (Binance BTCUSDT)",
    "btc_1d_bitstamp": "Bitcoin daily price history (Bitstamp, before 2017-08)",
    "onchain": "On-chain activity and valuation (Coin Metrics)",
    "funding": "Perpetual funding rates (Binance)",
    "dvol": "Implied volatility, DVOL (Deribit)",
    "fng": "Fear & Greed index (alternative.me)",
    "macro": "Stocks, dollar, gold, rates (Yahoo Finance)",
    "stablecoins": "Stablecoin supply (DefiLlama)",
    "wiki": "Wikipedia page views of 'Bitcoin'",
}

#: Markets of the live tickers :func:`candle.data.latest_price` tries, by source name.
_TICKER_LABELS: dict[str, str] = {
    "binance": "Binance BTCUSDT",
    "coinbase": "Coinbase BTC-USD",
    "kraken": "Kraken BTC/USD",
    "bitstamp": "Bitstamp BTC/USD",
}

#: Indicators shown in the report: feature, label, kind, transform of the feature value, meaning.
_INDICATORS: tuple[tuple[str, str, str, Callable[[float], float], str], ...] = (
    ("px_ret_30d", "Price change, 30 days", "signed_percent", np.expm1,
     "How far the price moved over the last 30 days; past trends have carried little information about the next move."),
    ("px_ma200_dist", "Distance from 200-day average", "signed_percent", np.expm1,
     "How far the price sits above or below its average of the last 200 days."),
    ("px_drawdown", "Distance from all-time high", "signed_percent", np.expm1,
     "How far the price is below the highest daily close so far."),
    ("vol_rv_30d", "Realized volatility, 30 days", "percent", float,
     "Typical daily move over the last month, measured from hourly prices; the best single guide to the coming range."),
    ("drv_dvol", "Implied volatility (Deribit DVOL)", "percent", float,
     "Typical daily move the options market is pricing in for the next 30 days."),
    ("drv_funding_7d", "Funding rate, 7-day mean, per year", "signed_percent", lambda x: 3 * 365 * x,
     "What leveraged long positions on perpetual futures pay short ones, as a yearly rate (the exchange's "
     "neutral level is about 11%); high means crowded longs, negative means crowded shorts."),
    ("sent_fng", "Fear & Greed index", "number", lambda x: 100.0 * x,
     "A 0-100 sentiment gauge built from volatility, momentum, social media and surveys."),
    ("oc_mvrv_z", "MVRV z-score", "number", float,
     "Market value against the value at which coins last moved, compared with the last four years; high values have marked expensive markets."),
)  # fmt: skip


class PipelineError(RuntimeError):
    """An expected condition that stops a command, with a message saying what to do about it."""


class Reporter:
    """How the pipeline tells its caller what it is doing.  The default only logs; the CLI
    subclasses it to print messages and progress bars."""

    def info(self, message: str) -> None:
        log.info(message)

    def warning(self, message: str) -> None:
        log.warning(message)

    def start(self, label: str) -> None:
        """A long step with progress begins (walk-forward, live fit)."""
        log.info(label)

    def progress(self, done: int, total: int, model: str) -> None:
        """``done`` of ``total`` worker tasks have finished; the last was for ``model``."""

    def stop(self) -> None:
        """The long step announced by :meth:`start` has ended."""


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------


def utc_now() -> pd.Timestamp:
    """The current time (a function, so tests can replace the clock)."""
    return utc_timestamp(pd.Timestamp.now(tz="UTC"))


def _iso(ts: Any) -> str:
    return utc_timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(x: Any) -> float | None:
    """A finite float, or None for missing / NaN values (JSON has no NaN)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _stamp(ts: pd.Timestamp) -> str:
    return utc_timestamp(ts).strftime("%Y%m%dT%H%M%SZ")


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    """Write via ``write(tmp)`` to a temporary sibling, then rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    _atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def library_versions() -> dict[str, str | None]:
    """Versions of candle, Python and the numerical libraries (read from package metadata, so
    nothing is imported)."""
    out: dict[str, str | None] = {"candle": __version__, "python": platform.python_version()}
    for name in _VERSIONED_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


# --------------------------------------------------------------------------------------
# fingerprints, roles, model selection
# --------------------------------------------------------------------------------------


def code_fingerprint(
    package_dir: Path | str | None = None, versions: Mapping[str, str | None] | None = None
) -> str:
    """SHA-256 over the source of ``candle/core.py``, every ``candle/models/*.py``, the
    walk-forward engine (:data:`FINGERPRINT_ENGINE_FILES`) and the versions of
    :data:`FINGERPRINT_LIBRARIES` (``versions``, default :func:`library_versions`; a library
    that is not installed counts as absent).

    It is the engine cache's ``data_key``: a change to the contract, any model, the engine or
    one of those libraries starts a fresh tournament.  (Revised or new data needs nothing: the
    engine checks each cached block against a digest of the data it saw.)
    """
    root = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    files = [root / "core.py", *sorted((root / "models").glob("*.py")), *(root / f for f in FINGERPRINT_ENGINE_FILES)]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    versions = library_versions() if versions is None else versions
    libraries = {name: versions.get(name) for name in FINGERPRINT_LIBRARIES}
    digest.update(json.dumps(libraries, sort_keys=True).encode())
    return digest.hexdigest()


def prune_block_cache(cache_dir: Path | str, data_key: str) -> tuple[int, int]:
    """Remove the engine's cached blocks made with another :func:`code_fingerprint`.

    Looks only at ``<cache_dir>/<model>/<key>/`` folders and removes one only when its
    ``manifest.json`` reads as an object whose ``data_key`` is text other than ``data_key``.
    Symbolic links are never followed or removed, nor anything without a readable manifest.
    Returns how many folders were removed and their size in bytes.
    """
    root = Path(cache_dir)
    if not root.is_dir() or root.is_symlink():
        return 0, 0
    resolved = root.resolve()
    removed, size = 0, 0
    for model_dir in sorted(root.iterdir()):
        if model_dir.is_symlink() or not model_dir.is_dir():
            continue
        for key_dir in sorted(model_dir.iterdir()):
            if key_dir.is_symlink() or not key_dir.is_dir() or key_dir.resolve().parent.parent != resolved:
                continue
            try:
                manifest = json.loads((key_dir / "manifest.json").read_text())
            except (OSError, ValueError):
                continue
            key = manifest.get("data_key") if isinstance(manifest, dict) else None
            if not isinstance(key, str) or key == data_key:
                continue
            files = [f for f in key_dir.rglob("*") if f.is_file() and not f.is_symlink()]
            bytes_here = sum(f.stat().st_size for f in files)
            shutil.rmtree(key_dir)
            removed, size = removed + 1, size + bytes_here
    return removed, size


def dataset_digest(ds: Dataset) -> str:
    """SHA-256 of a dataset's index, column names and every bars and features value."""
    digest = hashlib.sha256(ds.index.asi8.tobytes())
    for frame in (ds.bars, ds.features):
        digest.update(json.dumps([[str(c), str(t)] for c, t in frame.dtypes.items()]).encode())
        values = frame.to_numpy(dtype=float, copy=True)
        values[np.isnan(values)] = np.nan  # one bit pattern for every NaN
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def role_of(name: str) -> str:
    """The part a model plays: final, ensemble, member, challenger or benchmark."""
    from .backtest.ensemble import ENS_EQUAL, ENS_WEIGHTED, FINAL

    if name == FINAL:
        return "final"
    if name in (ENS_EQUAL, ENS_WEIGHTED):
        return "ensemble"
    if name in BASELINES:
        return "benchmark"
    if name in CHALLENGERS:
        return "challenger"
    return "member"


def _role_rank(name: str) -> int:
    return ROLE_ORDER.index(role_of(name))


def select_factories(
    models: Sequence[str] | None = None,
    *,
    tsfm: bool = True,
    registry: Mapping[str, Factory] | None = None,
) -> dict[str, Factory]:
    """The forecasters to run, in registry order.

    ``models`` picks a subset (the benchmarks are always added: every score is measured
    against them); ``tsfm=False`` leaves out the PyTorch-based forecasters.  Raises
    :class:`PipelineError` for an unknown name or a selection without any ensemble member.
    """
    from .models import get_registry, member_names

    available = dict(registry if registry is not None else get_registry(include_optional=tsfm))
    if not tsfm:
        for name in TSFM_MODELS:
            available.pop(name, None)
    if models:
        wanted = [m for m in models if tsfm or m not in TSFM_MODELS]
        unknown = [m for m in wanted if m not in available]
        if unknown:
            raise PipelineError(
                f"unknown model(s) {', '.join(unknown)}; available: {', '.join(available)}"
                + ("" if tsfm else " (chronos is excluded by --no-tsfm)")
            )
        chosen = set(wanted) | set(BASELINES)
        available = {name: f for name, f in available.items() if name in chosen}
    missing = [b for b in BASELINES if b not in available]
    if missing:
        raise PipelineError(f"the benchmarks {', '.join(missing)} are not in the forecaster registry")
    if not member_names(available):
        raise PipelineError(
            "the selection has no ensemble member; include at least one of "
            + ", ".join(member_names(get_registry(include_optional=False)))
        )
    return available


def forecaster_versions(factories: Mapping[str, Factory]) -> dict[str, str]:
    """``name -> version`` (builds each forecaster once; constructors are light by contract)."""
    return {name: str(factory().version) for name, factory in factories.items()}


# --------------------------------------------------------------------------------------
# data and datasets
# --------------------------------------------------------------------------------------


def load_raw(settings: Settings) -> dict[str, pd.DataFrame]:
    """Every cached raw table; :class:`PipelineError` if the required hourly prices are absent."""
    try:
        return data.load_all(settings)
    except DataMissing as exc:
        raise PipelineError(f"no data yet: run `candle update` to download it ({exc})") from exc


def midnight_dataset(raw: Mapping[str, pd.DataFrame], settings: Settings) -> Dataset:
    """Daily bars closing at 00:00 UTC (from ``settings.history_start``): the backtest's dataset."""
    return build_dataset(raw, anchor_hour=0, start=settings.history_start)


def newest_hourly_close(raw: Mapping[str, pd.DataFrame]) -> pd.Timestamp:
    """Close time of the newest complete hourly bar (``btc_1h`` stamps bars at their open)."""
    return utc_timestamp(raw["btc_1h"].index[-1] + _HOUR)


def live_dataset(raw: Mapping[str, pd.DataFrame], settings: Settings) -> Dataset:
    """Daily bars closing at the hour of the newest hourly close; its last row is the live origin."""
    close = newest_hourly_close(raw)
    ds = build_dataset(raw, anchor_hour=close.hour, start=settings.history_start)
    if ds.index[-1] != close:
        raise PipelineError(
            f"the live dataset ends at {_iso(ds.index[-1])}, not at the newest hourly close {_iso(close)}; "
            "the hourly table may have a gap at its end (run `candle update`)"
        )
    return ds


def check_hourly_data(
    settings: Settings, *, now: pd.Timestamp, update: Mapping[str, UpdateResult] | None = None
) -> pd.Timestamp:
    """The newest hourly close; :class:`PipelineError` if the hourly prices are missing or stale.

    "Stale" uses the data module's limit for ``btc_1h`` (3 hours after the newest bar opened).
    ``update`` is the result of the update just attempted (None: none was attempted).
    """
    row = data.status(settings, now=now).loc["btc_1h"]
    if row["state"] == "missing":
        raise PipelineError("no data yet: run `candle update` to download the price history (about half a minute)")
    close = utc_timestamp(row["last"] + _HOUR)
    if row["state"] == "stale":
        age = (now - close) / _HOUR
        message = (
            f"the newest hourly price closed at {close:%Y-%m-%d %H:%M} UTC, {age:.1f} hours old; "
            "a forecast needs a price from the last few hours."
        )
        result = None if update is None else update.get("btc_1h")
        if update is None:
            message += " Run `candle update` first, or run `candle forecast` without --no-update."
        elif result is not None and not result.ok:
            message += (
                f" Updating it failed: {result.error}. If its exchange stays unreachable, run "
                "`candle update --full --source btc_1h` when Binance is available. Tide requires BTC/USDT."
            )
        else:
            message += " The exchange has not published newer hourly bars; try again later."
        raise PipelineError(message)
    return close


# --------------------------------------------------------------------------------------
# saved runs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SavedRun:
    """A published backtest run, read back from ``artifacts/runs/<run_id>``."""

    run_id: str
    path: Path
    meta: dict[str, Any]
    evaluations: dict[str, dict[str, pd.DataFrame]]
    state: EnsembleState

    def ensemble_forecast(self, name: str = "final") -> ForecastSet:
        """One of ``ens_equal``, ``ens_weighted``, ``final`` over the whole backtest."""
        frame = pd.read_parquet(self.path / "ensemble_forecasts.parquet", filters=[("model", "==", name)])
        if frame.empty:
            raise PipelineError(f"run {self.run_id} has no forecasts of {name!r}")
        return ForecastSet.from_frame(frame.drop(columns="model"), name)

    def closes(self) -> pd.Series:
        """Daily closes of the midnight dataset the run was scored on."""
        return pd.read_parquet(self.path / "closes.parquet")["close"]

    def history(self) -> pd.DataFrame:
        """Every ensemble state of the walk as a tidy frame (see ``ensemble.history_frame``)."""
        return pd.read_parquet(self.path / "ensemble_history.parquet")

    def failures(self) -> list[dict[str, str]]:
        return _read_json(self.path / "failures.json")


def _pointer(settings: Settings) -> Path:
    return settings.artifacts_dir / "current.json"


def load_run(settings: Settings, *, missing_ok: bool = False) -> SavedRun | None:
    """The current backtest run; :class:`PipelineError` (or None with ``missing_ok``) if none."""
    from .backtest.ensemble import EnsembleState

    pointer = _pointer(settings)
    if not pointer.exists():
        if missing_ok:
            return None
        raise PipelineError("no backtest yet: run `candle backtest` (or `candle forecast`, which runs it first)")
    try:
        ref = _read_json(pointer)
        path = settings.artifacts_dir / ref["path"]
        meta = _read_json(path / "run.json")
        if meta.get("format") != RUN_FORMAT:
            raise ValueError(f"run format {meta.get('format')!r}, expected {RUN_FORMAT}")
        evaluations = {
            name: {table: pd.read_parquet(path / "evaluation" / name / f"{table}.parquet") for table in EVAL_TABLES}
            for name in meta["evaluations"]
        }
        state = EnsembleState.from_dict(_read_json(path / "ensemble_state.json"))
    except (OSError, ValueError, KeyError) as exc:
        if missing_ok:
            log.warning("ignoring the unreadable backtest run (%s); it will be recomputed", exc)
            return None
        raise PipelineError(f"the saved backtest is unreadable ({exc}); run `candle backtest --fresh`") from exc
    return SavedRun(meta["run_id"], path, meta, evaluations, state)


def _save_run(
    settings: Settings,
    run_id: str,
    *,
    meta: dict[str, Any],
    failures: list[BlockFailure],
    closes: pd.Series,
    ensemble_forecasts: Mapping[str, ForecastSet],
    history: pd.DataFrame,
    state: EnsembleState,
    evaluations: Mapping[str, Evaluation],
) -> SavedRun:
    """Write a run into a private directory, rename it into place, then point ``current.json`` at it."""
    runs = settings.artifacts_dir / "runs"
    partial = runs / f".{run_id}.partial"
    final = runs / run_id
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    (partial / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    (partial / "failures.json").write_text(json.dumps([f.to_dict() for f in failures], indent=2) + "\n")
    closes.rename("close").to_frame().to_parquet(partial / "closes.parquet")
    frames = []
    for name, fs in ensemble_forecasts.items():
        frame = fs.to_frame()
        frame.insert(0, "model", name)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(partial / "ensemble_forecasts.parquet", index=False)
    history.to_parquet(partial / "ensemble_history.parquet", index=False)
    (partial / "ensemble_state.json").write_text(json.dumps(state.to_dict(), indent=2) + "\n")
    for name, ev in evaluations.items():
        folder = partial / "evaluation" / name
        folder.mkdir(parents=True)
        for table in EVAL_TABLES:
            getattr(ev, table).to_parquet(folder / f"{table}.parquet", index=False)
    os.rename(partial, final)
    previous = load_run(settings, missing_ok=True)
    _write_json(_pointer(settings), {"format": RUN_FORMAT, "run_id": run_id, "path": f"runs/{run_id}"})
    keep = {run_id} | ({previous.run_id} if previous is not None else set())
    for entry in runs.iterdir():
        if entry.name not in keep:
            shutil.rmtree(entry, ignore_errors=True)
    saved = load_run(settings)
    assert saved is not None and saved.run_id == run_id
    return saved


# --------------------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------------------


def median_vs_no_change(fs: ForecastSet, ds: Dataset) -> dict[str, dict[str, Any]]:
    """Per horizon: is the forecast's median a better point forecast than "no change"?

    On the origins where ``fs`` has a forecast and the outcome is known (the origins its
    scores are computed on), the Diebold-Mariano test of ``|y - median| - |y|``, with the two
    mean misses.  Keys are horizons as text; ``p_value`` is None when the test cannot be run.
    """
    from .backtest.metrics import diebold_mariano

    out: dict[str, dict[str, Any]] = {}
    for h in fs.horizons:
        q = fs.hslice(h)
        y = ds.target(h).reindex(fs.origins).to_numpy(dtype=float)
        ok = np.isfinite(q).all(axis=1) & np.isfinite(y)
        y, median = y[ok], q[ok, level_index(0.5)]
        miss, no_change = np.abs(y - median), np.abs(y)
        p = diebold_mariano(miss - no_change, h)[1] if ok.any() else float("nan")
        out[str(h)] = {
            "n": int(ok.sum()),
            "median_mae": _num(miss.mean()) if ok.any() else None,
            "no_change_mae": _num(no_change.mean()) if ok.any() else None,
            "p_value": _num(p),
        }
    return out


@dataclass(frozen=True)
class BacktestOptions:
    """Tide uses a fixed split. The worker options only apply to explicit archival tests."""

    start: str | None = None
    models: tuple[str, ...] | None = None
    n_jobs: int = -1
    fresh: bool = False
    tsfm: bool = True


@dataclass(frozen=True, eq=False)
class BacktestOutcome:
    """A backtest run plus what the live forecast needs from it.

    ``walk`` is the walk-forward result, or None when an up-to-date run was reused as it was.
    """

    saved: SavedRun
    ds: Dataset
    factories: dict[str, Factory]
    members: tuple[str, ...]
    walk: WalkForwardResult | None
    reused: bool
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.saved.run_id


def run_backtest(
    settings: Settings,
    options: BacktestOptions = BacktestOptions(),
    *,
    reporter: Reporter | None = None,
) -> tide.Results:
    """Verify the same fixed model that serves every current forecast."""
    if options.models not in (None, (tide.MODEL,)):
        raise PipelineError("Only tide_v1 is supported. Omit --models to verify Tide.")
    try:
        return tide.backtest(settings, options, reporter or Reporter())
    except (ValueError, SourceError, OSError) as exc:
        raise PipelineError(str(exc)) from exc


def archived_backtest(
    settings: Settings,
    options: BacktestOptions = BacktestOptions(),
    *,
    now: Any = None,
    raw: Mapping[str, pd.DataFrame] | None = None,
    ds: Dataset | None = None,
    reporter: Reporter | None = None,
    registry: Mapping[str, Factory] | None = None,
) -> BacktestOutcome:
    """Reproduce a historical research tournament in an explicitly chosen home.

    Incremental: completed blocks come from the engine's cache under ``artifacts/backtest``,
    keyed on :func:`code_fingerprint` (model, contract and engine code, library versions) and
    checked against the data they saw.  Once the run is published, cached blocks of an older
    fingerprint are removed.
    """
    from .backtest.engine import WalkForwardConfig
    from .backtest.ensemble import FINAL, OUTPUTS, fit_state, run as run_ensemble
    from .backtest.metrics import evaluate
    from .models import member_names

    reporter = reporter or Reporter()
    now = utc_now() if now is None else utc_timestamp(now)
    timings: dict[str, float] = {}
    clock = time.perf_counter()
    if ds is None:
        raw = load_raw(settings) if raw is None else raw
        timings["load_data"] = time.perf_counter() - clock
        clock = time.perf_counter()
        ds = midnight_dataset(raw, settings)
        timings["dataset"] = time.perf_counter() - clock
    factories = select_factories(options.models, tsfm=options.tsfm, registry=registry)
    members = tuple(member_names(factories))
    start = utc_timestamp(options.start or settings.backtest_start)
    if start > ds.index[-1]:
        raise PipelineError(f"the backtest start {start:%Y-%m-%d} is after the newest daily bar {ds.index[-1]:%Y-%m-%d}")
    if start < ds.index[0]:
        raise PipelineError(f"the backtest start {start:%Y-%m-%d} is before the first daily bar {ds.index[0]:%Y-%m-%d}")
    data_key = code_fingerprint()
    config = WalkForwardConfig(
        start=start,
        refit_every=settings.refit_every,
        n_jobs=options.n_jobs,
        cache_dir=settings.artifacts_dir / "backtest",
        data_key=data_key,
        fresh=options.fresh,
    )
    versions = forecaster_versions(factories)
    if any(name in factories for name in TSFM_MODELS) and load_run(settings, missing_ok=True) is None:
        reporter.info(
            "chronos loads its weights from the local Hugging Face cache; the first time it downloads them "
            "(about 93 MB, anonymously) from huggingface.co, the only network access outside `candle update`."
        )
    clock = time.perf_counter()
    reporter.start(f"walk-forward: {len(factories)} models from {start:%Y-%m-%d} to {ds.index[-1]:%Y-%m-%d}")
    try:
        walk = walk_forward(ds, factories, config, progress=reporter.progress)
    finally:
        reporter.stop()
    timings["walk_forward"] = time.perf_counter() - clock
    for model, n in pd.Series([f.model for f in walk.failures]).value_counts().items():
        first = next(f for f in walk.failures if f.model == model)
        reporter.warning(
            f"{model}: {n} of {int(walk.timings.loc[model, 'computed'])} computed blocks failed "
            f"(first at {first.block_start:%Y-%m-%d}, {first.phase}: {first.exc_type}: {first.message})"
        )

    clock = time.perf_counter()
    member_fs = {m: walk.forecasts[m] for m in members}
    ens = run_ensemble(member_fs, ds)
    state = fit_state(member_fs, ds, ds.index[-1])
    timings["ensemble"] = time.perf_counter() - clock

    clock = time.perf_counter()
    forecasts = {**walk.forecasts, **ens.forecasts}
    evaluations = {b: evaluate(forecasts, ds, baseline=b) for b in BENCHMARKS}
    if ds.index[-1] >= utc_timestamp(CHRONOS_CUTOFF_START) and start <= utc_timestamp(CHRONOS_CUTOFF_START):
        for b in BENCHMARKS:
            evaluations[f"{b}_post_cutoff"] = evaluate(forecasts, ds, baseline=b, start=CHRONOS_CUTOFF_START)

    median_test = median_vs_no_change(ens.forecasts[FINAL], ds)
    timings["evaluate"] = time.perf_counter() - clock

    clock = time.perf_counter()
    run_id = f"{_stamp(now)}-{uuid.uuid4().hex[:6]}"
    final_fs = ens.forecasts[FINAL]
    scored = final_fs.origins[np.isfinite(final_fs.hslice(1)).all(axis=1) & ds.target(1).reindex(final_fs.origins).notna().to_numpy()]
    meta: dict[str, Any] = {
        "format": RUN_FORMAT,
        "run_id": run_id,
        "created_at": _iso(now),
        "tool_version": __version__,
        "code_fingerprint": data_key,
        "dataset": {
            "digest": dataset_digest(ds),
            "anchor_hour": 0,
            "first_bar": _iso(ds.index[0]),
            "last_bar": _iso(ds.index[-1]),
            "rows": len(ds),
            "n_features": int(ds.features.shape[1]),
            "meta": {k: str(v) for k, v in ds.meta.items()},
        },
        "config": {
            "start": _iso(start),
            "refit_every": settings.refit_every,
            "n_jobs": options.n_jobs,
            "fresh": options.fresh,
            "tsfm": options.tsfm,
            "models": list(factories),
            "members": list(members),
            "roles": {name: role_of(name) for name in [*factories, *OUTPUTS]},
        },
        "forecaster_versions": versions,
        "ensemble_config": state.config.to_dict(),
        "window": {
            "start": _iso(scored[0]) if len(scored) else None,
            "end": _iso(scored[-1]) if len(scored) else None,
            "last_origin": _iso(ds.index[-1]),
        },
        "evaluations": list(evaluations),
        "median_vs_no_change": median_test,
        "engine": {
            "wall_seconds": walk.wall_seconds,
            "timings": json.loads(walk.timings.reset_index().to_json(orient="records")),
        },
        "failures": {
            "count": len(walk.failures),
            "by_model": {str(k): int(v) for k, v in pd.Series([f.model for f in walk.failures], dtype=object).value_counts().items()},
        },
        "timings": timings,
        "versions": library_versions(),
    }
    saved = _save_run(
        settings,
        run_id,
        meta=meta,
        failures=walk.failures,
        closes=ds.close,
        ensemble_forecasts=ens.forecasts,
        history=ens.history,
        state=state,
        evaluations=evaluations,
    )
    timings["save"] = time.perf_counter() - clock
    # only now that the new run is published: cached blocks of an older fingerprint can never be used again
    removed, size = prune_block_cache(config.cache_dir, data_key)
    meta["cache_pruned"] = {"folders": removed, "bytes": size}
    if removed:
        reporter.info(
            f"Removed {removed} stale block-cache folder{'s' if removed != 1 else ''} ({size / 1e6:,.1f} MB) "
            f"made with older code or libraries from {config.cache_dir}."
        )
    meta["timings"] = timings  # the save step's own time, recorded after the fact
    _write_json(saved.path / "run.json", meta)
    saved = SavedRun(saved.run_id, saved.path, meta, saved.evaluations, saved.state)
    return BacktestOutcome(saved, ds, dict(factories), members, walk, reused=False, timings=timings)


def ensure_backtest(
    settings: Settings,
    *,
    models: Sequence[str] | None,
    tsfm: bool,
    n_jobs: int,
    raw: Mapping[str, pd.DataFrame],
    ds: Dataset,
    now: pd.Timestamp,
    reporter: Reporter,
    registry: Mapping[str, Factory] | None = None,
) -> BacktestOutcome:
    """The current run brought up to ``ds``'s last origin.

    The run is reused untouched when it was made with the same code, ensemble configuration,
    models, start and refit interval on exactly this dataset; otherwise the backtest re-runs (incrementally, through the
    block cache).  Without ``models`` the current run's model selection and start are kept.
    """
    from .models import get_registry, member_names

    current = load_run(settings, missing_ok=True)
    available = registry if registry is not None else get_registry(include_optional=tsfm)
    start = None
    if current is not None:
        start = current.meta["config"]["start"]
        if not models:
            models = [m for m in current.meta["config"]["models"] if m in available]
    factories = select_factories(models, tsfm=tsfm, registry=available)
    if current is not None and _is_up_to_date(current, ds, factories, start, settings):
        return BacktestOutcome(
            current, ds, factories, tuple(member_names(factories)), walk=None, reused=True, timings={}
        )
    if current is None:
        reporter.info(
            "No backtest yet: running the full walk-forward backtest first. This is the slow step "
            "(several minutes); later runs reuse its cached blocks."
        )
    else:
        reporter.info("Bringing the backtest up to the latest daily close (cached blocks are reused).")
    options = BacktestOptions(start=start, models=tuple(factories), n_jobs=n_jobs, tsfm=tsfm)
    return archived_backtest(settings, options, now=now, raw=raw, ds=ds, reporter=reporter, registry=available)


def _is_up_to_date(
    run: SavedRun, ds: Dataset, factories: Mapping[str, Factory], start: str | None, settings: Settings
) -> bool:
    from .backtest.ensemble import EnsembleConfig

    cfg = run.meta["config"]
    return (
        run.meta["code_fingerprint"] == code_fingerprint()
        and run.meta.get("ensemble_config") == json.loads(json.dumps(EnsembleConfig().to_dict()))
        and cfg["models"] == list(factories)
        and cfg["refit_every"] == settings.refit_every
        and cfg["start"] == _iso(start or settings.backtest_start)
        and run.meta["dataset"]["digest"] == dataset_digest(ds)
    )


# --------------------------------------------------------------------------------------
# live forecast
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastOptions:
    """Set update=False for offline operation. The live model is always Tide."""

    update: bool = True
    models: tuple[str, ...] | None = None
    n_jobs: int = -1
    tsfm: bool = True


@dataclass(frozen=True, eq=False)
class ForecastOutcome:
    """The issued live forecast.  ``summary`` is the ``--json`` output (see the README)."""

    live: dict[str, Any]
    summary: dict[str, Any]
    report_path: Path
    latest_path: Path
    backtest_reused: bool
    walk: WalkForwardResult | None
    first_run: bool
    update: dict[str, UpdateResult] | None
    timings: dict[str, float]


def run_forecast(
    settings: Settings,
    options: ForecastOptions = ForecastOptions(),
    *,
    now: Any = None,
    reporter: Reporter | None = None,
    spot: Callable[[], data.LivePrice] | None = None,
    registry: Mapping[str, Factory] | None = None,
) -> ForecastOutcome:
    """Publish Tide. A previous run's model list can never select the live model."""
    if registry is not None or options.models not in (None, (tide.MODEL,)):
        raise PipelineError("Only tide_v1 can issue a live forecast.")
    try:
        return tide.forecast(settings, options, now=now, reporter=reporter or Reporter(), spot=spot)
    except (ValueError, SourceError, OSError) as exc:
        raise PipelineError(f"Tide forecast unavailable. {exc}") from exc


def archived_forecast(
    settings: Settings,
    options: ForecastOptions,
    *,
    now: Any = None,
    reporter: Reporter | None = None,
    spot: Callable[[], data.LivePrice] | None = None,
    registry: Mapping[str, Factory] | None = None,
) -> ForecastOutcome:
    """Reproduce a legacy experiment only when explicitly requested in Python."""
    from .backtest.ensemble import apply_state
    from .intraday import forecast_intraday
    from .ledger import Ledger

    reporter = reporter or Reporter()
    use_clock = now is None
    now = utc_now() if now is None else utc_timestamp(now)
    timings: dict[str, float] = {}
    clock = time.perf_counter()
    results: dict[str, UpdateResult] | None = None
    if options.update:
        reporter.info("Updating the data cache ...")
        results = data.update(settings=settings)
        for r in results.values():
            if not r.ok:
                reporter.warning(f"update of {r.name} failed: {r.error}")
            elif r.error:
                reporter.warning(f"update of {r.name}: {r.error}")
        timings["update"] = time.perf_counter() - clock
    check_hourly_data(settings, now=now, update=results)

    clock = time.perf_counter()
    raw = load_raw(settings)
    ds_mid = midnight_dataset(raw, settings)
    ds_live = live_dataset(raw, settings)
    timings["datasets"] = time.perf_counter() - clock

    clock = time.perf_counter()
    first_run = load_run(settings, missing_ok=True) is None
    bt = ensure_backtest(
        settings, models=options.models, tsfm=options.tsfm, n_jobs=options.n_jobs, raw=raw, ds=ds_mid,
        now=now, reporter=reporter, registry=registry,
    )  # fmt: skip
    timings["backtest"] = time.perf_counter() - clock
    state = bt.saved.state
    if state.as_of != ds_mid.index[-1]:
        raise PipelineError(f"the ensemble state is as of {_iso(state.as_of)}, not the last midnight {_iso(ds_mid.index[-1])}")

    clock = time.perf_counter()
    origin = ds_live.index[-1]
    reporter.start(f"live forecast: fitting {len(bt.factories)} models on data to {ds_mid.index[-1]:%Y-%m-%d %H:%M} UTC")
    try:
        live = fit_predict(
            ds_mid, ds_live, bt.factories, train_end=ds_mid.index[-1], origins=ds_live.index[-1:],
            n_jobs=options.n_jobs, progress=reporter.progress,
        )  # fmt: skip
    finally:
        reporter.stop()
    for f in live.failures:
        reporter.warning(f"{f.model} failed in the live forecast ({f.phase}: {f.exc_type}: {f.message})")
    combined = apply_state(state, {m: live.forecasts[m] for m in bt.members})
    forecasts = {**live.forecasts, **combined}
    timings["live_fit"] = time.perf_counter() - clock

    clock = time.perf_counter()
    fetch = (spot or data.latest_price) if options.update else None
    spot_info = _spot(raw, origin, ds_live.close.iloc[-1], fetch, settings, reporter)
    if use_clock:
        # A first backtest can take minutes. Date the issue and the news check after fitting.
        now = utc_now()
    artifact = _live_artifact(
        now=now, origin=origin, ds_live=ds_live, ds_mid=ds_mid, bt=bt, forecasts=forecasts, state=state,
        failures=live.failures, spot=spot_info, timings=timings,
    )  # fmt: skip
    # Freeze hourly estimates at the exact same close as the daily ensemble.
    # Headlines are fetched separately and never become historical model inputs.
    market = market_snapshot(raw, origin)
    if market is not None:
        exchange = data.load_meta("btc_1h", settings).get("source", "binance")
        market["exchange"] = _TICKER_LABELS.get(exchange, "BTC hourly")
    artifact["market"] = market
    artifact["intraday"] = forecast_intraday(raw["btc_1h"], as_of=origin)
    news = get_news(settings, refresh=options.update, now=now.to_pydatetime())
    if options.update and news["stale"]:
        reporter.warning("No fresh Bitcoin headlines. Check the news timestamps on the dashboard.")
    artifact["news"] = news
    # Date the experimental issue after the model returns. A delayed run may
    # display a snapshot, but cannot backfill an on-time live result.
    _add_hourly_experiment(settings, artifact, raw["btc_1h"], reporter, now=None if use_clock else now)
    # Snapshots have their own capture time. No post-close data enters the models above.
    artifact["intelligence"] = artifact["intelligence_evaluation"] = None
    try:
        artifact["intelligence"] = get_intelligence(
            settings, news=news, refresh=options.update,
            now=None if options.update or use_clock else now.to_pydatetime(),
        )
    except Exception as exc:
        reporter.warning(f"Market observations unavailable: {exc}")
        log.debug("Market refresh failed", exc_info=True)
    if artifact["intelligence"]:
        try:
            from .intel_eval import evaluate_signals

            scores = evaluate_signals(
                settings.artifacts_dir / "intelligence.jsonl", raw["btc_1h"], as_of=origin,
            )
            json.dumps(scores, allow_nan=False)
            artifact["intelligence_evaluation"] = scores
        except Exception as exc:
            reporter.warning(f"Market input comparisons unavailable: {exc}")
            log.debug("Market input evaluation failed", exc_info=True)
    _write_json(_live_path(settings), artifact)
    ledger = Ledger(settings.artifacts_dir / "ledger.jsonl")
    appended = ledger.append(_ledger_record(artifact))
    n_records = len(ledger.read())
    timings["ledger"] = time.perf_counter() - clock

    clock = time.perf_counter()
    report = build_report_data(settings, now=now)
    stamped, latest, _ = _write_reports(settings, report, now, artifact)
    if market is not None:
        prices = price_history(raw, origin, market["exchange"])
        _atomic_write(settings.reports_dir / "bitcoin-prices.csv",
                      lambda tmp: prices.to_csv(tmp, date_format="%Y-%m-%dT%H:%M:%SZ"))
    timings["report"] = time.perf_counter() - clock
    artifact["timings"] = timings
    _write_json(_live_path(settings), artifact)
    summary = forecast_summary(settings, artifact, bt.saved, report_path=stamped, appended=appended, n_records=n_records)
    return ForecastOutcome(
        artifact, summary, stamped, latest, bt.reused, bt.walk, first_run, results, timings
    )


def local_outlook(hourly, origin):
    """Load the historical contest only for a legacy reproduction."""
    from .lab.live import forecast

    return forecast(hourly, origin)


def _add_hourly_experiment(
    settings: Settings, live: dict[str, Any], hourly: pd.DataFrame, reporter: Reporter, *, now: Any = None,
) -> None:
    """Keep the optional hourly model and its records independent of the daily ensemble."""
    live["direction"] = live["shadow"] = None
    try:
        direction = forecast_direction(hourly, as_of=live["origin"])
        if direction is not None:
            if direction["origin"] != live["origin"] or not math.isclose(
                direction["origin_price"], live["origin_price"], rel_tol=1e-9
            ):
                raise ValueError("hourly and daily forecasts must share the same close")
            json.dumps(direction, allow_nan=False)
            live["direction"] = direction
    except Exception as exc:
        reporter.warning(f"Experimental hourly model unavailable: {exc}")
        log.debug("Hourly forecast failed", exc_info=True)
    live["outlook"] = None
    try:
        outlook = local_outlook(hourly, live["origin"])
        if outlook:
            if outlook["origin"] != live["origin"] or not math.isclose(
                    outlook["origin_price"], live["origin_price"], rel_tol=1e-9):
                raise ValueError("local ensemble and daily forecasts must share the same close")
            outlook["regime"] = (live["direction"] or {}).get("regime", "Unknown")
            json.dumps(outlook, allow_nan=False)
            live["outlook"] = outlook
    except Exception as exc:
        reporter.warning(f"Local ensemble unavailable: {exc}")
        log.debug("Local ensemble failed", exc_info=True)
    try:
        issued_at = utc_now() if now is None else utc_timestamp(now)
        shadow = record_and_score(
            settings.artifacts_dir / "shadow.jsonl", live["outlook"] or live["direction"],
            live["outlook"] or live.get("intraday"), hourly, issued_at,
        )
        json.dumps(shadow, allow_nan=False)
        live["shadow"] = shadow
    except Exception as exc:
        reporter.warning(f"Experimental hourly tracking unavailable: {exc}")
        log.debug("Hourly tracking failed", exc_info=True)


def intelligence_review(settings: Settings, *, refresh: bool = False, evaluate: bool = False) -> dict[str, Any]:
    """Inspect or collect research observations, without issuing a forecast."""
    news = get_news(settings, refresh=True) if refresh else None
    result = {"intelligence": get_intelligence(settings, refresh=refresh, news=news)}
    if evaluate:
        from .tide.context import evaluate_context

        result["evaluation"] = evaluate_context(settings, data.load("btc_1h", settings), as_of=utc_now())
    return result


def hourly_review(settings: Settings, *, diagnostics: bool = False) -> dict[str, Any]:
    """Read-only review of the same model used by forecast and dashboard."""
    try:
        return tide.review(settings, utc_now(), diagnostics=diagnostics)
    except (ValueError, SourceError, OSError) as exc:
        raise PipelineError(f"Tide review unavailable. {exc}") from exc


def archived_hourly_review(settings: Settings, *, diagnostics: bool = False) -> dict[str, Any]:
    """Evaluate the hourly model and rescore its ledger without touching the published forecasts."""
    from .shadow import score as score_shadow

    now = utc_now()
    hourly = data.load("btc_1h", settings)
    direction = forecast_direction(hourly, as_of=now)
    outlook = local_outlook(hourly, now)
    result = {
        "outlook": outlook,
        "as_of": _iso(now),
        "direction": direction,
        "shadow": score_shadow(
            settings.artifacts_dir / "shadow.jsonl", hourly, as_of=now, model=(outlook or direction or {}).get("model"),
        ),
    }
    if diagnostics:
        from .direction import diagnose_direction

        result["diagnostics"] = diagnose_direction(hourly, as_of=now)
    return result


def _live_for_site(settings: Settings, now: pd.Timestamp) -> dict[str, Any]:
    """Refresh matured scores on report-only runs without issuing any new predictions."""
    live = load_live(settings)
    if live.get("model") == tide.MODEL:
        try:
            return tide.rescore(settings, live, now)
        except (OSError, ValueError, DataMissing, SourceError) as exc:
            log.warning("Could not update live Tide results, using saved scores: %s", exc)
            return live
    path = settings.artifacts_dir / "shadow.jsonl"
    if path.is_file() and live.get("shadow") is not None:
        from .shadow import score as score_shadow

        try:
            updated = score_shadow(
                path, data.load("btc_1h", settings), as_of=now, model=(live.get("outlook") or live.get("direction") or {}).get("model"),
            )
            # A read-only rescore must not clear the original issue's timing status.
            for key in ("appended", "skipped_reason"):
                updated[key] = live["shadow"].get(key)
            live["shadow"] = updated
        except (OSError, ValueError, DataMissing) as exc:
            log.warning("Could not refresh hourly scores, using the saved snapshot: %s", exc)
    return live


def _live_path(settings: Settings) -> Path:
    return settings.artifacts_dir / "live" / "forecast.json"


def load_live(settings: Settings) -> dict[str, Any]:
    """The latest live forecast; :class:`PipelineError` if none was issued yet."""
    path = _live_path(settings)
    if not path.exists():
        raise PipelineError("no forecast yet: run `candle forecast`")
    try:
        live = _read_json(path)
    except (OSError, ValueError) as exc:
        raise PipelineError(f"the saved live forecast {path} is unreadable ({exc}); run `candle forecast`") from exc
    if live.get("format") != LIVE_FORMAT:
        raise PipelineError(f"the saved live forecast has format {live.get('format')!r}; run `candle forecast`")
    return live


def _spot(
    raw: Mapping[str, pd.DataFrame],
    origin: pd.Timestamp,
    origin_close: float,
    fetch: Callable[[], data.LivePrice] | None,
    settings: Settings,
    reporter: Reporter,
) -> dict[str, Any]:
    """The headline price: a live ticker when updating, else the newest hourly close."""
    if fetch is not None:
        try:
            p = fetch()
            label = _TICKER_LABELS.get(p.source, f"{p.source} BTC/USD")
            return {"price": float(p.price), "time": _iso(p.time), "source": f"{label} live ticker"}
        except SourceError as exc:
            reporter.warning(f"no live price ({exc}); showing the last hourly close instead")
    exchange = data.load_meta("btc_1h", settings).get("source", "binance")
    label = "Binance BTCUSDT" if exchange == "binance" else f"{str(exchange).title()} BTC/USD"
    return {"price": float(origin_close), "time": _iso(origin), "source": f"{label}, close of the last complete hourly bar"}


def _quantiles(fs: ForecastSet, h: int) -> list[float] | None:
    q = fs.hslice(h)[0]
    return [float(x) for x in q] if np.isfinite(q).all() else None


def _live_artifact(
    *,
    now: pd.Timestamp,
    origin: pd.Timestamp,
    ds_live: Dataset,
    ds_mid: Dataset,
    bt: BacktestOutcome,
    forecasts: Mapping[str, ForecastSet],
    state: EnsembleState,
    failures: Sequence[BlockFailure],
    spot: dict[str, Any],
    timings: dict[str, float],
) -> dict[str, Any]:
    from .backtest.ensemble import member_weights

    models = {}
    for name in sorted(forecasts, key=lambda n: (_role_rank(n), n)):
        fs = forecasts[name]
        models[name] = {
            "role": role_of(name),
            "version": bt.saved.meta["forecaster_versions"].get(name),
            "horizons": {
                str(h): {"quantiles": _quantiles(fs, h), "prob_up": _num(fs.prob_up(h).iloc[0])} for h in fs.horizons
            },
        }
    weights, calibration = {}, {}
    for h in HORIZONS:
        present = [m for m in bt.members if np.isfinite(forecasts[m].hslice(h)[0]).all()]
        weights[str(h)] = member_weights(state, h, present)
        hs = state.by_horizon[h]
        calibration[str(h)] = {
            "s_lo": hs.s_lo, "s_hi": hs.s_hi, "s_lo_raw": hs.s_lo_raw, "s_hi_raw": hs.s_hi_raw, "n_calib": hs.n_calib
        }
    closes = ds_live.close.iloc[-HISTORY_DAYS:]
    return {
        "format": LIVE_FORMAT,
        "issued_at": _iso(now),
        "origin": _iso(origin),
        "anchor_hour": int(origin.hour),
        "origin_price": float(ds_live.close.iloc[-1]),
        "midnight_origin": _iso(ds_mid.index[-1]),
        "run_id": bt.run_id,
        "spot": spot,
        "levels": [float(x) for x in QUANTILE_LEVELS],
        "models": models,
        "members": list(bt.members),
        "weights": weights,
        "calibration": calibration,
        "failures": [f.to_dict() for f in failures],
        "history": [{"time": _iso(t), "close": float(c)} for t, c in closes.items()],
        "indicators": indicators(ds_live, ds_mid),
        "dataset": {
            "anchor_hour": int(origin.hour),
            "first_bar": _iso(ds_live.index[0]),
            "last_bar": _iso(ds_live.index[-1]),
            "rows": len(ds_live),
            "freshness": {k: str(v) for k, v in ds_live.meta.get("freshness", {}).items()},
        },
        "timings": timings,
    }


def _ledger_record(live: Mapping[str, Any]) -> dict[str, Any]:
    from .backtest.ensemble import FINAL
    from .ledger import make_record

    final = live["models"][FINAL]["horizons"]
    nan = np.full(len(QUANTILE_LEVELS), np.nan)
    record = make_record(
        issued_at=live["issued_at"],
        origin=live["origin"],
        origin_price=live["origin_price"],
        anchor_hour=live["anchor_hour"],
        quantiles={h: nan if final[str(h)]["quantiles"] is None else np.asarray(final[str(h)]["quantiles"]) for h in HORIZONS},
        prob_up={h: final[str(h)]["prob_up"] for h in HORIZONS},
        tool_version=__version__,
        model_versions={k: v["version"] for k, v in live["models"].items() if v["version"] is not None},
        ensemble_as_of=live["midnight_origin"],
        weights={int(h): w for h, w in live["weights"].items()},
    )
    if live.get("intraday"):
        # Keep the issued odds, levels and closing ranges alongside the daily forecast.
        # Preserve the daily ledger schema and omit redundant historical evaluations.
        record["intraday"] = [
            {key: value for key, value in row.items() if key != "backtest"}
            for row in live["intraday"]["horizons"]
        ]
    return record


def indicators(ds_live: Dataset, ds_mid: Dataset) -> list[dict[str, Any]]:
    """Report indicators: values from the live dataset's last row, percentiles against the
    midnight dataset's history of the same feature."""
    rows = []
    for feature, name, kind, transform, meaning in _INDICATORS:
        if feature not in ds_live.features.columns:
            continue
        raw_value = float(ds_live.features[feature].iloc[-1])
        hist = ds_mid.features[feature].dropna() if feature in ds_mid.features.columns else pd.Series(dtype=float)
        ok = math.isfinite(raw_value)
        rows.append(
            {
                "name": name,
                "value": float(transform(raw_value)) if ok else None,
                "kind": kind,
                "percentile": float((hist < raw_value).mean()) if ok and len(hist) else None,
                "since": _iso(hist.index[0]) if len(hist) else None,
                "meaning": meaning,
            }
        )
    return rows


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------


def _row(frame: pd.DataFrame, model: str, h: int) -> pd.Series | None:
    rows = frame[(frame["model"] == model) & (frame["horizon"] == h)]
    return None if rows.empty else rows.iloc[0]


def build_report_data(settings: Settings, *, now: Any = None) -> dict[str, Any]:
    """The report input, assembled from saved artifacts only (no model runs), and validated."""
    now = utc_now() if now is None else utc_timestamp(now)
    if _live_path(settings).is_file():
        latest = load_live(settings)
        if latest.get("model") == tide.MODEL:
            return tide.report_data(latest, now)
    from .ledger import Ledger, score

    run = load_run(settings)
    assert run is not None
    live = load_live(settings)
    try:
        hourly = data.load("btc_1h", settings)
    except DataMissing as exc:
        raise PipelineError(f"no data yet: run `candle update` ({exc})") from exc
    outcomes = score(Ledger(settings.artifacts_dir / "ledger.jsonl").read(), hourly)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _iso(now),
        "tool_version": __version__,
        "notice": _notice(run, live),
        "spot": live["spot"],
        "forecast": _report_forecast(live),
        "history": live["history"],
        "backtest": _report_backtest(run),
        "drivers": _report_drivers(run, live),
        "live": _report_live(outcomes),
        "sources": _report_sources(settings, now),
    }
    validate_report_data(report)
    return report


def site_path(settings: Settings) -> Path:
    """Where the public page is written: a folder with an ``index.html``, as static hosts expect."""
    return settings.reports_dir / "site" / "index.html"


def refresh_headlines(settings: Settings) -> dict:
    """Refresh the dashboard between closes, leaving the issued models and ledger untouched."""
    now = utc_now()
    news = get_news(settings, refresh=True, now=now.to_pydatetime())
    live = _live_for_site(settings, now)
    live["intelligence"] = get_intelligence(settings, news=news, refresh=True)
    page = render_site(build_report_data(settings, now=now), live=live, news=news)
    _atomic_write(site_path(settings), lambda tmp: tmp.write_text(page, encoding="utf-8"))
    return news


def render_latest_report(settings: Settings, *, now: Any = None) -> Path:
    """Re-render ``<reports_dir>/latest.html`` and the public page from saved artifacts without
    running a model.  Returns the report's path; the page is at :func:`site_path`."""
    report = build_report_data(settings, now=now)
    generated = utc_timestamp(report["generated_at"])
    headlines = get_news(settings, now=generated.to_pydatetime())
    live = _live_for_site(settings, generated)
    html = _report_html(report, live)
    live["intelligence"] = get_intelligence(settings, now=generated.to_pydatetime())
    page = render_site(report, live=live, news=headlines)
    path = settings.reports_dir / "latest.html"
    _atomic_write(path, lambda tmp: tmp.write_text(html, encoding="utf-8"))
    _atomic_write(site_path(settings), lambda tmp: tmp.write_text(page, encoding="utf-8"))
    return path


def _report_html(report: Mapping[str, Any], live: Mapping[str, Any]) -> str:
    if live.get("model") == tide.MODEL:
        from .report.tide import render_tide
        return render_tide(live, generated_at=utc_timestamp(report["generated_at"]))
    return render_report(report)


def _write_reports(
    settings: Settings, report: Mapping[str, Any], now: pd.Timestamp, live: dict,
) -> tuple[Path, Path, Path]:
    """The stamped report, ``latest.html`` and the public page; returns their paths in that order."""
    html = _report_html(report, live)
    page = render_site(report, live=live, news=live["news"])
    stamped = settings.reports_dir / f"forecast-{_stamp(now)}.html"
    latest = settings.reports_dir / "latest.html"
    for path in (stamped, latest):
        _atomic_write(path, lambda tmp: tmp.write_text(html, encoding="utf-8"))
    site = site_path(settings)
    _atomic_write(site, lambda tmp: tmp.write_text(page, encoding="utf-8"))
    return stamped, latest, site


def _notice(run: SavedRun, live: Mapping[str, Any]) -> str | None:
    parts = []
    if live["run_id"] != run.run_id:
        parts.append(
            "The backtest was re-run after this forecast was issued; the backtest figures are newer than "
            "the forecast. Run `candle forecast` to issue a fresh one."
        )
    if live["failures"]:
        names = sorted({f["model"] for f in live["failures"]})
        parts.append(f"{len(names)} model(s) failed in today's forecast and are missing from it: {', '.join(names)}.")
    if run.meta["failures"]["count"]:
        by_model = run.meta["failures"]["by_model"]
        listing = ", ".join(f"{m} ({n})" for m, n in by_model.items())
        parts.append(f"Some backtest blocks failed and have no forecasts: {listing}.")
    return " ".join(parts) or None


def _report_forecast(live: Mapping[str, Any]) -> dict[str, Any]:
    from .backtest.ensemble import FINAL

    final = live["models"][FINAL]["horizons"]
    horizons = []
    for h in HORIZONS:
        q = final[str(h)]["quantiles"]
        row = {"days": h, "log_return_quantiles": q, "prob_up": final[str(h)]["prob_up"]}
        if q is None:
            row["note"] = "No ensemble member produced a forecast for this horizon today."
        horizons.append(row)
    return {
        "origin": live["origin"],
        "origin_price": live["origin_price"],
        "model": FINAL,
        "levels": live["levels"],
        "horizons": horizons,
    }


def _leaderboard(common: pd.DataFrame, h: int, second: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """Every model at horizon ``h`` on the shared origins; ``second`` is the second benchmark's
    ``common_scores``, for the skill against it."""
    rows = common[common["horizon"] == h].copy()
    rows["rank"] = [_role_rank(m) for m in rows["model"]]
    rows = rows.sort_values(["rank", "crps"], kind="stable")
    out = []
    for _, r in rows.iterrows():
        row = {
            "model": str(r["model"]),
            "role": role_of(str(r["model"])),
            "n": int(r["n"]),
            "crps": _num(r["crps"]),
            "crps_skill": _num(r["crps_skill"]),
            "coverage_80": _num(r["coverage_80"]),
            "hit_rate": _num(r["hit_rate"]),
            "p_value": _num(r["dm_pvalue"]),
        }
        if second is not None:
            other = _row(second, str(r["model"]), h)
            row["second_crps_skill"] = None if other is None else _num(other["crps_skill"])
            row["second_p_value"] = None if other is None else _num(other["dm_pvalue"])
        out.append(row)
    return out


def _report_backtest(run: SavedRun) -> dict[str, Any] | None:
    from .backtest.ensemble import FINAL
    from .backtest.metrics import ROLLING_WINDOW

    ev = run.evaluations[PRIMARY_BENCHMARK]
    scores, common, calibration, rolling = ev["scores"], ev["common_scores"], ev["calibration"], ev["rolling"]
    window = run.meta["window"]
    if window["start"] is None:
        return None
    second = next((b for b in BENCHMARKS[1:] if b in run.evaluations), None)
    common2 = None if second is None else run.evaluations[second]["common_scores"]
    median_test = run.meta.get("median_vs_no_change") or {}
    horizons = []
    for h in HORIZONS:
        s, c, b = _row(scores, FINAL, h), _row(common, FINAL, h), _row(common, PRIMARY_BENCHMARK, h)
        if s is None or c is None:
            continue
        c2 = None if common2 is None else _row(common2, FINAL, h)
        b2 = None if common2 is None else _row(common2, second, h)
        test = median_test.get(str(h)) or {}
        # the misses and their test come from the same origins: every origin final is scored on
        if test and test.get("n") != int(s["n"]):
            raise PipelineError(f"run {run.run_id}: the median test at {h} days is on {test.get('n')} origins, "
                                f"the scores on {int(s['n'])}; run `candle backtest`")
        second_accuracy = {} if second is None else {
            "second_benchmark_crps": None if b2 is None else _num(b2["crps"]),
            "second_crps_skill": None if c2 is None else _num(c2["crps_skill"]),
            "second_crps_skill_p_value": None if c2 is None else _num(c2["dm_pvalue"]),
        }
        cal = calibration[(calibration["model"] == FINAL) & (calibration["horizon"] == h)]
        roll = rolling[(rolling["model"] == FINAL) & (rolling["horizon"] == h)]
        horizons.append(
            {
                "days": h,
                "n": int(s["n"]),
                "coverage": [{"nominal": cov, "observed": _num(s[f"coverage_{round(cov * 100)}"])} for cov in INTERVALS],
                "reliability": [{"level": float(r["level"]), "observed": _num(r["observed"])} for _, r in cal.iterrows()],
                "direction": {
                    "hit_rate": _num(s["hit_rate"]),
                    "ci_low": _num(s["hit_ci_low"]),
                    "ci_high": _num(s["hit_ci_high"]),
                    "p_value": _num(s["hit_pvalue"]),
                    "always_up_hit_rate": _num(s["always_up_hit_rate"]),
                    "p_value_vs_always_up": _num(s["hit_vs_up_pvalue"]),
                },
                "accuracy": {
                    "crps": _num(c["crps"]),
                    "benchmark_crps": None if b is None else _num(b["crps"]),
                    "crps_skill": _num(c["crps_skill"]),
                    "crps_skill_p_value": _num(c["dm_pvalue"]),
                    **second_accuracy,
                    "median_mae": _num(s["mae_median"]),
                    "no_change_mae": _num(s["mae_zero"]),
                    "median_mae_p_value": test.get("p_value"),
                },
                "leaderboard": _leaderboard(common, h, common2),
                # a trailing window of origins is fully known once its last outcome has matured
                "rolling_coverage": [
                    {"time": _iso(utc_timestamp(r["date"]) + h * _DAY), "observed": _num(r["coverage_80"])}
                    for _, r in roll.iterrows()
                ],
            }
        )
    return {
        "model": FINAL,
        "benchmark": PRIMARY_BENCHMARK,
        "second_benchmark": second,
        "start": window["start"],
        "end": window["end"],
        "rolling_window_days": ROLLING_WINDOW,
        "rolling_nominal": 0.8,
        "horizons": horizons,
        "recent": _recent(run),
    }


def _recent(run: SavedRun) -> list[dict[str, Any]]:
    """The newest matured one-day backtest forecasts of the final model, in prices."""
    from .backtest.ensemble import FINAL

    fs, closes = run.ensemble_forecast(FINAL), run.closes()
    q = fs.hslice(1)
    pos = closes.index.get_indexer(fs.origins)
    ok = np.isfinite(q).all(axis=1) & (pos >= 0) & (pos + 1 < len(closes))
    rows = []
    lo, mid, hi = level_index(0.1), level_index(0.5), level_index(0.9)
    values = closes.to_numpy(dtype=float)
    for i in np.flatnonzero(ok)[-RECENT_FORECASTS:]:
        p = int(pos[i])
        base = values[p]
        rows.append(
            {
                "target_time": _iso(closes.index[p + 1]),
                "lo_80": float(base * math.exp(q[i, lo])),
                "median": float(base * math.exp(q[i, mid])),
                "hi_80": float(base * math.exp(q[i, hi])),
                "realized": float(values[p + 1]),
            }
        )
    return rows


def _daily_vol(q: np.ndarray) -> np.ndarray:
    """Normal-equivalent daily volatility of one-day forecasts: 80% interval width / (2 z_0.9)."""
    return (q[..., level_index(0.9)] - q[..., level_index(0.1)]) / (2.0 * _Z90)


def _report_drivers(run: SavedRun, live: Mapping[str, Any]) -> dict[str, Any]:
    from .backtest.ensemble import FINAL

    q1 = live["models"][FINAL]["horizons"]["1"]["quantiles"]
    volatility = None
    if q1 is not None:
        fs = run.ensemble_forecast(FINAL)
        hist_q = fs.hslice(1)
        finite = np.isfinite(hist_q).all(axis=1)
        hist = _daily_vol(hist_q[finite])
        today = float(_daily_vol(np.asarray(q1)))
        volatility = {
            "daily": today,
            "percentile": float((hist < today).mean()) if len(hist) else None,
            "history_start": _iso(fs.origins[finite][0]) if finite.any() else None,
        }
    lo, mid, hi = level_index(0.1), level_index(0.5), level_index(0.9)
    members = []
    for h in HORIZONS:
        rows = []
        for name, model in live["models"].items():
            if name == FINAL:
                continue
            q = model["horizons"][str(h)]["quantiles"]
            role = model["role"]
            rows.append(
                {
                    "model": name,
                    "role": role,
                    "weight": live["weights"][str(h)].get(name) if role == "member" else None,
                    "median": None if q is None else q[mid],
                    "lo_80": None if q is None else q[lo],
                    "hi_80": None if q is None else q[hi],
                }
            )
        members.append({"days": h, "members": rows})
    return {"volatility": volatility, "members": members, "indicators": live["indicators"]}


def _report_live(outcomes: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for _, r in outcomes[outcomes["status"] != "no forecast"].iterrows():
        rows.append(
            {
                "issued_at": _iso(r["issued_at"]),
                "origin": _iso(r["origin"]),
                "days": int(r["days"]),
                "origin_price": float(r["origin_price"]),
                "median": float(r["median"]),
                "lo_80": float(r["lo_80"]),
                "hi_80": float(r["hi_80"]),
                "prob_up": _num(r["prob_up"]),
                "realized": _num(r["realized"]) if r["status"] == "matured" else None,
            }
        )
    return rows


def _report_sources(settings: Settings, now: pd.Timestamp) -> list[dict[str, Any]]:
    rows = []
    for name, r in data.status(settings, now=now).iterrows():
        error = r["last_error"]
        # btc_1h stamps bars at their open: show the close of the newest bar (the price the
        # forecast starts from) and measure the same staleness limit from that close
        shift = _HOUR if name == "btc_1h" else pd.Timedelta(0)
        rows.append(
            {
                "name": SOURCE_LABELS.get(str(name), str(name)),
                "last_time": None if pd.isna(r["last"]) else _iso(r["last"] + shift),
                "max_age_hours": (data.SOURCES[str(name)].stale_after - shift) / _HOUR,
                "required": bool(r["required"]),
                "note": str(error)[:240] if isinstance(error, str) and error.strip() else None,
            }
        )
    return rows


# --------------------------------------------------------------------------------------
# summaries for the terminal and --json
# --------------------------------------------------------------------------------------


def backtest_headline(run: SavedRun) -> list[dict[str, Any]]:
    """Per horizon: the final model's skill against both benchmarks (on the origins every model
    shares), its interval coverage, and its direction record against always-up (all its origins).
    Every p-value and interval is taken from :func:`~candle.backtest.metrics.evaluate`."""
    from .backtest.ensemble import FINAL

    out = []
    scores = run.evaluations[PRIMARY_BENCHMARK]["scores"]
    for h in HORIZONS:
        s = _row(scores, FINAL, h)
        if s is None:
            continue
        row: dict[str, Any] = {"days": h, "n": int(s["n"])}
        for b in BENCHMARKS:
            c = _row(run.evaluations[b]["common_scores"], FINAL, h)
            row[f"crps_skill_vs_{b}"] = None if c is None else _num(c["crps_skill"])
            row[f"p_value_vs_{b}"] = None if c is None else _num(c["dm_pvalue"])
        for col in ("coverage_50", "coverage_80", "coverage_90", "coverage_95", "hit_rate", "hit_rate_se",
                    "hit_ci_low", "hit_ci_high", "always_up_hit_rate"):  # fmt: skip
            row[col] = _num(s[col])
        row["p_value_vs_always_up"] = _num(s["hit_vs_up_pvalue"])
        out.append(row)
    return out


def leaderboard_table(run: SavedRun) -> pd.DataFrame:
    """Every model at every horizon, on the origins all models share: CRPS, skill and DM p-value
    against both benchmarks, interval coverage, and the direction hit rate next to the
    always-up rate with the p-value of their difference.  All statistics come from
    :func:`~candle.backtest.metrics.evaluate`; rows are ordered by role, then CRPS."""
    cols = ["model", "horizon", "n", "crps", "coverage_80", "coverage_95", "hit_rate", "always_up_hit_rate",
            "hit_vs_up_pvalue"]  # fmt: skip
    table = run.evaluations[PRIMARY_BENCHMARK]["common_scores"][cols].copy()
    for b in BENCHMARKS:
        other = run.evaluations[b]["common_scores"][["model", "horizon", "crps_skill", "dm_pvalue"]]
        table = table.merge(
            other.rename(columns={"crps_skill": f"skill_vs_{b}", "dm_pvalue": f"p_vs_{b}"}),
            on=["model", "horizon"],
            how="left",
        )
    table.insert(1, "role", [role_of(m) for m in table["model"]])
    table["rank"] = [_role_rank(m) for m in table["model"]]
    table = table.sort_values(["horizon", "rank", "crps"], kind="stable").drop(columns="rank")
    return table.reset_index(drop=True)


def _pct(x: float | None, digits: int = 1, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:+.{digits}f}%" if signed else f"{100 * x:.{digits}f}%"


def _p(p: float | None) -> str:
    if p is None:
        return "p n/a"
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.01 else f"p={p:.2f}"


def skill_edge(row: Mapping[str, Any]) -> Edge:
    """The verdict on final's CRPS skill against every benchmark, from a :func:`backtest_headline`
    row (the rule of :func:`candle.report.takeaways.edge_verdict`, the same as the report's)."""
    return edge_verdict([(b, row.get(f"crps_skill_vs_{b}"), row.get(f"p_value_vs_{b}")) for b in BENCHMARKS])


def skill_line(row: Mapping[str, Any]) -> str:
    """One horizon of the backtest conclusion: the skill verdict, the skill against each
    benchmark with its p-value, and the 80% / 95% coverage."""
    label = "1 day" if row["days"] == 1 else f"{row['days']} days"
    edge = skill_edge(row)
    skills = ", ".join(
        f"{_pct(row.get(f'crps_skill_vs_{b}'), 1, True)} vs {b} ({_p(row.get(f'p_value_vs_{b}'))})" for b in BENCHMARKS
    )
    return (
        f"{label}: final's CRPS shows {edge.phrase}: {skills}; its 80% ranges held {_pct(row['coverage_80'])} and "
        f"its 95% ranges {_pct(row['coverage_95'])} of the time."
    )


def backtest_line(bt: Mapping[str, Any]) -> str:
    """The backtest in one line, from a :func:`forecast_summary` ``backtest`` block: per horizon,
    final's CRPS skill against each benchmark with its p-value and the verdict on them (the
    report's rule), then the 80% coverage."""
    rows = list(bt["horizons"])
    head = f"Backtest {str(bt['start'])[:10]} to {str(bt['end'])[:10]}"
    if not rows:
        return f"{head}: no horizon was scored."
    parts = []
    for r in rows:
        label = "1 day" if r["days"] == 1 else f"{r['days']} days"
        skills = " and ".join(
            f"{_pct(r.get(f'crps_skill_vs_{b}'), 1, True)} ({_p(r.get(f'p_value_vs_{b}'))})" for b in BENCHMARKS
        )
        parts.append(f"{label} {skills}, {skill_edge(r).phrase}")
    held = [_pct(r.get("coverage_80")) for r in rows]
    held_text = held[0] if len(held) == 1 else ", ".join(held[:-1]) + " and " + held[-1]
    return (f"{head}, CRPS skill vs {' and '.join(BENCHMARKS)}: " + "; ".join(parts)
            + f". 80% ranges held {held_text}.")


def conclusions(run: SavedRun) -> list[str]:
    """The plain conclusion of a backtest: does ``final`` beat the benchmarks, is it calibrated,
    can anything call direction."""
    lines = [skill_line(r) for r in backtest_headline(run)]
    scores = run.evaluations[PRIMARY_BENCHMARK]["scores"]
    beats_up = scores[(scores["hit_vs_up_pvalue"] < 0.05) & (scores["hit_rate"] > scores["always_up_hit_rate"])]
    for r in backtest_headline(run):
        label = "1-day" if r["days"] == 1 else f"{r['days']}-day"
        lines.append(
            f"Direction, {label}: final called it right {_pct(r['hit_rate'])} of the time (95% interval "
            f"{_pct(r['hit_ci_low'])}-{_pct(r['hit_ci_high'])}); always saying 'up' scored "
            f"{_pct(r['always_up_hit_rate'])} ({_p(r['p_value_vs_always_up'])} for the difference)."
        )
    if beats_up.empty:
        lines.append(
            "No model calls direction better than always saying 'up' (no p < 0.05 against it): the chance of "
            "finishing higher mostly reflects Bitcoin's past upward drift, not a forecast of direction."
        )
    else:
        found = ", ".join(f"{r['model']} at {int(r['horizon'])} days ({_p(_num(r['hit_vs_up_pvalue']))})" for _, r in beats_up.iterrows())
        lines.append(
            f"Beat always-up on direction at the 5% level: {found}. With {len(scores)} model-horizon tests, "
            "about one such result in twenty is expected by chance."
        )
    return lines


def chronos_after_cutoff(run: SavedRun) -> list[dict[str, Any]]:
    """Chronos' skill on origins after its stated training cutoff (empty if not available)."""
    out = []
    for h in HORIZONS:
        row: dict[str, Any] = {"days": h}
        for b in BENCHMARKS:
            ev = run.evaluations.get(f"{b}_post_cutoff")
            s = None if ev is None else _row(ev["scores"], "chronos", h)
            if s is None:
                return []
            row["n"] = int(s["n"])
            row[f"crps_skill_vs_{b}"] = _num(s["crps_skill"])
            row[f"p_value_vs_{b}"] = _num(s["dm_pvalue"])
        out.append(row)
    return out


def forecast_summary(
    settings: Settings,
    live: Mapping[str, Any],
    run: SavedRun,
    *,
    report_path: Path,
    appended: bool,
    n_records: int,
) -> dict[str, Any]:
    """The ``candle forecast --json`` document (described in the README)."""
    from .backtest.ensemble import FINAL
    from .ledger import Ledger, score, summarize

    final = live["models"][FINAL]["horizons"]
    base_rate = {r["days"]: r["always_up_hit_rate"] for r in backtest_headline(run)}
    origin_price = live["origin_price"]
    horizons = []
    for h in HORIZONS:
        q = final[str(h)]["quantiles"]
        prices = {}
        for key, level in (("median", 0.5), ("lo_80", 0.1), ("hi_80", 0.9), ("lo_95", 0.025), ("hi_95", 0.975)):
            prices[key] = None if q is None else float(origin_price * math.exp(q[level_index(level)]))
        horizons.append(
            {
                "days": h,
                "target_time": _iso(utc_timestamp(live["origin"]) + h * _DAY),
                **prices,
                "prob_up": final[str(h)]["prob_up"],
                "always_up_rate": base_rate.get(h),
            }
        )
    outcomes = score(Ledger(settings.artifacts_dir / "ledger.jsonl").read(), data.load("btc_1h", settings))
    summary = summarize(outcomes)
    track = []
    for h, r in summary.iterrows():
        pending = outcomes[(outcomes["days"] == h) & (outcomes["status"] == "pending")]
        track.append(
            {
                "days": int(h),
                "issued": int(r["issued"]),
                "matured": int(r["matured"]),
                "coverage_80": _num(r["coverage_80"]),
                "hit_rate": _num(r["hit_rate"]),
                "always_up_rate": _num(r["always_up_rate"]),
                "pinball": _num(r["pinball"]),
                "next_due": _iso(pending["target_time"].min()) if len(pending) else None,
            }
        )
    return {
        "issued_at": live["issued_at"],
        "origin": live["origin"],
        "origin_price": origin_price,
        "spot": dict(live["spot"]),
        "model": FINAL,
        "horizons": horizons,
        "track_record": track,
        "backtest": {
            "run_id": run.run_id,
            "start": run.meta["window"]["start"],
            "end": run.meta["window"]["end"],
            "horizons": backtest_headline(run),
        },
        "failures": [{"model": f["model"], "phase": f["phase"], "message": f["message"]} for f in live["failures"]],
        "report": str(report_path),
        "site": str(site_path(settings)),
        "ledger": {"appended": appended, "records": n_records},
    }


def artifact_status(settings: Settings, *, now: Any = None) -> dict[str, Any]:
    """What exists under the artifacts and reports folders, and how current it is."""
    return tide.status(settings, utc_now() if now is None else utc_timestamp(now))


def archived_artifact_status(settings: Settings, *, now: Any = None) -> dict[str, Any]:
    """Inspect earlier tournament runs without changing the public forecast."""
    from .ledger import Ledger, score, summarize

    now = utc_now() if now is None else utc_timestamp(now)
    out: dict[str, Any] = {"now": _iso(now), "run": None, "live": None, "ledger": None, "report": None}
    run = load_run(settings, missing_ok=True)
    if run is not None:
        out["run"] = {
            "run_id": run.run_id,
            "created_at": run.meta["created_at"],
            "last_origin": run.meta["window"]["last_origin"],
            "start": run.meta["config"]["start"],
            "models": run.meta["config"]["models"],
            "failures": run.meta["failures"]["count"],
            "seconds": sum(run.meta["timings"].values()),
        }
    try:
        live = load_live(settings)
        out["live"] = {"issued_at": live["issued_at"], "origin": live["origin"], "run_id": live["run_id"]}
    except PipelineError:
        pass
    ledger = Ledger(settings.artifacts_dir / "ledger.jsonl")
    records = ledger.read()
    if records or ledger.path.exists():
        try:
            summary = summarize(score(records, data.load("btc_1h", settings)))
            matured = {int(h): int(r["matured"]) for h, r in summary.iterrows()}
        except DataMissing:
            matured = {}
        out["ledger"] = {"records": len(records), "corrupt_lines": ledger.n_corrupt, "matured": matured,
                         "first": records[0]["issued_at"] if records else None}  # fmt: skip
    latest = settings.reports_dir / "latest.html"
    if latest.exists():
        out["report"] = {"path": str(latest), "written_at": _iso(pd.Timestamp(latest.stat().st_mtime, unit="s"))}
    cache = settings.artifacts_dir / "backtest"
    out["cache_bytes"] = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()) if cache.exists() else 0
    return out
