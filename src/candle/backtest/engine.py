"""Walk-forward engine: out-of-sample forecasts from any set of forecasters, without look-ahead.

:func:`walk_forward` replays history.  The origins from ``start`` to ``end`` are cut into
consecutive blocks of ``refit_every`` origins, counted from ``start`` so the boundaries are the
same on every run.  For each (forecaster, block) a fresh forecaster is fitted with
``train_end`` = the block's first origin on the dataset truncated at ``train_end``, then asked to
predict the block's origins on the dataset truncated at the block's last origin.  Because the
data handed over physically ends there, no forecaster can read beyond what was known.

:func:`fit_predict` fits once and predicts a given set of origins, possibly on a different
dataset (bars anchored at another hour); the live forecast uses it.

Both run every forecaster in worker processes, never in the calling process, and forecasters
marked ``isolated`` (they load PyTorch) in one dedicated process that runs nothing else (rule 8
of the Forecaster protocol).  A block that raises, returns output violating the contract, or
kills its worker yields all-NaN forecasts and a :class:`BlockFailure`; it never stops the run.
:class:`~candle.core.InsufficientData` from ``fit`` yields all-NaN forecasts and no failure.

Every forecaster is built once in the calling process (to read ``version`` and ``isolated``)
and pickled; each block unpickles its own fresh, unfitted copy.  Factories may therefore be
lambdas, but forecasters must be picklable (rule 7) and their constructors must not load
PyTorch or LightGBM.
"""

from __future__ import annotations

import logging
import os
import pickle
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from ..core import ContractError, Dataset, Forecaster, ForecastSet, utc_index, utc_timestamp
from ._engine_cache import BlockCache, data_digests
from ._engine_pool import WorkerPool
from ._engine_worker import Outcome, Task

__all__ = ["BlockFailure", "WalkForwardConfig", "WalkForwardResult", "fit_predict", "walk_forward"]

log = logging.getLogger("candle.backtest.engine")

Factory = Callable[[], Forecaster]
#: ``progress(done_tasks, total_tasks, model_name)``, called after each computed block.
ProgressCallback = Callable[[int, int, str], None]


@dataclass(frozen=True)
class WalkForwardConfig:
    """How to run :func:`walk_forward`.

    ``start``/``end``: first and last forecast origin (``end=None``: the last row).
    ``refit_every``: origins per block; each block refits every forecaster.
    ``n_jobs``: worker processes; ``-1`` means all cores but two.  Isolated forecasters run in
    one extra dedicated process that counts against this budget.
    ``cache_dir``: where completed blocks are cached (``None``: no caching).  Only full
    blocks are cached, each with a digest of the dataset (index, bars and features, not
    ``meta``) up to its last origin; a cached block is reused only while that part of the
    data is unchanged, so appended rows keep every cached block and a revised value
    recomputes the blocks from the one containing it onwards.
    ``data_key``: caller-chosen cache namespace for what the digest cannot see, such as the
    code that builds the features; changing it starts a separate cache.
    ``fresh``: ignore and overwrite the cache.
    """

    start: pd.Timestamp | str
    end: pd.Timestamp | str | None = None
    refit_every: int = 30
    n_jobs: int = -1
    cache_dir: Path | None = None
    data_key: str = ""
    fresh: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.refit_every, int) or self.refit_every < 1:
            raise ValueError(f"refit_every must be a positive integer, got {self.refit_every!r}")
        _check_n_jobs(self.n_jobs)


@dataclass(frozen=True)
class BlockFailure:
    """A block that produced no forecasts because something went wrong.

    ``phase`` is where it failed: ``"setup"`` (unpickling the forecaster, truncating data),
    ``"fit"``, ``"predict"``, ``"output"`` (the forecasts violate the contract),
    ``"isolation"`` (the forecaster loaded a native runtime its process must not hold) or
    ``"crash"`` (the worker process died).
    """

    model: str
    block_start: pd.Timestamp  # first origin of the block
    train_end: pd.Timestamp
    phase: str
    exc_type: str
    message: str
    traceback: str

    def to_dict(self) -> dict[str, str]:
        """JSON-ready form."""
        return {
            "model": self.model,
            "block_start": self.block_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "phase": self.phase,
            "exc_type": self.exc_type,
            "message": self.message,
            "traceback": self.traceback,
        }


@dataclass(frozen=True, eq=False)
class WalkForwardResult:
    """Forecasts per model (keyed and named as in ``factories``), failures and timings.

    ``timings`` has one row per model: ``blocks`` (total), ``cached`` (loaded from the cache),
    ``computed`` (run now, including failures), ``failed``, and ``fit_seconds`` /
    ``predict_seconds`` summed over the computed blocks.
    """

    forecasts: dict[str, ForecastSet]
    failures: list[BlockFailure]
    timings: pd.DataFrame
    wall_seconds: float


def walk_forward(
    ds: Dataset,
    factories: Mapping[str, Factory],
    config: WalkForwardConfig,
    progress: ProgressCallback | None = None,
) -> WalkForwardResult:
    """Out-of-sample forecasts for every origin from ``config.start`` to ``config.end``.

    See the module docstring for the semantics.  Results are identical whatever
    ``config.n_jobs`` is, and identical with and without the cache.
    """
    t0 = time.perf_counter()
    specs = _probe(factories)
    start = utc_timestamp(config.start)
    end = ds.index[-1] if config.end is None else utc_timestamp(config.end)
    origins = ds.index[(ds.index >= start) & (ds.index <= end)]
    if not len(origins):
        raise ValueError(f"the dataset has no rows between {start} and {end}")
    k = config.refit_every
    blocks = [origins[i : i + k] for i in range(0, len(origins), k)]

    parts: dict[str, list[ForecastSet | None]] = {s.name: [None] * len(blocks) for s in specs}
    caches: dict[str, BlockCache] = {}
    digests: list[str] = []
    if config.cache_dir is not None:
        digests = data_digests(ds, [block[-1] for block in blocks])
        for s in specs:
            caches[s.name] = BlockCache(Path(config.cache_dir), s.name, s.version, start, k, config.data_key)
            if config.fresh:
                caches[s.name].clear()
    tasks: list[Task] = []
    where: dict[int, tuple[str, int]] = {}
    stale: dict[str, int] = {}
    for b in reversed(range(len(blocks))):  # later blocks train on more data: start them first
        for s in specs:
            cache = caches.get(s.name)
            if cache is not None and not config.fresh and len(blocks[b]) == k:
                parts[s.name][b], invalid = cache.load(b, blocks[b], digests[b])
                stale[s.name] = stale.get(s.name, 0) + invalid
                if parts[s.name][b] is not None:
                    continue
            where[len(tasks)] = (s.name, b)
            tasks.append(_task(len(tasks), s, "main", blocks[b][0], "main", blocks[b]))

    n_cached = len(specs) * len(blocks) - len(tasks)
    log.info(
        "walk-forward: %d models x %d blocks of %d origins (%s to %s); %d cached, %d to compute",
        len(specs), len(blocks), k, origins[0], origins[-1], n_cached, len(tasks),
    )  # fmt: skip
    if sum(stale.values()):
        log.info(
            "cache: %d cached blocks were computed on data that has changed since and are recomputed (%s)",
            sum(stale.values()), ", ".join(f"{name}: {n}" for name, n in stale.items() if n),
        )  # fmt: skip

    def store(task_id: int, outcome: Outcome) -> None:
        name, b = where[task_id]
        parts[name][b] = fs = _forecast_of(outcome, name, blocks[b])
        if name in caches and outcome.status != "failed" and len(blocks[b]) == k:
            caches[name].store(b, fs, digests[b])

    failures, outcomes = _execute(tasks, {"main": ds}, config.n_jobs, progress, store)
    forecasts = {s.name: ForecastSet.concat(parts[s.name]) for s in specs}
    timings = _timings(specs, len(blocks), tasks, outcomes)
    wall = time.perf_counter() - t0
    log.info("walk-forward finished in %.1fs with %d failed blocks", wall, len(failures))
    return WalkForwardResult(forecasts, failures, timings, wall)


def fit_predict(
    ds_fit: Dataset,
    ds_predict: Dataset,
    factories: Mapping[str, Factory],
    train_end: Any,
    origins: Any,
    n_jobs: int = -1,
    progress: ProgressCallback | None = None,
) -> WalkForwardResult:
    """Fit each forecaster once on ``ds_fit`` at ``train_end``; predict ``origins`` from ``ds_predict``.

    ``ds_predict`` may be a different dataset than ``ds_fit`` (e.g. bars anchored at another
    hour).  Each forecaster is fitted on ``ds_fit`` truncated at ``train_end`` and predicts on
    ``ds_predict`` truncated at the last origin.  Origins must not precede ``train_end``.
    Failures and isolation are handled as in :func:`walk_forward`; a failed model gets
    all-NaN forecasts and one :class:`BlockFailure`.
    """
    t0 = time.perf_counter()
    _check_n_jobs(n_jobs)
    specs = _probe(factories)
    train_end = utc_timestamp(train_end)
    if train_end not in ds_fit.index:
        raise ValueError(f"train_end {train_end} is not a row of ds_fit")
    origins = utc_index(origins)
    if not len(origins):
        raise ValueError("no origins to predict")
    if not origins.is_monotonic_increasing or not origins.is_unique:
        raise ValueError("origins must be strictly increasing")
    missing = ~origins.isin(ds_predict.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} origins are not rows of ds_predict (first: {origins[missing][0]})")
    if origins[0] < train_end:
        raise ValueError(
            f"origin {origins[0]} is before train_end {train_end}: its forecast would come from a model "
            "fitted on later data (look-ahead)"
        )

    tasks = [_task(i, s, "fit", train_end, "predict", origins) for i, s in enumerate(specs)]
    forecasts: dict[str, ForecastSet] = {}

    def store(task_id: int, outcome: Outcome) -> None:
        name = specs[task_id].name
        forecasts[name] = _forecast_of(outcome, name, origins)

    datasets = {"fit": ds_fit, "predict": ds_predict}
    failures, outcomes = _execute(tasks, datasets, n_jobs, progress, store)
    forecasts = {s.name: forecasts[s.name] for s in specs}
    return WalkForwardResult(forecasts, failures, _timings(specs, 1, tasks, outcomes), time.perf_counter() - t0)


# --------------------------------------------------------------------------------------
# internals
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Spec:
    """What the engine needs to know about one forecaster, read once in the parent."""

    name: str
    version: str
    isolated: bool
    blob: bytes  # the pickled, unfitted forecaster


def _probe(factories: Mapping[str, Factory]) -> list[_Spec]:
    """Build each forecaster once to read ``version``/``isolated`` and pickle it for workers."""
    if not factories:
        raise ValueError("walk_forward needs at least one forecaster factory")
    specs = []
    for name, factory in factories.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"forecaster names must be non-empty strings, got {name!r}")
        try:
            forecaster = factory()
        except Exception as exc:
            exc.add_note(f"raised by the factory of forecaster {name!r}")
            raise
        for method in ("fit", "predict"):
            if not callable(getattr(forecaster, method, None)):
                raise ContractError(f"forecaster {name!r} has no {method}() method")
        version = getattr(forecaster, "version", None)
        if not isinstance(version, str) or not version:
            raise ContractError(f"forecaster {name!r} needs a non-empty str attribute 'version', got {version!r}")
        try:
            blob = pickle.dumps(forecaster, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            raise ContractError(
                f"forecaster {name!r} cannot be pickled ({type(exc).__name__}: {exc}); "
                "rule 7 requires picklable forecasters"
            ) from exc
        specs.append(_Spec(name, version, bool(getattr(forecaster, "isolated", False)), blob))
    return specs


def _task(
    task_id: int, spec: _Spec, fit_data: str, train_end: pd.Timestamp, predict_data: str, origins: pd.DatetimeIndex
) -> Task:
    return Task(task_id, spec.name, spec.isolated, spec.blob, fit_data, train_end, predict_data, origins)


def _execute(
    tasks: list[Task],
    datasets: dict[str, Dataset],
    n_jobs: int,
    progress: ProgressCallback | None,
    store: Callable[[int, Outcome], None],
) -> tuple[list[BlockFailure], dict[int, Outcome]]:
    """Run ``tasks`` in worker processes, passing each outcome to ``store`` as it arrives.

    Returns the failures (sorted by model, then block start) and every outcome by task id.
    """
    outcomes: dict[int, Outcome] = {}
    if not tasks:
        return [], outcomes
    n_isolated = sum(t.isolated for t in tasks)
    n_regular_tasks = len(tasks) - n_isolated
    budget = _n_workers(n_jobs) - (1 if n_isolated else 0)
    n_regular = min(n_regular_tasks, max(1, budget))
    log.info(
        "running %d tasks on %d workers%s", len(tasks), n_regular, " + 1 isolated worker" if n_isolated else ""
    )
    by_id = {t.task_id: t for t in tasks}
    warned: set[str] = set()  # models whose first failure has been logged
    with tempfile.TemporaryDirectory(prefix="candle-engine-") as tmp:
        files: dict[str, str] = {}
        written: dict[int, str] = {}
        for key, ds in datasets.items():
            if id(ds) not in written:
                path = Path(tmp) / f"{key}.pkl"
                path.write_bytes(pickle.dumps(ds, protocol=pickle.HIGHEST_PROTOCOL))
                written[id(ds)] = str(path)
            files[key] = written[id(ds)]
        with WorkerPool(files, n_regular, isolated=n_isolated > 0) as pool:
            for done, outcome in enumerate(pool.run(tasks), start=1):
                outcomes[outcome.task_id] = outcome
                store(outcome.task_id, outcome)
                task = by_id[outcome.task_id]
                if outcome.status == "failed" and task.model not in warned:
                    warned.add(task.model)
                    log.warning(
                        "%s failed on the block starting %s (%s, %s: %s); further failures are summarised at the end",
                        task.model, task.origins[0], outcome.phase, outcome.exc_type, outcome.message,
                    )  # fmt: skip
                if progress is not None:
                    progress(done, len(tasks), task.model)
    failures = [
        BlockFailure(
            model=t.model,
            block_start=t.origins[0],
            train_end=t.train_end,
            phase=outcomes[t.task_id].phase,
            exc_type=outcomes[t.task_id].exc_type,
            message=outcomes[t.task_id].message,
            traceback=outcomes[t.task_id].traceback,
        )
        for t in sorted(tasks, key=lambda t: (t.model, t.origins[0]))
        if outcomes[t.task_id].status == "failed"
    ]
    for model in dict.fromkeys(f.model for f in failures):
        n_failed = sum(f.model == model for f in failures)
        n_run = sum(t.model == model for t in tasks)
        log.warning("%s failed on %d of %d computed blocks", model, n_failed, n_run)
    return failures, outcomes


def _forecast_of(outcome: Outcome, name: str, origins: pd.DatetimeIndex) -> ForecastSet:
    """The block's forecasts: the worker's output, or all NaN if there is none."""
    if outcome.status == "ok" and outcome.forecast is not None:
        return outcome.forecast.renamed(name)
    return ForecastSet.nan(name, origins)


def _timings(specs: list[_Spec], n_blocks: int, tasks: list[Task], outcomes: dict[int, Outcome]) -> pd.DataFrame:
    rows = {s.name: {"blocks": n_blocks, "cached": n_blocks, "computed": 0, "failed": 0,
                     "fit_seconds": 0.0, "predict_seconds": 0.0} for s in specs}  # fmt: skip
    for t in tasks:
        row, outcome = rows[t.model], outcomes[t.task_id]
        row["cached"] -= 1
        row["computed"] += 1
        row["failed"] += outcome.status == "failed"
        row["fit_seconds"] += outcome.fit_seconds
        row["predict_seconds"] += outcome.predict_seconds
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "model"
    return frame


def _check_n_jobs(n_jobs: int) -> None:
    if not isinstance(n_jobs, int) or not (n_jobs == -1 or n_jobs >= 1):
        raise ValueError(f"n_jobs must be -1 (all cores but two) or a positive integer, got {n_jobs!r}")


def _n_workers(n_jobs: int) -> int:
    if n_jobs == -1:
        cpus = (os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()) or 1
        return max(1, cpus - 2)
    return n_jobs
