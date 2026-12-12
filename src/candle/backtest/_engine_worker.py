"""Code that runs inside the engine's worker processes.

A worker is a spawned process that loads the datasets once, then runs one task at a time:
unpickle a fresh unfitted forecaster, fit it on the data up to ``train_end``, predict the
requested origins, and validate the output.  Every exception becomes data in the returned
:class:`Outcome`, so one failing block never takes the worker (or the backtest) down.

This module must stay light: it is imported by every worker, including the isolated one that
loads PyTorch, so it imports neither LightGBM nor PyTorch (rule 8 of the Forecaster protocol).
"""

from __future__ import annotations

import os
import pickle
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import pandas as pd

from ..core import HORIZONS, ContractError, Dataset, ForecastSet, InsufficientData

#: The native runtime each kind of worker must never load (rule 8): regular workers may run
#: LightGBM and must stay free of PyTorch; the isolated worker runs PyTorch and must stay free
#: of LightGBM.
FORBIDDEN_MODULE: dict[bool, str] = {False: "torch", True: "lightgbm"}

_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_PARENT_POLL_SECONDS = 1.0


@dataclass(frozen=True)
class Task:
    """One fit + predict job: everything a worker needs besides the datasets it already holds."""

    task_id: int
    model: str
    isolated: bool
    forecaster: bytes  # the pickled, unfitted forecaster; unpickled anew for every task
    fit_data: str  # dataset key; the forecaster is fitted on it truncated at ``train_end``
    train_end: pd.Timestamp
    predict_data: str  # dataset key; predict sees it truncated at the last origin
    origins: pd.DatetimeIndex


@dataclass(frozen=True)
class Outcome:
    """What came of a :class:`Task`.  ``status`` is ``"ok"``, ``"insufficient"`` or ``"failed"``."""

    task_id: int
    status: str
    forecast: ForecastSet | None = None
    phase: str = ""  # failed: "setup", "fit", "predict", "output", "isolation" or "crash"
    exc_type: str = ""
    message: str = ""
    traceback: str = ""
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    contaminated: bool = False  # the process now holds a runtime it must not; retire it


class IsolationError(RuntimeError):
    """A worker process holds a native runtime it must never load (rule 8)."""


def worker_main(conn: Connection, dataset_files: dict[str, str], isolated: bool) -> None:
    """Entry point of a worker process: load the datasets, report ready, then serve tasks.

    The parent sends :class:`Task` objects and ``None`` to stop; the worker answers each task
    with an :class:`Outcome`.  The first message is ``("ready", pid)`` or, if start-up fails,
    ``("error", traceback_text)``.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl-C and stops us
    _exit_with_parent(os.getppid())
    try:
        _limit_threads()
        by_path: dict[str, Dataset] = {}
        datasets = {}
        for key, path in dataset_files.items():
            if path not in by_path:
                by_path[path] = pickle.loads(Path(path).read_bytes())
            datasets[key] = by_path[path]
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    conn.send(("ready", os.getpid()))
    while True:
        try:
            task = conn.recv()
            if task is None:
                return
            conn.send(run_task(task, datasets, isolated))
        except (EOFError, BrokenPipeError, ConnectionResetError):  # the parent went away
            return


def run_task(task: Task, datasets: dict[str, Dataset], isolated: bool) -> Outcome:
    """Run one task; never raises (failures are returned as an :class:`Outcome`)."""
    forbidden = FORBIDDEN_MODULE[isolated]
    if forbidden in sys.modules:
        return _isolation_failure(task, forbidden, before=True)
    phase = "setup"
    fit_s = predict_s = 0.0
    try:
        forecaster = pickle.loads(task.forecaster)
        fit_ds = datasets[task.fit_data].truncate(task.train_end)
        predict_ds = datasets[task.predict_data].truncate(task.origins[-1])
        phase = "fit"
        t0 = time.perf_counter()
        try:
            fitted = forecaster.fit(fit_ds, task.train_end)
        except InsufficientData:
            outcome = Outcome(task.task_id, "insufficient", fit_seconds=time.perf_counter() - t0)
        else:
            fit_s = time.perf_counter() - t0
            if not callable(getattr(fitted, "predict", None)):
                raise ContractError(f"fit must return the fitted forecaster (self), got {type(fitted).__name__}")
            phase = "predict"
            t0 = time.perf_counter()
            raw = fitted.predict(predict_ds, task.origins)
            predict_s = time.perf_counter() - t0
            phase = "output"
            outcome = Outcome(
                task.task_id, "ok", _validated(raw, task), fit_seconds=fit_s, predict_seconds=predict_s
            )
    except Exception as exc:
        outcome = Outcome(
            task.task_id,
            "failed",
            phase=phase,
            exc_type=type(exc).__name__,
            message=str(exc),
            traceback=traceback.format_exc(),
            fit_seconds=fit_s,
            predict_seconds=predict_s,
        )
    if forbidden in sys.modules:
        return _isolation_failure(task, forbidden, before=False)
    return outcome


def _validated(raw: object, task: Task) -> ForecastSet:
    """The forecast renamed to the task's model, after checking it against the contract.

    Rebuilding the :class:`ForecastSet` re-runs its own validation (shape, all-or-nothing NaN
    slices, non-decreasing quantiles), which catches arrays modified after construction.
    """
    if not isinstance(raw, ForecastSet):
        raise ContractError(f"predict returned {type(raw).__name__}, expected ForecastSet")
    if raw.horizons != HORIZONS:
        raise ContractError(f"predict returned horizons {raw.horizons}, expected {HORIZONS}")
    if not raw.origins.equals(task.origins):
        raise ContractError(
            f"predict returned {len(raw.origins)} origins that differ from the {len(task.origins)} requested"
        )
    return ForecastSet(task.model, task.origins, raw.q, raw.horizons)


def _isolation_failure(task: Task, module: str, *, before: bool) -> Outcome:
    when = "was already loaded in this worker" if before else "was loaded while running this block"
    kind = "isolated" if task.isolated else "non-isolated"
    message = (
        f"{module!r} {when}; the {kind} worker for {task.model!r} must never load it "
        "(rule 8: PyTorch and LightGBM must not share a process). "
        + ("Mark the forecaster `isolated = True`." if module == "torch" else "Keep LightGBM out of it.")
    )
    return Outcome(
        task.task_id, "failed", phase="isolation", exc_type=IsolationError.__name__, message=message, contaminated=True
    )


def _exit_with_parent(parent_pid: int) -> None:
    """Exit as soon as the parent process is gone, even in the middle of a long fit.

    A parent killed with SIGTERM or SIGKILL cannot stop its workers; without this they would
    keep computing as orphans until their current task ends.
    """

    def watch() -> None:
        while os.getppid() == parent_pid:
            time.sleep(_PARENT_POLL_SECONDS)
        os._exit(1)

    threading.Thread(target=watch, name="candle-parent-watch", daemon=True).start()


def _limit_threads() -> None:
    """One thread per worker: the engine parallelises across processes (rule 7).

    Environment variables cover native libraries loaded later (LightGBM's or PyTorch's
    OpenMP); threadpoolctl caps the BLAS that numpy has already loaded.
    """
    for var in _THREAD_ENV:
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # threadpoolctl ships with scikit-learn; without it BLAS keeps its default
        return
    threadpool_limits(1)
