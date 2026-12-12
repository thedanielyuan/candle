"""A small process pool for the engine: regular workers plus one isolated worker.

Why not ``concurrent.futures``: the engine needs (a) a dedicated process for forecasters that
load PyTorch, which runs nothing else (rule 8 of the Forecaster protocol), (b) to know exactly
which task a worker was running when it died, so a segfault costs one block rather than the
whole pool, (c) to retire a worker that has loaded a forbidden runtime, and (d) to stop
workers immediately on Ctrl-C.  Owning the processes makes all four straightforward.

Workers are started with the ``spawn`` method, so each begins as a fresh interpreter that has
imported nothing the parent imported, and the datasets reach them through files written once
per run rather than with every task.  Start-up (about a second: importing pandas and loading
the data) is not waited for; a worker gets its first task when it reports ready, and a
replacement worker starts while the others keep working.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import signal
from collections import deque
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import Iterable, Iterator

from ._engine_worker import Outcome, Task, worker_main

log = logging.getLogger("candle.backtest.engine")

_JOIN_TIMEOUT = 5.0


@dataclass
class _Worker:
    process: BaseProcess
    conn: Connection
    isolated: bool
    started: bool = False  # has reported ready
    task: Task | None = None


class WorkerPool:
    """``n_regular`` workers for ordinary tasks and, if ``isolated``, one for isolated tasks.

    Use as a context manager; leaving the block stops every worker (immediately if an
    exception is propagating).
    """

    def __init__(self, dataset_files: dict[str, str], n_regular: int, isolated: bool) -> None:
        self._files = dataset_files
        self._ctx = mp.get_context("spawn")
        self._workers: list[_Worker] = []
        try:
            for _ in range(n_regular):
                self._workers.append(self._spawn(isolated=False))
            if isolated:
                self._workers.append(self._spawn(isolated=True))
        except BaseException:
            self._terminate()
            raise

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self._shutdown()
        else:
            self._terminate()

    def run(self, tasks: Iterable[Task]) -> Iterator[Outcome]:
        """Run the tasks and yield one :class:`Outcome` per task, in completion order.

        Isolated tasks go only to the isolated worker, the others only to regular workers, in
        the order given.  A worker that dies mid-task yields a ``"crash"`` failure for that task
        and is replaced; so is a worker whose task left it contaminated.  Raises
        ``RuntimeError`` if a worker cannot start at all.
        """
        queues: dict[bool, deque[Task]] = {False: deque(), True: deque()}
        for task in tasks:
            queues[task.isolated].append(task)
        for kind, queue in queues.items():
            if queue and not any(w.isolated is kind for w in self._workers):
                raise RuntimeError(f"no {'isolated' if kind else 'regular'} worker for {len(queue)} tasks")
        remaining = len(queues[False]) + len(queues[True])
        while remaining:
            for i, w in enumerate(self._workers):
                if w.started and w.task is None and queues[w.isolated]:
                    self._dispatch(i, queues[w.isolated])
            watched = [w for w in self._workers if not w.started or w.task is not None]
            ready = set(wait([w.conn for w in watched] + [w.process.sentinel for w in watched]))
            for w in watched:
                if w.conn not in ready and w.process.sentinel not in ready:
                    continue
                if not w.started:
                    self._confirm_start(w)
                    continue
                outcome = self._collect(w)
                if outcome.phase == "crash" or outcome.contaminated:
                    self._retire(w, replace=bool(queues[w.isolated]))
                remaining -= 1
                yield outcome

    # ---- internals -------------------------------------------------------------------

    def _spawn(self, *, isolated: bool) -> _Worker:
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        process = self._ctx.Process(
            target=worker_main,
            args=(child_conn, self._files, isolated),
            name="candle-isolated-worker" if isolated else "candle-worker",
            daemon=True,
        )
        process.start()
        child_conn.close()
        return _Worker(process, parent_conn, isolated)

    def _retire(self, w: _Worker, *, replace: bool) -> None:
        """Stop ``w``; if ``replace``, start a fresh worker of the same kind in its place."""
        i = self._workers.index(w)
        self._stop(w)
        if replace:
            self._workers[i] = self._spawn(isolated=w.isolated)
        else:
            del self._workers[i]

    def _confirm_start(self, w: _Worker) -> None:
        """Read a starting worker's first message; raise if it could not start."""
        try:
            kind, payload = w.conn.recv()
        except (EOFError, OSError):
            w.process.join(_JOIN_TIMEOUT)
            raise RuntimeError(
                f"a worker process died during start-up ({_describe_exit(w.process.exitcode)}). "
                "Workers are started with multiprocessing's 'spawn' method, so a script that runs "
                "the engine must guard its entry point with `if __name__ == \"__main__\":`."
            ) from None
        if kind != "ready":
            raise RuntimeError(f"a worker process failed to start:\n{payload}")
        w.started = True

    def _dispatch(self, i: int, queue: deque[Task]) -> None:
        """Send the next task in ``queue`` to idle worker ``i`` (or replace it if it died idle)."""
        w = self._workers[i]
        task = queue.popleft()
        try:
            if not w.process.is_alive():
                raise BrokenPipeError
            w.conn.send(task)
        except (BrokenPipeError, ConnectionResetError):
            queue.appendleft(task)
            self._retire(w, replace=True)
            return
        w.task = task

    def _collect(self, w: _Worker) -> Outcome:
        """The outcome of ``w``'s task (a ``"crash"`` failure if the worker died running it)."""
        task, w.task = w.task, None
        assert task is not None
        outcome: Outcome | None = None
        lost = ""
        try:
            if w.conn.poll():
                outcome = w.conn.recv()
        except Exception as exc:  # EOF or a truncated message from a dying worker
            lost = f"; its reply was unreadable: {type(exc).__name__}: {exc}"
        if outcome is None:
            if w.process.is_alive():
                w.process.terminate()
            w.process.join(_JOIN_TIMEOUT)
            outcome = Outcome(
                task.task_id,
                "failed",
                phase="crash",
                exc_type="WorkerCrash",
                message=(
                    f"the worker process died while running this block "
                    f"({_describe_exit(w.process.exitcode)}){lost}"
                ),
            )
            log.warning("worker for %r died on the block starting %s", task.model, task.origins[0])
        return outcome

    def _stop(self, w: _Worker) -> None:
        if w.process.is_alive():
            w.process.terminate()
            w.process.join(_JOIN_TIMEOUT)
        if w.process.is_alive():
            w.process.kill()
            w.process.join()
        w.conn.close()

    def _shutdown(self) -> None:
        """Ask started workers to exit; stop the ones still starting (they hold no work)."""
        asked = []
        for w in self._workers:
            if w.started:
                try:
                    w.conn.send(None)
                    asked.append(w)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        for w in asked:
            w.process.join(_JOIN_TIMEOUT)
        for w in self._workers:
            self._stop(w)
        self._workers = []

    def _terminate(self) -> None:
        for w in self._workers:
            self._stop(w)
        self._workers = []


def _describe_exit(code: int | None) -> str:
    if code is None:
        return "exit code unknown"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit code {code}"
