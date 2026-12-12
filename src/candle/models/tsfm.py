"""Optional zero-shot foundation-model forecaster: Amazon Chronos, run locally with PyTorch.

``chronos`` hands the last ``context_length`` daily closes up to each origin to a pretrained
Chronos time-series foundation model, takes the model's own quantile forecasts of the close
1, 7 and 30 days ahead, converts them to quantiles of the log return
``ln(Q(P[t+h]) / P[t])`` and maps the model's native quantile levels onto
:data:`candle.core.QUANTILE_LEVELS`.  Nothing is trained (zero-shot), nothing is paid for and no
API is called: the weights (Apache-2.0) download once, anonymously, from Hugging Face into the
standard HF cache and load from disk after that.

Why it is in the tournament, and what not to expect
    Studies from 2025-2026 agree that zero-shot foundation models do not beat a no-change
    forecast of the mean of financial returns, and that tree ensembles beat them.  ``chronos``
    is here to *measure* how well its distribution (interval calibration) does on Bitcoin and
    whether it helps the ensemble, rather than to assume either answer.

Defaults
    ``amazon/chronos-3-mini`` (46M parameters, Apache-2.0) reading the last 512 raw daily
    closes.  In a check on BTC daily closes 2019-2026 it scored best among Chronos-3
    tiny/mini/small and Chronos-2 at contexts of 512-2048, and raw closes beat log closes for
    this checkpoint; its pinball loss was statistically indistinguishable from a zero-mean
    EWMA-normal benchmark, with near-nominal interval coverage.  Its native quantile levels run
    from 0.001 to 0.999, so the grid's 0.005/0.995 tails need no extrapolation.

Contamination caveat
    A checkpoint's pretraining corpus may contain Bitcoin prices, directly or inside public
    collections of financial and web series, for part of the backtest period.  Chronos-3 states
    a training cutoff of 2025-01-15 (released 2026-11); Chronos-2 was released 2025-10 without a
    stated cutoff.  The backtest score for origins before a checkpoint's cutoff (or, without
    one, its release) is therefore an optimistic bound; only later origins are genuinely out of
    sample.

Runtime
    torch and chronos are imported only inside :meth:`ChronosForecaster.predict` (Forecaster
    rule 8), and ``isolated = True`` tells the runner to use a process that never imports
    LightGBM.  The model's direct quantile output is used (no sampling) and each series is
    forecast on its own (no cross-learning across origins), so forecasts are deterministic and
    causal; batches of different composition can differ in the last float bits.
    ``device="auto"`` prefers CUDA, then Apple's MPS, then the CPU, and falls back to the CPU
    when an operation fails on MPS.  (Chronos-3 in chronos-forecasting 3.0.0 casts a tensor to
    float64, which MPS does not support, so on Apple hardware it always ends up on the CPU.)
    The weights load sequentially, never in transformers' loader thread pool, in which about one
    fresh process in 300 deadlocked (see :func:`load_chronos_pipeline`).
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import re
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd

from ..core import HORIZONS, N_LEVELS, Dataset, ForecastSet, InsufficientData, interp_quantiles

log = logging.getLogger("candle.models.tsfm")

#: Checkpoint used by default (see "Defaults" above).
DEFAULT_CHECKPOINT = "amazon/chronos-3-mini"
#: Daily closes handed to the model per origin (fewer when less history exists).
DEFAULT_CONTEXT_LENGTH = 512
#: Series the model sees by default: raw closes.
DEFAULT_REPRESENTATION = "level"
#: Origins with fewer daily closes than this get no forecast (all-NaN slices).
MIN_HISTORY = 64
#: Series the model can see: raw ``"level"`` closes or ``"log"`` closes.
REPRESENTATIONS: tuple[str, ...] = ("level", "log")

#: ``representation="level"``: native levels below this one whose price quantile is at or below
#: zero are dropped and the tail is extrapolated; a forecast that would need to drop this level
#: or higher ones is treated as missing.
_MAX_DROPPED_LEVEL = 0.05

#: Read by transformers (``os.getenv``) on every load; a true value turns off its loader thread pool.
_ASYNC_LOAD_SWITCH = "HF_DEACTIVATE_ASYNC_LOAD"

_ALGORITHM_VERSION = "1"
_PREDICTION_LENGTH = max(HORIZONS)
_STEP_INDEX = np.asarray(HORIZONS) - 1

#: ``loader(checkpoint, device, num_threads)`` returns a pipeline with ``quantiles``,
#: ``model_context_length`` and ``predict_quantiles`` as in chronos-forecasting's
#: Chronos-2/Chronos-3 pipelines.
PipelineLoader = Callable[[str, str, int], Any]


def optional_packages_available() -> bool:
    """Whether torch and chronos-forecasting are installed (checked without importing them)."""
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "chronos"))


@contextlib.contextmanager
def _sequential_weight_loading() -> Iterator[None]:
    """Force transformers to load weights without its thread pool, inside the block only.

    Overrides any value the caller set and puts back what was there before (a value, or
    nothing), also when the block raises.
    """
    before = os.environ.get(_ASYNC_LOAD_SWITCH)
    os.environ[_ASYNC_LOAD_SWITCH] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(_ASYNC_LOAD_SWITCH, None)
        else:
            os.environ[_ASYNC_LOAD_SWITCH] = before


def load_chronos_pipeline(checkpoint: str, device: str, num_threads: int) -> Any:
    """Load a Chronos-2 or Chronos-3 pipeline in float32 onto ``device``.

    Loads from the local Hugging Face cache without touching the network; only if the
    checkpoint is not cached yet are its weights downloaded, anonymously (no token is sent,
    Hugging Face telemetry is turned off).  Sets torch's CPU thread count for the process to
    ``num_threads``: the runner gives this forecaster a process of its own (rule 8) and
    parallelises across processes (rule 7).
    """
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import torch
    from chronos import BaseChronosPipeline, Chronos2Pipeline, Chronos3Pipeline
    from transformers.utils import logging as hf_logging

    torch.set_num_threads(num_threads)
    kwargs: dict[str, Any] = {"device_map": device, "dtype": torch.float32, "token": False}
    # transformers 5 loads weights in a thread pool; there, about one fresh process in 300 deadlocked
    # (pool threads in safetensors' PySafeSlice.__getitem__ -> OnceLock::initialize waiting for the GIL,
    # the main thread on a lock).  Loading sequentially takes as long and gives bit-identical forecasts.
    with _sequential_weight_loading():
        bars_were_on = hf_logging.is_progress_bar_enabled()
        hf_logging.disable_progress_bar()  # a loading bar per backtest block is noise
        try:
            pipeline = BaseChronosPipeline.from_pretrained(checkpoint, local_files_only=True, **kwargs)
        except OSError:
            pipeline = None
        finally:
            if bars_were_on:
                hf_logging.enable_progress_bar()
        if pipeline is None:
            log.info("downloading %s from Hugging Face (once, anonymously)", checkpoint)
            pipeline = BaseChronosPipeline.from_pretrained(checkpoint, **kwargs)
    if not isinstance(pipeline, (Chronos2Pipeline, Chronos3Pipeline)):
        raise ValueError(
            f"{checkpoint} loads a {type(pipeline).__name__}; only Chronos-2 and Chronos-3 checkpoints are "
            "supported (they output quantiles directly, reach into the tails and forecast each series alone)"
        )
    return pipeline


def _resolve_device(device: str) -> str:
    """The concrete torch device for ``device`` (``"auto"``: CUDA, else MPS, else CPU)."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class ChronosForecaster:
    """Zero-shot quantile forecasts of the 1/7/30-day log return from a Chronos model.

    Implements :class:`candle.core.Forecaster`.  ``fit`` only checks that there is enough
    history; ``predict`` forecasts all origins with at least :data:`MIN_HISTORY` closes in one
    batched model call and returns all-NaN slices for the others.

    Parameters
    ----------
    checkpoint
        Hugging Face id (or local path) of a Chronos-2 or Chronos-3 checkpoint.
    context_length
        Number of daily closes up to and including the origin that the model reads.
    representation
        ``"level"`` feeds raw closes and takes ``ln(Q(P[t+h]) / P[t])``; ``"log"`` feeds log
        closes and reads log-return quantiles off directly.  Which is better depends on the
        checkpoint: re-check when changing it.
    device
        ``"auto"``, ``"cpu"``, ``"mps"`` or a CUDA device.  A failure on MPS switches this
        instance to the CPU for good.
    batch_size
        Series per forward pass inside the pipeline.
    num_threads
        torch CPU threads (one by default: the runner parallelises across processes).
    loader
        Loads the pipeline; tests inject a fake.  Must be picklable (a module-level function).
    """

    name = "chronos"
    isolated = True

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        *,
        context_length: int = DEFAULT_CONTEXT_LENGTH,
        representation: str = DEFAULT_REPRESENTATION,
        device: str = "auto",
        batch_size: int = 128,
        num_threads: int = 1,
        loader: PipelineLoader = load_chronos_pipeline,
    ) -> None:
        if representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}, got {representation!r}")
        if context_length < MIN_HISTORY:
            raise ValueError(f"context_length must be at least {MIN_HISTORY}, got {context_length}")
        if batch_size < 1 or num_threads < 1:
            raise ValueError(f"batch_size and num_threads must be positive, got {batch_size} and {num_threads}")
        if not (device in ("auto", "cpu", "mps") or device.startswith("cuda")):
            raise ValueError(f"device must be 'auto', 'cpu', 'mps' or a CUDA device, got {device!r}")
        self.checkpoint = checkpoint
        self.context_length = int(context_length)
        self.representation = representation
        self.device = device
        self.batch_size = int(batch_size)
        self.num_threads = int(num_threads)
        self.loader = loader
        #: Keys cached backtest forecasts: everything that changes them beyond float rounding,
        #: spelled so that it is safe inside a file name.
        settings = f"{checkpoint.replace('/', '--')}-{representation}-ctx{self.context_length}"
        self.version = f"{_ALGORITHM_VERSION}-" + re.sub(r"[^A-Za-z0-9._-]+", "_", settings)
        self._pipeline: Any = None
        self._active_device: str | None = None

    @property
    def active_device(self) -> str | None:
        """The device the model runs on; None until the first forecast loads it."""
        return self._active_device

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pipeline"] = None  # never pickle the model: it is reloaded lazily
        return state

    # ---- Forecaster protocol -----------------------------------------------------------

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> "ChronosForecaster":
        """Zero-shot: nothing to fit.  Raises :class:`InsufficientData` if history is too short."""
        n = ds.pos(train_end) + 1
        if n < MIN_HISTORY:
            raise InsufficientData(f"chronos needs {MIN_HISTORY} daily closes up to train_end, got {n}")
        return self

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet:
        """Quantiles of ``y[t, h]`` for every origin, from closes at or before ``t`` only."""
        pos = ds.index.get_indexer(origins)
        if (pos < 0).any():
            raise KeyError(f"origin {origins[pos < 0][0]} is not a row of the dataset")
        q = np.full((len(origins), len(HORIZONS), N_LEVELS), np.nan)
        rows = np.flatnonzero(pos + 1 >= MIN_HISTORY)
        if rows.size:
            series = self._model_space(ds.close.to_numpy(dtype=float))
            ends = pos[rows] + 1  # each context ends with the origin's own close
            # independent copies: torch shares memory with numpy input and must not see a read-only
            # pandas buffer or overlapping windows
            contexts = [series[max(0, end - self.context_length) : end].copy() for end in ends]
            levels, paths = self._forecast(contexts)
            q[rows] = self._log_return_quantiles(levels, paths[:, _STEP_INDEX, :], series[ends - 1])
        return ForecastSet(self.name, origins, q)

    # ---- internals -----------------------------------------------------------------------

    def _model_space(self, close: np.ndarray) -> np.ndarray:
        return np.log(close) if self.representation == "log" else close

    def _log_return_quantiles(self, levels: np.ndarray, native: np.ndarray, last: np.ndarray) -> np.ndarray:
        """Model quantiles of the series at each horizon -> log-return quantiles on the grid.

        ``native`` is (origins, horizons, native levels) in model space and ``last`` the
        origin's own value in model space.  In price space a wide forecast can put its lowest
        quantiles at or below zero (the pipeline clips at zero), where the log return does not
        exist; such levels are dropped and the tail is extrapolated from the remaining ones, as
        long as only levels below :data:`_MAX_DROPPED_LEVEL` are affected.  Any other slice that
        is not fully finite becomes all NaN: a missing forecast, not an error.
        """
        if self.representation == "log":
            ret = native - last[:, None, None]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                ret = np.log(native / last[:, None, None])
        out = np.full(native.shape[:-1] + (N_LEVELS,), np.nan)
        finite = np.isfinite(ret)
        whole = finite.all(axis=-1)
        out[whole] = interp_quantiles(levels, ret[whole])
        for i, j in zip(*np.nonzero(~whole)):
            first = int(np.argmax(finite[i, j]))  # number of leading levels without a log return
            if (
                np.isfinite(native[i, j]).all()
                and finite[i, j, first:].all()
                and levels[first] <= _MAX_DROPPED_LEVEL
            ):
                out[i, j] = interp_quantiles(levels[first:], ret[i, j, first:])
        missing = int(np.isnan(out[..., 0]).sum())
        if missing:
            log.debug("chronos: %d of %d forecast slices are not usable; returning NaN", missing, whole.size)
        return out

    def _forecast(self, contexts: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Native levels and the (origins, steps, levels) quantile paths, retrying on the CPU if MPS fails."""
        try:
            return self._run_pipeline(contexts)
        except (RuntimeError, TypeError, NotImplementedError) as exc:
            if self._active_device != "mps":
                raise
            log.info(
                "chronos: %s failed on MPS (%s: %s); falling back to CPU",
                self.checkpoint, type(exc).__name__, exc,
            )
            self._pipeline = None
            self._active_device = "cpu"
            return self._run_pipeline(contexts)

    def _run_pipeline(self, contexts: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        pipeline = self._load()
        levels = [float(level) for level in pipeline.quantiles]
        quantiles, _ = pipeline.predict_quantiles(
            list(contexts),
            prediction_length=_PREDICTION_LENGTH,
            quantile_levels=levels,
            batch_size=self.batch_size,
            cross_learning=False,  # forecast each origin alone: a joint batch would leak later origins
        )
        paths = np.stack([np.asarray(x, dtype=float).reshape(_PREDICTION_LENGTH, len(levels)) for x in quantiles])
        return np.asarray(levels), paths

    def _load(self) -> Any:
        if self._pipeline is None:
            if self._active_device is None:
                self._active_device = _resolve_device(self.device)
            pipeline = self.loader(self.checkpoint, self._active_device, self.num_threads)
            if pipeline.model_context_length < self.context_length:
                raise ValueError(
                    f"{self.checkpoint} reads at most {pipeline.model_context_length} steps; "
                    f"context_length={self.context_length} is too long"
                )
            log.debug("chronos: loaded %s on %s", self.checkpoint, self._active_device)
            self._pipeline = pipeline
        return self._pipeline


#: Registry entry; empty when the optional ``tsfm`` packages (torch, chronos-forecasting) are missing.
FORECASTERS: dict[str, Callable[[], ChronosForecaster]] = (
    {"chronos": ChronosForecaster} if optional_packages_available() else {}
)
