"""Fake forecasters for the engine tests.

They live in an importable module (not in a test file) because the engine runs them in spawned
worker processes, which import the class by its qualified name.  Each one records its calls as
JSON marker files in ``log_dir``: one file per call, so concurrent workers never share a file
and the number of files is an exact call counter.
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from candle.core import Dataset, ForecastSet, InsufficientData, utc_timestamp
from candle.testing import NaiveForecaster


class RecordingForecaster(NaiveForecaster):
    """NaiveForecaster that records every fit/predict call (pid, data seen, train_end, origins)."""

    def __init__(self, name: str = "rec", log_dir: Any = None, version: str = "1", vol_mult: float = 1.0):
        super().__init__(name, vol_mult=vol_mult)
        self.log_dir = None if log_dir is None else str(log_dir)
        self.version = version

    def _record(self, phase: str, ds: Dataset, **extra: Any) -> None:
        if self.log_dir is None:
            return
        rec = {
            "model": self.name,
            "phase": phase,
            "pid": os.getpid(),
            "t": time.time_ns(),
            "ds_end": ds.index[-1].isoformat(),
            "ds_len": len(ds),
            **extra,
        }
        (Path(self.log_dir) / f"{self.name}-{phase}-{uuid.uuid4().hex}.json").write_text(json.dumps(rec))

    def fit(self, ds: Dataset, train_end: pd.Timestamp) -> "RecordingForecaster":
        self._record("fit", ds, train_end=utc_timestamp(train_end).isoformat())
        return super().fit(ds, train_end)

    def predict(self, ds: Dataset, origins: pd.DatetimeIndex) -> ForecastSet:
        self._record("predict", ds, first=origins[0].isoformat(), last=origins[-1].isoformat(), n=len(origins))
        return super().predict(ds, origins)


class IsolatedRecordingForecaster(RecordingForecaster):
    """Claims to need PyTorch (rule 8), so the engine must run it in its dedicated process."""

    isolated = True


class FailingForecaster(RecordingForecaster):
    """Raises ``RuntimeError`` in ``phase`` for the blocks whose train_end is in ``fail_at``.

    With ``flag_file`` set, it fails only while that file exists, so a test can make a block
    fail once and succeed on the rerun.
    """

    def __init__(self, name="failing", log_dir=None, fail_at=(), phase="fit", flag_file=None, version="1"):
        super().__init__(name, log_dir, version)
        self.fail_at = {utc_timestamp(t).isoformat() for t in fail_at}
        self.phase = phase
        self.flag_file = None if flag_file is None else str(flag_file)

    def _should_fail(self, phase: str, block_start: pd.Timestamp) -> bool:
        armed = self.flag_file is None or Path(self.flag_file).exists()
        return armed and phase == self.phase and utc_timestamp(block_start).isoformat() in self.fail_at

    def fit(self, ds, train_end):
        if self._should_fail("fit", train_end):
            raise RuntimeError(f"planted fit failure at {train_end}")
        return super().fit(ds, train_end)

    def predict(self, ds, origins):
        if self._should_fail("predict", origins[0]):
            raise RuntimeError(f"planted predict failure at {origins[0]}")
        return super().predict(ds, origins)


class BadOutputForecaster(NaiveForecaster):
    """Returns output that violates the ForecastSet contract in one of several ways."""

    def __init__(self, name: str = "bad", mode: str = "wrong_origins"):
        super().__init__(name)
        self.mode = mode

    def predict(self, ds, origins):
        fs = super().predict(ds, origins)
        if self.mode == "wrong_origins":
            return fs.select(origins[:-1])
        if self.mode == "not_a_forecastset":
            return fs.to_frame()
        if self.mode == "wrong_horizons":
            return ForecastSet(self.name, origins, fs.q[:, :2], (1, 7))
        if self.mode == "crossing":  # valid at construction, then corrupted in place
            fs.q[:, :, 10] = fs.q[:, :, 0] - 1.0
            return fs
        raise ValueError(self.mode)


class FitReturnsNone(NaiveForecaster):
    """Forgets to return self from fit."""

    def fit(self, ds, train_end):
        super().fit(ds, train_end)


class CrashingForecaster(RecordingForecaster):
    """Kills its own process (as a segfault would) in fit for the block starting at ``crash_at``."""

    def __init__(self, name="crashing", log_dir=None, crash_at=None):
        super().__init__(name, log_dir)
        self.crash_at = utc_timestamp(crash_at).isoformat()

    def fit(self, ds, train_end):
        if utc_timestamp(train_end).isoformat() == self.crash_at:
            os._exit(3)
        return super().fit(ds, train_end)


class TorchTouchingForecaster(RecordingForecaster):
    """A non-isolated forecaster that loads 'torch' (simulated with a stub module)."""

    def fit(self, ds, train_end):
        sys.modules.setdefault("torch", types.ModuleType("torch"))
        return super().fit(ds, train_end)


class LightgbmTouchingIsolated(IsolatedRecordingForecaster):
    """An isolated forecaster that loads 'lightgbm' (simulated with a stub module)."""

    def fit(self, ds, train_end):
        sys.modules.setdefault("lightgbm", types.ModuleType("lightgbm"))
        return super().fit(ds, train_end)


class RealLightgbmForecaster(RecordingForecaster):
    """Imports the real LightGBM in fit and records which native runtimes its process holds."""

    def fit(self, ds, train_end):
        import lightgbm  # noqa: F401

        self._record("runtime", ds, torch="torch" in sys.modules, lightgbm="lightgbm" in sys.modules)
        return super().fit(ds, train_end)


class RealTorchForecaster(IsolatedRecordingForecaster):
    """Imports the real PyTorch in fit (lazily, as rule 8 requires) and records the runtimes."""

    def fit(self, ds, train_end):
        import torch

        torch.zeros(3).sum()  # make sure its OpenMP runtime actually initialises
        self._record("runtime", ds, torch="torch" in sys.modules, lightgbm="lightgbm" in sys.modules)
        return super().fit(ds, train_end)


class Unpicklable(NaiveForecaster):
    """Holds a lambda, so it cannot be sent to a worker process (violates rule 7)."""

    def __init__(self):
        super().__init__("unpicklable")
        self.hook = lambda x: x


def read_calls(log_dir: Path, phase: str | None = None, model: str | None = None) -> list[dict[str, Any]]:
    """All recorded calls, optionally filtered by phase and model."""
    calls = [json.loads(p.read_text()) for p in sorted(Path(log_dir).glob("*.json"))]
    return [c for c in calls if (phase is None or c["phase"] == phase) and (model is None or c["model"] == model)]


def clear_calls(log_dir: Path) -> None:
    for p in Path(log_dir).glob("*.json"):
        p.unlink()


def shifted_dataset(ds: Dataset, hours: int) -> Dataset:
    """The same bars and features relabelled ``hours`` later (bars anchored at another hour)."""
    from candle.core import utc_index

    idx = utc_index(ds.index + pd.Timedelta(hours=hours))
    return Dataset(ds.bars.set_axis(idx), ds.features.set_axis(idx), dict(ds.meta))


def reference_walk_forward(ds: Dataset, factory, start, end, refit_every: int) -> ForecastSet:
    """The plain sequential loop the engine must reproduce exactly."""
    origins = ds.index[(ds.index >= utc_timestamp(start)) & (ds.index <= utc_timestamp(end))]
    parts = []
    for k in range(0, len(origins), refit_every):
        block = origins[k : k + refit_every]
        model = factory()
        data = ds.truncate(block[-1])
        try:
            model.fit(data, block[0])
        except InsufficientData:
            parts.append(ForecastSet.nan(model.name, block))
            continue
        parts.append(model.predict(data, block))
    return ForecastSet.concat(parts)


def same(a: ForecastSet, b: ForecastSet) -> bool:
    """Bit-identical forecasts (NaN equal to NaN)."""
    return a.origins.equals(b.origins) and a.horizons == b.horizons and np.array_equal(a.q, b.q, equal_nan=True)
