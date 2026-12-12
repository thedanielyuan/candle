"""Test doubles for ``candle.models.tsfm``: a fake Chronos pipeline that never touches torch.

The fake has the call signature the forecaster uses on a real Chronos-2/Chronos-3 pipeline
(``quantiles``, ``model_context_length``, ``predict_quantiles``) and returns deterministic
quantiles derived from each context, so tests can check context construction, conversion
and look-ahead without loading a model.  Loaders are module-level functions so that
forecasters holding them stay picklable.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.special import ndtri

#: Native levels of the fake model: Chronos-2's 21 levels (0.01, 0.05, ..., 0.95, 0.99).
FAKE_LEVELS: list[float] = [0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99]


class FakeChronosPipeline:
    """Deterministic stand-in for a Chronos-2/Chronos-3 pipeline.

    For a context ``x`` the forecast of step ``s`` at level ``a`` is
    ``x[-1] + drift * s + spread * sqrt(s) * Phi^-1(a)``, where ``drift`` is the mean and
    ``spread`` the standard deviation of the context's first differences.  Every value of the
    context therefore influences the forecast, so a leaked future close would show.

    ``calls`` records the arguments of every ``predict_quantiles`` call.  With
    ``fail_on_device`` equal to ``device`` every call raises ``TypeError``, imitating an
    operation the MPS backend does not support.  ``nan_contexts`` lists context lengths for
    which the fake returns NaN, imitating a model that cannot forecast a series.
    """

    def __init__(
        self,
        device: str = "cpu",
        *,
        fail_on_device: str | None = None,
        nan_contexts: Sequence[int] = (),
        model_context_length: int = 8192,
    ) -> None:
        self.device = device
        self.fail_on_device = fail_on_device
        self.nan_contexts = set(nan_contexts)
        self.model_context_length = model_context_length
        self.quantiles = list(FAKE_LEVELS)
        self.calls: list[dict[str, Any]] = []

    def predict_quantiles(
        self,
        inputs: Sequence[np.ndarray],
        prediction_length: int | None = None,
        quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        **predict_kwargs: Any,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        unexpected = set(predict_kwargs) - {"batch_size", "context_length", "cross_learning"}
        if unexpected:
            raise TypeError(f"Unexpected keyword arguments: {sorted(unexpected)}.")
        self.calls.append(
            {
                "raw_inputs": list(inputs),
                "inputs": [np.array(x, dtype=float) for x in inputs],
                "prediction_length": prediction_length,
                "quantile_levels": list(quantile_levels),
                **predict_kwargs,
            }
        )
        if self.fail_on_device is not None and self.device == self.fail_on_device:
            raise TypeError(f"operation not supported on {self.device}")
        steps = np.arange(1, prediction_length + 1, dtype=float)
        z = ndtri(np.asarray(quantile_levels, dtype=float))
        quantiles, medians = [], []
        for x in inputs:
            x = np.asarray(x, dtype=float)
            d = np.diff(x)
            out = x[-1] + d.mean() * steps[:, None] + d.std() * np.sqrt(steps)[:, None] * z[None, :]
            if len(x) in self.nan_contexts:
                out[:] = np.nan
            quantiles.append(out[None, :, :])
            medians.append(out[None, :, len(z) // 2])
        return quantiles, medians


def fake_loader(checkpoint: str, device: str, num_threads: int) -> FakeChronosPipeline:
    """Loader returning a fresh fake pipeline on ``device``."""
    return FakeChronosPipeline(device)


def forbidden_loader(checkpoint: str, device: str, num_threads: int) -> FakeChronosPipeline:
    """Loader for tests that must never load a model."""
    raise AssertionError("the model must not be loaded here")


class RecordingLoader:
    """Loader that hands out fakes (built with ``fake_kwargs``) and remembers each one and its arguments."""

    def __init__(self, **fake_kwargs: Any) -> None:
        self.fake_kwargs = fake_kwargs
        self.loaded: list[tuple[str, str, int, FakeChronosPipeline]] = []

    def __call__(self, checkpoint: str, device: str, num_threads: int) -> FakeChronosPipeline:
        pipeline = FakeChronosPipeline(device, **self.fake_kwargs)
        self.loaded.append((checkpoint, device, num_threads, pipeline))
        return pipeline

    @property
    def calls(self) -> list[dict[str, Any]]:
        """Every ``predict_quantiles`` call made on any pipeline this loader handed out."""
        return [call for *_, pipeline in self.loaded for call in pipeline.calls]
