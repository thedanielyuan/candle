"""Forecaster registry.

Each model module exports ``FORECASTERS``: a dict mapping a forecaster name to a zero-argument
callable that returns a fresh, unfitted instance.

* ``candle.models.stat``  benchmarks and volatility models (rw_hist, rw_ewma, garch, har)
* ``candle.models.gbm``   gradient-boosted models
* ``candle.models.tsfm``  optional zero-shot foundation model (needs the ``tsfm`` extra)
"""

from __future__ import annotations

from typing import Callable

from ..core import BASELINES, CHALLENGERS, Forecaster

Factory = Callable[[], Forecaster]


def get_registry(include_optional: bool = True) -> dict[str, Factory]:
    """All available forecaster factories, keyed by name."""
    from .gbm import FORECASTERS as gbm
    from .stat import FORECASTERS as stat

    registry: dict[str, Factory] = {**stat, **gbm}
    if include_optional:
        try:
            from .tsfm import FORECASTERS as tsfm
        except ImportError:
            tsfm = {}
        registry.update(tsfm)
    return registry


def member_names(registry: dict[str, Factory]) -> list[str]:
    """Names eligible for the ensemble: everything except benchmarks and challengers."""
    excluded = set(BASELINES) | set(CHALLENGERS)
    return [name for name in registry if name not in excluded]
