"""Raw source tables -> :class:`candle.core.Dataset`: daily bars plus a causal feature matrix.

Public API
----------
``build_bars(raw, *, anchor_hour=0, start=None, end=None)``
    Gapless daily bars labelled by close time (see :func:`build_bars`).
``build_dataset(raw, *, anchor_hour=0, start=None, end=None)``
    Bars plus every feature in :data:`FEATURES`; row ``t`` uses only what was knowable at
    ``t``.
``FEATURES``
    ``name -> FeatureSpec`` (``.family``, ``.description``, ``.sources``,
    ``.availability``), in column order.
``feature_table()``
    The catalogue as a DataFrame, for documentation and the report.
``SOURCES``
    The raw tables' availability rules and staleness caps (``name -> SourceRule``).
"""

from .availability import SOURCES, SourceRule, available_at
from .bars import build_bars
from .catalog import FEATURES, FeatureSpec, feature_table
from .dataset import build_dataset

__all__ = [
    "FEATURES",
    "SOURCES",
    "FeatureSpec",
    "SourceRule",
    "available_at",
    "build_bars",
    "build_dataset",
    "feature_table",
]
