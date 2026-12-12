"""Paths and tunable settings.  Everything lives under one home directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _default_home() -> Path:
    env = os.environ.get("CANDLE_HOME")
    if env:
        return Path(env).expanduser().resolve()
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").exists():
        return repo
    return Path.cwd()


@dataclass(frozen=True)
class Settings:
    """Project-wide settings.  Override the home directory with ``$CANDLE_HOME``."""

    home: Path

    #: First daily bar kept in the dataset (earlier history is too thin to learn from).
    history_start: str = "2013-01-01"
    #: First forecast origin of the walk-forward backtest.
    backtest_start: str = "2016-01-01"
    #: Models are refitted every this many daily origins during the walk-forward.
    refit_every: int = 30

    @property
    def raw_dir(self) -> Path:
        """Cached raw source tables (one parquet file per source)."""
        return self.home / "data" / "raw"

    @property
    def artifacts_dir(self) -> Path:
        """Backtest forecasts, metrics, ensemble state and the live forecast ledger."""
        return self.home / "artifacts"

    @property
    def reports_dir(self) -> Path:
        """Generated HTML reports."""
        return self.home / "reports"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(home=_default_home())
