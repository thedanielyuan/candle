"""Fixtures shared by every test module.  Owned by the orchestrator; do not edit."""

from __future__ import annotations

import pytest

from candle.core import Dataset
from candle.testing import make_synthetic_dataset


@pytest.fixture(scope="session")
def synth_ds() -> Dataset:
    """The standard synthetic dataset (2200 daily bars from 2019-01-01, seed 0)."""
    return make_synthetic_dataset()


@pytest.fixture(scope="session")
def synth_ds_small() -> Dataset:
    """A shorter synthetic dataset for quick tests (900 daily bars, seed 1)."""
    return make_synthetic_dataset(n=900, seed=1)
