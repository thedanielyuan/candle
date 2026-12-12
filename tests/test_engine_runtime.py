"""Rule 8 with the real native runtimes: LightGBM in regular workers, PyTorch in the isolated one."""

from __future__ import annotations

import functools
import os
import sys

import numpy as np
import pytest

from candle.backtest.engine import WalkForwardConfig, walk_forward

from .helpers_engine import RealLightgbmForecaster, RealTorchForecaster, read_calls


@pytest.mark.slow
def test_lightgbm_and_torch_never_share_a_process(synth_ds_small, tmp_path):
    parent_had = {m: m in sys.modules for m in ("torch", "lightgbm")}
    ds = synth_ds_small
    factories = {
        "gbm_a": functools.partial(RealLightgbmForecaster, "gbm_a", tmp_path),
        "tsfm": functools.partial(RealTorchForecaster, "tsfm", tmp_path),
        "gbm_b": functools.partial(RealLightgbmForecaster, "gbm_b", tmp_path),
    }
    cfg = WalkForwardConfig(start=ds.index[100], end=ds.index[219], refit_every=20, n_jobs=3)
    res = walk_forward(ds, factories, cfg)
    assert res.failures == []
    assert all(np.isfinite(fs.q).all() for fs in res.forecasts.values())

    runtime = read_calls(tmp_path, "runtime")
    gbm = [c for c in runtime if c["model"].startswith("gbm")]
    tsfm = [c for c in runtime if c["model"] == "tsfm"]
    assert len(gbm) == 12 and len(tsfm) == 6
    assert all(c["lightgbm"] and not c["torch"] for c in gbm)
    assert all(c["torch"] and not c["lightgbm"] for c in tsfm)
    assert len({c["pid"] for c in tsfm}) == 1
    assert not {c["pid"] for c in tsfm} & {c["pid"] for c in gbm}
    assert os.getpid() not in {c["pid"] for c in runtime}
    assert {m: m in sys.modules for m in ("torch", "lightgbm")} == parent_had  # the parent loaded neither
