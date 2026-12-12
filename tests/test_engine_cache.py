"""Block cache: reuse, invalidation, growth of the last block, failures, corruption."""

from __future__ import annotations

import functools
import json
from dataclasses import replace

import numpy as np
import pytest

from candle.backtest.engine import WalkForwardConfig, walk_forward

from .helpers_engine import (
    FailingForecaster,
    RecordingForecaster,
    clear_calls,
    read_calls,
    reference_walk_forward,
    same,
)

EVERY = 20


@pytest.fixture(scope="module")
def ds(synth_ds_small):
    return synth_ds_small


@pytest.fixture
def logs(tmp_path):
    d = tmp_path / "calls"
    d.mkdir()
    return d


@pytest.fixture
def cfg(ds, tmp_path):
    # origins rows 100..199: five full blocks of 20
    return WalkForwardConfig(
        start=ds.index[100],
        end=ds.index[199],
        refit_every=EVERY,
        n_jobs=2,
        cache_dir=tmp_path / "cache",
        data_key="synth",
    )


def rec(logs, name="rec", version="1"):
    return {name: functools.partial(RecordingForecaster, name, logs, version)}


def run(ds, factories, cfg, logs, model="rec"):
    """Run the walk-forward; return the result and the blocks (train_end) that were fitted."""
    clear_calls(logs)
    res = walk_forward(ds, factories, cfg)
    return res, sorted(c["train_end"] for c in read_calls(logs, "fit", model))


def test_reuse_and_invalidation(ds, cfg, logs):
    first, fits = run(ds, rec(logs), cfg, logs)
    assert len(fits) == 5

    # a second run does no work and returns the same forecasts
    again, fits = run(ds, rec(logs), cfg, logs)
    assert fits == [] and read_calls(logs) == []
    assert same(first.forecasts["rec"], again.forecasts["rec"])
    assert again.timings.loc["rec", "cached"] == 5 and again.timings.loc["rec", "computed"] == 0

    files = sorted((cfg.cache_dir / "rec").rglob("*"))
    assert len([p for p in files if p.suffix == ".parquet"]) == 5
    assert not [p for p in files if p.name.endswith(".tmp")]
    (manifest,) = [p for p in files if p.name == "manifest.json"]
    key = json.loads(manifest.read_text())
    assert key["model"] == "rec" and key["version"] == "1" and key["refit_every"] == EVERY
    assert key["data_key"] == "synth" and key["start"] == ds.index[100].isoformat()

    # a corrupt file costs only its block
    sorted((cfg.cache_dir / "rec").rglob("*.parquet"))[1].write_bytes(b"not a parquet file")
    res, fits = run(ds, rec(logs), cfg, logs)
    assert fits == [ds.index[120].isoformat()] and same(res.forecasts["rec"], first.forecasts["rec"])

    # anything in the key, or fresh=True, recomputes every block
    assert len(run(ds, rec(logs, version="2"), cfg, logs)[1]) == 5
    assert len(run(ds, rec(logs), replace(cfg, data_key="other"), logs)[1]) == 5
    assert len(run(ds, rec(logs), replace(cfg, refit_every=25), logs)[1]) == 4
    assert len(run(ds, rec(logs), replace(cfg, fresh=True), logs)[1]) == 5

    # fresh=True rewrote the cache; a model added later is cached independently
    res, fits = run(ds, {**rec(logs), **rec(logs, "b")}, cfg, logs)
    assert fits == [] and len(read_calls(logs, "fit", "b")) == 5
    assert same(res.forecasts["rec"], first.forecasts["rec"])
    assert same(res.forecasts["b"], first.forecasts["rec"].renamed("b"))


def test_a_grown_last_block_is_recomputed_and_earlier_blocks_are_not(ds, cfg, logs):
    short = replace(cfg, end=ds.index[189])  # last block has 10 of 20 origins
    assert len(run(ds, rec(logs), short, logs)[1]) == 5
    # an incomplete last block is recomputed on every run
    assert run(ds, rec(logs), short, logs)[1] == [ds.index[180].isoformat()]
    # the last block is now full and two more follow
    longer = replace(cfg, end=ds.index[229])
    res, fits = run(ds, rec(logs), longer, logs)
    assert fits == [ds.index[k].isoformat() for k in (180, 200, 220)]
    ref = reference_walk_forward(ds, functools.partial(RecordingForecaster, "rec"), longer.start, longer.end, EVERY)
    assert same(res.forecasts["rec"], ref)


def test_failed_blocks_are_not_cached(ds, cfg, logs, tmp_path):
    flag = tmp_path / "fail.flag"
    flag.touch()
    bad_block = ds.index[140]
    factories = {"f": functools.partial(FailingForecaster, "f", logs, fail_at=[bad_block], flag_file=flag)}
    first, _ = run(ds, factories, cfg, logs, "f")
    assert [f.block_start for f in first.failures] == [bad_block]
    flag.unlink()
    second, fits = run(ds, factories, cfg, logs, "f")
    assert second.failures == [] and fits == [bad_block.isoformat()]
    assert np.isfinite(second.forecasts["f"].q).all()
