"""Offline weight cache checks using synthetic candles only."""
from dataclasses import asdict
import json
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from candle.tide import replay, weights
from candle.tide.frame import HOUR
from candle.tide.law import design

from .test_tide_law import SPLIT, _shocked, history, laws, raw


def test_numeric_round_trip_and_no_future_dependence(raw, history, tmp_path, monkeypatch):
    root = tmp_path / "tide"
    trained, digest, reused = weights.fitted(*raw, root, cutoff=SPLIT)
    assert not reused and re.fullmatch("[0-9a-f]{64}", digest)
    with np.load(root / "fit.npz", allow_pickle=False) as archive:
        assert all(archive[k].dtype.kind in "fu" for k in archive.files)
        assert archive["sha256"].tobytes().hex() == digest
        identity = json.loads(archive["metadata"].tobytes())["identity"]
        assert identity["train_sha256"] == replay.fingerprint(*raw, SPLIT - HOUR)
        assert identity["model_sha256"] == replay.code_hash()

    # Even the bar closing exactly at the cutoff must have no effect.
    btc, basket = raw
    btc = _shocked(btc, SPLIT - HOUR)
    basket = basket | {"ADA": _shocked(basket["ADA"], SPLIT - HOUR)}
    monkeypatch.setattr(replay, "learn", lambda *a, **kw: pytest.fail("Unnecessary refit"))
    restored, other, hit = weights.fitted(btc, basket, root, cutoff=SPLIT, save=False)
    assert hit and other == digest and restored.keys() == trained.keys()
    idx = pd.date_range(SPLIT, periods=12, freq="h")
    for key, before in trained.items():
        after = restored[key]
        np.testing.assert_equal(asdict(after), asdict(before))
        panel = history[before.asset]
        state = design(panel, before.hours)
        pd.testing.assert_frame_equal(before.predict(panel, state, idx), after.predict(panel, state, idx),
                                      check_exact=True)


def test_training_change_refits_and_read_only_keeps_original(raw, tmp_path):
    root = tmp_path / "tide"
    _, digest, reused = weights.fitted(*raw, root, cutoff=SPLIT, save=False)
    assert not reused and not root.exists()
    _, again, hit = weights.fitted(*raw, root, cutoff=SPLIT)
    assert not hit and again == digest
    btc, basket = raw
    basket = basket | {"ETH": _shocked(basket["ETH"], SPLIT - 4 * HOUR)}
    _, changed, hit = weights.fitted(btc, basket, root, cutoff=SPLIT, save=False)
    assert not hit and changed != digest
    assert weights.fitted(*raw, root, cutoff=SPLIT)[1:] == (digest, True)


def test_stale_or_damaged_cache_refits_and_repairs(raw, laws, tmp_path, monkeypatch):
    # Reuse a known fit to exercise multiple cache misses without repeated training.
    monkeypatch.setattr(replay, "learn", lambda btc, basket, cutoff: laws)

    def load(**kw):
        return weights.fitted(*raw, tmp_path, cutoff=SPLIT, **kw)[1:]

    digest, hit = load()
    assert not hit and load() == (digest, True)
    assert load(fresh=True) == (digest, False)
    path = tmp_path / "fit.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["btc_4_positive"][1, 0, 0] += 1  # Valid ZIP and CRC, wrong parameter digest.
    np.savez(path, **arrays)
    assert load(save=False) == (digest, False)
    assert load() == (digest, False)
    assert load() == (digest, True)
    path.write_bytes(path.read_bytes()[:128])
    assert load() == (digest, False)
    assert load() == (digest, True)
    with ZipFile(path, "w") as broken:
        broken.writestr("metadata.npy", b"not an array")
    assert load() == (digest, False)
    assert load() == (digest, True)
    monkeypatch.setattr(replay, "code_hash", lambda: "0" * 64)
    changed, hit = load()
    assert not hit and changed != digest
    assert load() == (changed, True)


def test_failed_replacement_keeps_last_complete_file(raw, laws, tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "learn", lambda btc, basket, cutoff: laws)
    _, digest, _ = weights.fitted(*raw, tmp_path, cutoff=SPLIT)

    def interrupted(handle, **arrays):
        handle.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(np, "savez", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        weights.fitted(*raw, tmp_path, cutoff=SPLIT, fresh=True)
    assert list(tmp_path.iterdir()) == [tmp_path / "fit.npz"]
    assert weights.fitted(*raw, tmp_path, cutoff=SPLIT)[1:] == (digest, True)
