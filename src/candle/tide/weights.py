"""Local, pickle-free storage for Tide's fitted projections and empirical paths."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from candle.core import utc_timestamp
from candle.data.store import _atomic_write
from candle.data.validate import iso
from . import replay
from .frame import BARRIERS, HOUR
from .law import CHECKPOINTS, MODEL, Law, Paths, Projection
from .replay import CUTOFF, Laws

_SUMMARY = ("first", "last", "last_outcome", "n", "baseline_up", "baseline_pump", "baseline_dump", "baseline_either")
_SIGNS = ("positive", "negative")


def _digest(arrays: dict[str, np.ndarray]) -> str:
    """Hash canonical arrays, including the JSON header, independently of ZIP packaging."""
    sha = hashlib.sha256()
    for name, values in sorted(arrays.items()):
        sha.update(json.dumps([name, values.dtype.str, values.shape]).encode())
        sha.update(values.tobytes())
    return sha.hexdigest()


def _pack(laws: Laws, identity: dict) -> dict[str, np.ndarray]:
    arrays, specs = {}, {}
    for (asset, hours), law in laws.items():
        key = f"{asset}_{hours}"
        spec = specs[key] = {k: getattr(law, k) for k in _SUMMARY}
        for name in ("tilt", "size"):
            p = getattr(law, name)
            spec[name] = (p.columns, p.intercept)
            arrays[f"{key}_{name}"] = np.asarray([p.center, p.scale, p.beta], dtype="<f8")
        # Each sign has the same sample count at the final horizon and its checkpoints.
        pairs = [(law.positive, law.negative), *(law.checkpoints[t] for t in CHECKPOINTS.get(hours, ()))]
        for sign, group in zip(_SIGNS, zip(*pairs)):
            arrays[f"{key}_{sign}"] = np.asarray(
                [[p.magnitude, p.rise, p.fall, p.either] for p in group], dtype="<f8"
            )
    header = json.dumps({"identity": identity, "laws": specs}, sort_keys=True, allow_nan=False)
    arrays["metadata"] = np.frombuffer(header.encode(), dtype=np.uint8)
    return arrays


def _unpack(asset, hours, specs, arrays) -> Law:
    key = f"{asset}_{hours}"
    spec = specs[key]

    def projection(name):
        columns, intercept = spec[name]
        values = arrays[f"{key}_{name}"]
        if values.shape != (3, len(columns)) or (values[1] <= 0).any():
            raise ValueError("Invalid projection")
        return Projection(tuple(columns), *values, intercept)

    steps = CHECKPOINTS.get(hours, ())
    groups = []
    for sign in _SIGNS:
        values = arrays[f"{key}_{sign}"]
        if values.ndim != 3 or values.shape[:2] != (1 + len(steps), 4) or not values.shape[2]:
            raise ValueError("Invalid paths")
        groups.append([Paths(*rows) for rows in values])
    pair, *prefixes = zip(*groups)
    if sum(len(p.magnitude) for p in pair) != spec["n"]:
        raise ValueError("Invalid training sample count")
    return Law(asset, hours, **{k: spec[k] for k in _SUMMARY}, tilt=projection("tilt"), size=projection("size"),
               positive=pair[0], negative=pair[1], checkpoints=dict(zip(steps, prefixes)))


def _array(archive, name, dtype):
    # NumPy returns raw bytes for ZIP entries without a valid .npy header.
    value = archive[name]
    if not isinstance(value, np.ndarray) or value.dtype != dtype:
        raise ValueError(f"Invalid Tide array {name}")
    return value


def _restore(path: Path, identity: dict) -> tuple[Laws, str]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = _array(archive, "metadata", np.uint8)
        header = json.loads(metadata.tobytes())
        if header["identity"] != identity:
            raise ValueError("Different Tide training data or specification")
        arrays = {name: _array(archive, name, "<f8") for name in archive.files if name not in ("metadata", "sha256")}
        arrays["metadata"] = metadata
        digest = _digest(arrays)
        if _array(archive, "sha256", np.uint8).tobytes().hex() != digest:
            raise ValueError("Invalid Tide parameter checksum")
    laws = {(a, h): _unpack(a, h, header["laws"], arrays) for a in replay.ASSETS for h in BARRIERS}
    return laws, digest


def fitted(btc, basket, root: Path, *, cutoff=CUTOFF, save=True, fresh=False) -> tuple[Laws, str, bool]:
    """Return the fitted laws, parameter SHA-256 and whether this was a cache hit."""
    cutoff = utc_timestamp(cutoff)
    identity = {
        "schema": 1, "model": MODEL, "model_sha256": replay.code_hash(),
        "train_before": iso(cutoff), "train_sha256": replay.fingerprint(btc, basket, cutoff - HOUR),
    }
    path = root / "fit.npz"
    if not fresh and path.is_file():
        try:
            laws, digest = _restore(path, identity)
            return laws, digest, True
        except (BadZipFile, EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            pass  # A stale or damaged optional cache must never change the forecast.
    laws = replay.learn(btc, basket, cutoff=cutoff)
    arrays = _pack(laws, identity)
    digest = _digest(arrays)
    if save:
        def write(tmp):
            with tmp.open("wb") as handle:
                np.savez(handle, sha256=np.frombuffer(bytes.fromhex(digest), dtype=np.uint8), **arrays)

        _atomic_write(path, write)
    return laws, digest, False
