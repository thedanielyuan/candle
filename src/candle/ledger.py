"""The live ledger: every forecast candle has issued, and how each one turned out.

The backtest says how the method *would have* done; the ledger is the tool's real,
out-of-sample record, accumulated from the day it is first run.  It is an append-only
JSON-lines file (``<artifacts_dir>/ledger.jsonl``), one record per issued live forecast:

``format``, ``issued_at``, ``origin``, ``origin_price``, ``anchor_hour``, ``model``,
``tool_version``, ``model_versions``, ``ensemble_as_of``, ``weights`` (per horizon, member ->
weight), ``levels`` (:data:`LEDGER_LEVELS`) and ``horizons``: one entry per horizon with
``days``, ``target_time`` (origin + days), ``prob_up`` and the quantiles at ``levels`` both as
log returns (``log_return_quantiles``) and as prices (``price_quantiles``); a horizon without a
forecast has ``null`` there.

Rules
    * At most one record per live origin: re-running within the same hour issues nothing new,
      and the first forecast issued for an origin is the one that counts.
    * A horizon has *matured* when the hourly bar closing at its target time exists in the
      hourly table (``btc_1h`` stamps bars at their open, so that is the row stamped
      ``target - 1h``); the realized price is that bar's close.  If newer bars exist but that
      one is missing (an exchange outage), the horizon is ``missing`` and never scored.
    * A line that cannot be read (a torn write, hand editing) is skipped with a warning; it
      never stops the tool.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .core import HORIZONS, ContractError, level_index, pinball_loss, utc_timestamp

__all__ = ["LEDGER_FORMAT", "LEDGER_LEVELS", "OUTCOME_COLUMNS", "SUMMARY_COLUMNS", "Ledger", "make_record", "score", "summarize"]

log = logging.getLogger("candle.ledger")

#: Version of the record layout.
LEDGER_FORMAT = 1

#: Quantile levels stored per horizon: the median and the 50%, 80%, 90% and 95% central intervals.
LEDGER_LEVELS: tuple[float, ...] = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)

_LEVELS = np.asarray(LEDGER_LEVELS)
_I = {level: i for i, level in enumerate(LEDGER_LEVELS)}
#: Central intervals scored: coverage -> (lower level, upper level).
_INTERVALS: dict[int, tuple[float, float]] = {50: (0.25, 0.75), 80: (0.1, 0.9), 95: (0.025, 0.975)}
_HOUR = pd.Timedelta(hours=1)

_RECORD_KEYS = ("format", "issued_at", "origin", "origin_price", "horizons", "levels")

#: Columns of :func:`score`'s table (one row per record and horizon).
OUTCOME_COLUMNS: tuple[str, ...] = (
    "issued_at", "origin", "days", "target_time", "origin_price", "prob_up", "status", "realized",
    "log_return", "median", "lo_50", "hi_50", "lo_80", "hi_80", "lo_95", "hi_95",
    "inside_50", "inside_80", "inside_95", "pinball", "hit",
)  # fmt: skip

#: Columns of :func:`summarize`'s table (index: horizon in days).
SUMMARY_COLUMNS: tuple[str, ...] = (
    "issued", "matured", "pending", "missing", "coverage_50", "coverage_80", "coverage_95",
    "pinball", "n_direction", "hit_rate", "always_up_rate",
)  # fmt: skip


def _iso(value: Any) -> str:
    return utc_timestamp(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite(value: Any) -> float | None:
    """``value`` as a float, or None if it is missing or not finite."""
    if value is None:
        return None
    x = float(value)
    return x if math.isfinite(x) else None


# --------------------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------------------


def make_record(
    *,
    issued_at: Any,
    origin: Any,
    origin_price: float,
    anchor_hour: int,
    quantiles: Mapping[int, np.ndarray],
    prob_up: Mapping[int, float],
    tool_version: str,
    model_versions: Mapping[str, str],
    ensemble_as_of: Any,
    weights: Mapping[int, Mapping[str, float]],
    model: str = "final",
) -> dict[str, Any]:
    """One ledger record (plain JSON types) for a forecast issued at ``issued_at``.

    ``quantiles[h]`` holds the forecast's log-return quantiles on the full
    :data:`~candle.core.QUANTILE_LEVELS` grid (all NaN when there is no forecast for ``h``);
    the record keeps :data:`LEDGER_LEVELS` of them, as log returns and as prices
    ``origin_price * exp(q)``.
    """
    price = float(origin_price)
    if not (math.isfinite(price) and price > 0):
        raise ContractError(f"ledger record: origin_price must be a positive number, got {origin_price!r}")
    origin_ts = utc_timestamp(origin)
    idx = [level_index(level) for level in LEDGER_LEVELS]
    rows = []
    for h in sorted(quantiles):
        q = np.asarray(quantiles[h], dtype=float)
        picked: list[float] | None = None
        if np.isfinite(q).all():
            sel = q[idx]
            if (np.diff(sel) < -1e-12).any():
                raise ContractError(f"ledger record: quantiles for {h} days must be non-decreasing")
            picked = [float(x) for x in sel]
        rows.append(
            {
                "days": int(h),
                "target_time": _iso(origin_ts + pd.Timedelta(days=int(h))),
                "prob_up": _finite(prob_up.get(h)) if picked is not None else None,
                "log_return_quantiles": picked,
                "price_quantiles": None if picked is None else [float(price * math.exp(x)) for x in picked],
            }
        )
    return {
        "format": LEDGER_FORMAT,
        "issued_at": _iso(issued_at),
        "origin": _iso(origin_ts),
        "origin_price": price,
        "anchor_hour": int(anchor_hour),
        "model": model,
        "tool_version": tool_version,
        "model_versions": {str(k): str(v) for k, v in model_versions.items()},
        "ensemble_as_of": _iso(ensemble_as_of),
        "weights": {str(h): {str(m): float(w) for m, w in ws.items()} for h, ws in weights.items()},
        "levels": list(LEDGER_LEVELS),
        "horizons": rows,
    }


def _check_record(rec: Any) -> None:
    """Raise ValueError unless ``rec`` has the shape :func:`make_record` produces."""
    if not isinstance(rec, dict):
        raise ValueError("not a JSON object")
    missing = [k for k in _RECORD_KEYS if k not in rec]
    if missing:
        raise ValueError(f"missing keys {missing}")
    if rec["format"] != LEDGER_FORMAT:
        raise ValueError(f"unknown format {rec['format']!r}")
    if [float(x) for x in rec["levels"]] != list(LEDGER_LEVELS):
        raise ValueError("unexpected quantile levels")
    utc_timestamp(rec["origin"]), utc_timestamp(rec["issued_at"])
    if not float(rec["origin_price"]) > 0:
        raise ValueError("origin_price must be positive")
    for row in rec["horizons"]:
        int(row["days"]), utc_timestamp(row["target_time"])
        q = row["log_return_quantiles"]
        if q is not None and len(q) != len(LEDGER_LEVELS):
            raise ValueError("quantile list has the wrong length")


# --------------------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------------------


class Ledger:
    """The append-only JSON-lines file of issued live forecasts."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        #: Lines skipped as unreadable by the last :meth:`read`.
        self.n_corrupt = 0

    def read(self) -> list[dict[str, Any]]:
        """Every readable record, in file order; unreadable lines are skipped with a warning."""
        self.n_corrupt = 0
        if not self.path.exists():
            return []
        records = []
        with self.path.open("r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    _check_record(rec)
                except (ValueError, TypeError, KeyError) as exc:
                    self.n_corrupt += 1
                    log.warning("ledger %s: skipping unreadable line %d (%s)", self.path, lineno, exc)
                    continue
                records.append(rec)
        return records

    def has_origin(self, origin: Any) -> bool:
        """Whether a forecast for this live origin has already been issued."""
        key = _iso(origin)
        return any(_iso(r["origin"]) == key for r in self.read())

    def append(self, record: Mapping[str, Any]) -> bool:
        """Append ``record`` unless one for its origin exists; returns whether it was written.

        The line is flushed and fsynced.  If the file does not end with a newline (a write was
        torn by a crash), one is added first so the damage stays confined to that line.
        """
        _check_record(dict(record))
        if self.has_origin(record["origin"]):
            log.info("ledger: a forecast for origin %s was already issued; not adding another", record["origin"])
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
        with self.path.open("ab") as fh:
            if fh.tell() > 0 and not _ends_with_newline(self.path):
                fh.write(b"\n")
            fh.write(line.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        return True


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) == b"\n"


# --------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------


def score(records: Iterable[Mapping[str, Any]], hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per (record, horizon) with its status and, once matured, its outcome.

    ``hourly`` is the ``btc_1h`` table (index = bar open time, column ``close``).  ``status`` is
    ``"matured"``, ``"pending"`` (the target is after the newest bar's close), ``"missing"``
    (the bar closing at the target does not exist, though later ones do) or ``"no forecast"``.
    Prices are in USD; ``log_return`` is ``ln(realized / origin_price)``; ``pinball`` is the mean
    pinball loss over :data:`LEDGER_LEVELS` in log-return units; ``hit`` is 1 when the call
    (``prob_up > 0.5`` means up) was right, 0 when wrong, 0.5 for ``prob_up == 0.5``, and NaN when
    the price did not change or the horizon has not matured.  See :data:`OUTCOME_COLUMNS`.
    """
    closes = hourly["close"]
    newest_close = closes.index[-1] + _HOUR if len(closes) else None
    rows = []
    for rec in records:
        price = float(rec["origin_price"])
        for h in rec["horizons"]:
            target = utc_timestamp(h["target_time"])
            q = None if h["log_return_quantiles"] is None else np.asarray(h["log_return_quantiles"], dtype=float)
            row: dict[str, Any] = dict.fromkeys(OUTCOME_COLUMNS, np.nan)
            row.update(
                issued_at=utc_timestamp(rec["issued_at"]),
                origin=utc_timestamp(rec["origin"]),
                days=int(h["days"]),
                target_time=target,
                origin_price=price,
                prob_up=np.nan if h.get("prob_up") is None else float(h["prob_up"]),
            )
            if q is None:
                row["status"] = "no forecast"
                rows.append(row)
                continue
            prices = price * np.exp(q)
            row["median"] = prices[_I[0.5]]
            for cov, (lo, hi) in _INTERVALS.items():
                row[f"lo_{cov}"], row[f"hi_{cov}"] = prices[_I[lo]], prices[_I[hi]]
            stamp = target - _HOUR
            if stamp in closes.index:
                row["status"] = "matured"
                realized = float(closes.loc[stamp])
                y = math.log(realized / price)
                row.update(realized=realized, log_return=y, pinball=float(pinball_loss(q, y, _LEVELS).mean()))
                for cov, (lo, hi) in _INTERVALS.items():
                    row[f"inside_{cov}"] = float(q[_I[lo]] <= y <= q[_I[hi]])
                row["hit"] = _hit(row["prob_up"], y)
            elif newest_close is not None and target <= newest_close:
                row["status"] = "missing"
            else:
                row["status"] = "pending"
            rows.append(row)
    frame = pd.DataFrame(rows, columns=list(OUTCOME_COLUMNS))
    frame["days"] = frame["days"].astype(np.int64)
    return frame


def _hit(prob_up: float, y: float) -> float:
    if y == 0.0 or math.isnan(prob_up):
        return math.nan
    if abs(prob_up - 0.5) <= 1e-9:
        return 0.5
    return float((prob_up > 0.5) == (y > 0.0))


def summarize(outcomes: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> pd.DataFrame:
    """Per horizon: how many forecasts were issued, matured, pending or missing, and the record
    of the matured ones (interval hit rates, mean pinball loss, direction hits, and the share of
    matured forecasts after which the price rose, i.e. the hit rate of always saying "up").

    Rates are NaN with nothing matured.  Index: horizon in days; columns :data:`SUMMARY_COLUMNS`.
    """
    out = []
    for h in horizons:
        rows = outcomes[(outcomes["days"] == h) & (outcomes["status"] != "no forecast")]
        done = rows[rows["status"] == "matured"]
        direction = done[done["hit"].notna()]
        out.append(
            {
                "issued": len(rows),
                "matured": len(done),
                "pending": int((rows["status"] == "pending").sum()),
                "missing": int((rows["status"] == "missing").sum()),
                **{f"coverage_{c}": _mean(done[f"inside_{c}"]) for c in _INTERVALS},
                "pinball": _mean(done["pinball"]),
                "n_direction": len(direction),
                "hit_rate": _mean(direction["hit"]),
                "always_up_rate": _mean((direction["log_return"] > 0).astype(float)),
            }
        )
    frame = pd.DataFrame(out, index=pd.Index(list(horizons), name="days"), columns=list(SUMMARY_COLUMNS))
    for col in ("issued", "matured", "pending", "missing", "n_direction"):
        frame[col] = frame[col].astype(np.int64)
    return frame


def _mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else math.nan
