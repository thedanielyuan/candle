"""``btc_1h``, the one required table: Binance spot klines, with a Bitstamp fallback.

A FULL fetch tries Binance first and, if Binance is unreachable (for example a geo-block),
builds the whole table from Bitstamp hourly bars instead.  An incremental update always
extends the table from the exchange recorded in its metadata and fails loudly if that
exchange is unreachable: two exchanges are never spliced into one table.
"""

from __future__ import annotations

import logging

from ..errors import SourceError
from ..spec import FetchRequest, Fetched
from . import binance, bitstamp

log = logging.getLogger("candle.data")

BINANCE = "binance"
BITSTAMP = "bitstamp"


def fetch_btc_1h(req: FetchRequest) -> Fetched:
    if req.full:
        try:
            return Fetched(binance.fetch_spot_klines(req.http, binance.SPOT_START, req.now), BINANCE)
        except SourceError as exc:
            log.warning("btc_1h: Binance unreachable on a full fetch (%s); building the table from Bitstamp", exc)
            try:
                frame = bitstamp.fetch_hourly_as_btc_1h(req.http, binance.SPOT_START, req.now)
            except SourceError as fallback_exc:
                raise SourceError(
                    "btc_1h", f"Binance and the Bitstamp fallback both failed: {exc} | {fallback_exc}"
                ) from fallback_exc
            return Fetched(frame, BITSTAMP, warnings=[f"Binance unreachable, table built from Bitstamp: {exc}"])

    if req.source == BINANCE:
        return Fetched(binance.fetch_spot_klines(req.http, req.start, req.now), BINANCE)
    if req.source == BITSTAMP:
        return Fetched(bitstamp.fetch_hourly_as_btc_1h(req.http, req.start, req.now), BITSTAMP)
    raise SourceError(
        "btc_1h",
        f"the cached table's source is {req.source!r} (expected {BINANCE!r} or {BITSTAMP!r}); "
        "run update(full=True) to rebuild it",
    )
