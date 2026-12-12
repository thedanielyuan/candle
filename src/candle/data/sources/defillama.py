"""DefiLlama: total circulating USD-pegged stablecoin supply, daily (keyless).

The endpoint always returns the whole history; the newest element is a live snapshot of the
current UTC day and is dropped by validation until the day has ended.
"""

from __future__ import annotations

from ..errors import SourceError
from ..spec import FetchRequest, Fetched, make_frame

URL = "https://stablecoins.llama.fi/stablecoincharts/all"
STABLECOIN_COLUMNS: tuple[str, ...] = ("total_usd",)


def fetch_stablecoins(req: FetchRequest) -> Fetched:
    payload = req.http.get_json(URL, source="defillama")
    if not isinstance(payload, list):
        raise SourceError("defillama", f"unexpected payload of type {type(payload).__name__}: {str(payload)[:200]}")
    stamps = [int(r["date"]) for r in payload]
    values = [(r.get("totalCirculatingUSD") or {}).get("peggedUSD") for r in payload]
    return Fetched(make_frame(stamps, {"total_usd": values}, STABLECOIN_COLUMNS, unit="s"), "defillama")
