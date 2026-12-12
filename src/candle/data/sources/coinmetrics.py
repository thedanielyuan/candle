"""Coin Metrics Community API: daily BTC on-chain and market metrics (keyless).

The stamp is the UTC day a value describes.  The newest day's on-chain metrics are null
until published some hours after the day ends, and recent days can be revised; nulls are kept
as NaN and incremental updates re-fetch the last ~10 days.  Rate limit: 10 requests per 6 s
(the shared HTTP helper paces this host accordingly).
"""

from __future__ import annotations

from ...core import utc_timestamp
from ..errors import SourceError
from ..spec import FetchRequest, Fetched, make_frame

URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"

ONCHAIN_COLUMNS: tuple[str, ...] = (
    "AdrActCnt",
    "AdrBalCnt",
    "BlkCnt",
    "CapMVRVCur",
    "CapMrktCurUSD",
    "FeeTotNtv",
    "FlowInExNtv",
    "FlowInExUSD",
    "FlowOutExNtv",
    "FlowOutExUSD",
    "HashRate",
    "IssTotNtv",
    "IssTotUSD",
    "PriceUSD",
    "SplyCur",
    "SplyExNtv",
    "SplyExUSD",
    "TxCnt",
    "TxTfrCnt",
    "volume_reported_spot_usd_1d",
)

#: The genesis block's day; the API returns rows from the first day any metric has a value.
START = utc_timestamp("2009-01-03")
PAGE_SIZE = 10000
#: Safety stop for a pagination loop that never ends (the full history is one page).
MAX_PAGES = 100


def fetch_onchain(req: FetchRequest) -> Fetched:
    start = START if req.start is None else max(req.start, START)
    url: str | None = URL
    params: dict | None = {
        "assets": "btc",
        "metrics": ",".join(ONCHAIN_COLUMNS),
        "frequency": "1d",
        "page_size": PAGE_SIZE,
        "start_time": start.strftime("%Y-%m-%d"),
        # pages run forward in time (the API's default is newest-first)
        "paging_from": "start",
    }
    rows: list[dict] = []
    for _ in range(MAX_PAGES):
        payload = req.http.get_json(url, source="coinmetrics", params=params)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise SourceError("coinmetrics", f"unexpected payload (no data list): {str(payload)[:200]}")
        rows.extend(payload["data"])
        url = payload.get("next_page_url")
        if not url:
            break
        params = None  # next_page_url carries every parameter
    else:
        raise SourceError("coinmetrics", f"pagination did not finish within {MAX_PAGES} pages")
    stamps = [r["time"] for r in rows]
    data = {column: [r.get(column) for r in rows] for column in ONCHAIN_COLUMNS}
    return Fetched(make_frame(stamps, data, ONCHAIN_COLUMNS), "coinmetrics")
