"""Wikimedia: daily pageviews (human users, all access methods) of en.wikipedia "Bitcoin".

Wikimedia asks API clients for a descriptive User-Agent.  It answers 404 when a date range
holds no data yet, which for an incremental update simply means "nothing new".
"""

from __future__ import annotations

import logging

import pandas as pd

from ...core import utc_timestamp
from ..errors import SourceError
from ..http import decode_json
from ..spec import FetchRequest, Fetched, empty_frame, make_frame

log = logging.getLogger("candle.data")

URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/Bitcoin/daily/{start}/{end}"
HEADERS = {"User-Agent": "candle/0.1 (local research tool)"}
START = utc_timestamp("2015-07-01")
WIKI_COLUMNS: tuple[str, ...] = ("views",)
DAY = pd.Timedelta(days=1)


def fetch_wiki(req: FetchRequest) -> Fetched:
    start = START if req.start is None else max(req.start.floor("D"), START)
    end = req.now.floor("D") - DAY  # the newest day that has ended
    if end < start:
        return Fetched(empty_frame(WIKI_COLUMNS), "wikimedia")
    url = URL.format(start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d"))
    response = req.http.get(url, source="wikimedia", headers=HEADERS, allow_status=(404,))
    if response.status_code == 404:
        log.info("wikimedia: no pageview data between %s and %s yet", start.date(), end.date())
        return Fetched(empty_frame(WIKI_COLUMNS), "wikimedia")
    payload = decode_json(response, "wikimedia")
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise SourceError("wikimedia", f"unexpected payload (no items list): {str(payload)[:200]}", url=url)
    items = payload["items"]
    stamps = pd.to_datetime([i["timestamp"] for i in items], format="%Y%m%d%H", utc=True)
    frame = make_frame(stamps, {"views": [i.get("views") for i in items]}, WIKI_COLUMNS)
    return Fetched(frame, "wikimedia")
