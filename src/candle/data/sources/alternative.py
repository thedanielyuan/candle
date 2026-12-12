"""alternative.me Crypto Fear & Greed index (0-100, daily, keyless).

The endpoint returns the newest ``limit`` records newest-first (``limit=0``: all of them).
The value stamped day D is published shortly after 00:00 UTC on D and does not change.
"""

from __future__ import annotations

import math

import pandas as pd

from ..errors import SourceError
from ..spec import FetchRequest, Fetched, make_frame

URL = "https://api.alternative.me/fng/"
FNG_COLUMNS: tuple[str, ...] = ("value",)
DAY = pd.Timedelta(days=1)


def fetch_fng(req: FetchRequest) -> Fetched:
    # limit=0 means "everything"; otherwise ask for every day since start plus a margin
    limit = 0 if req.start is None else max(1, math.ceil((req.now - req.start) / DAY) + 2)
    payload = req.http.get_json(URL, source="alternative.me", params={"limit": limit, "format": "json"})
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise SourceError("alternative.me", f"unexpected payload (no data list): {str(payload)[:200]}")
    error = (payload.get("metadata") or {}).get("error")
    if error:
        raise SourceError("alternative.me", f"API reported an error: {error}")
    rows = payload["data"]
    frame = make_frame([int(r["timestamp"]) for r in rows], {"value": [r.get("value") for r in rows]}, FNG_COLUMNS, unit="s")
    return Fetched(frame.sort_index(), "alternative.me")
