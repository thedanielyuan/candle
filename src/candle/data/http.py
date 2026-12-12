"""The one HTTP helper every source uses.

Built on a single :class:`httpx.Client` with fixed timeouts (10 s connect, 30 s read).  Each
request is retried up to ``max_attempts`` times on timeouts, connection errors, HTTP 429 and
5xx, with exponential backoff plus jitter, honouring ``Retry-After``.  Requests to the same
host are spaced by a minimum interval so that paginated fetches stay polite.  Every failure
surfaces as a :class:`~candle.data.errors.SourceError` naming the source, URL and status.

An :class:`Http` may be shared by threads that fetch different sources concurrently.
"""

from __future__ import annotations

import email.utils
import logging
import random
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping

import httpx

from .errors import SourceError

log = logging.getLogger("candle.data")

#: Sent with every request unless a source needs something else.
USER_AGENT = "candle/0.1"

#: Polite minimum spacing (seconds) between request starts to one host.  Coin Metrics allows
#: 10 requests per 6 s; Yahoo's chart API is unofficial, so it gets the widest spacing.
HOST_INTERVALS: dict[str, float] = {
    "community-api.coinmetrics.io": 0.7,
    "query1.finance.yahoo.com": 1.0,
    "api.alternative.me": 0.5,
    "stablecoins.llama.fi": 0.5,
}

#: A server asking us to wait longer than this (seconds) is treated as a hard failure.
MAX_RETRY_AFTER = 60.0

_SNIPPET_CHARS = 200


class Http:
    """A retrying, paced JSON-over-HTTP client.

    ``transport``, ``sleep``, ``monotonic`` and ``rng`` exist so tests can run without a
    network or real waiting.
    """

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        max_attempts: int = 5,
        backoff_base: float = 1.0,
        backoff_cap: float = 30.0,
        min_interval: float = 0.25,
        host_intervals: Mapping[str, float] | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self._client = httpx.Client(
            transport=transport,
            timeout=self.timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        self.max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._min_interval = min_interval
        self._host_intervals = dict(HOST_INTERVALS if host_intervals is None else host_intervals)
        self._sleep = sleep
        self._monotonic = monotonic
        self._rng = rng or random.Random()
        self._locks: dict[str, threading.Lock] = {}
        self._last_start: dict[str, float] = {}
        self._registry_lock = threading.Lock()

    # ---- lifecycle ----------------------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Http":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- requests -----------------------------------------------------------------------

    def get_json(
        self,
        url: str,
        *,
        source: str,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """GET ``url`` and decode its JSON body; raises :class:`SourceError` on any failure."""
        response = self.get(url, source=source, params=params, headers=headers)
        return decode_json(response, source)

    def get(
        self,
        url: str,
        *,
        source: str,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        allow_status: Iterable[int] = (),
    ) -> httpx.Response:
        """GET with retries.  Returns 2xx responses and any status listed in ``allow_status``."""
        allowed = set(allow_status)
        request = self._client.build_request("GET", url, params=params, headers=headers)
        full_url = str(request.url)
        host = request.url.host
        for attempt in range(1, self.max_attempts + 1):
            last = attempt == self.max_attempts
            self._pace(host)
            try:
                response = self._client.send(request)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                if last:
                    raise SourceError(
                        source,
                        f"request failed after {attempt} attempts: {type(exc).__name__}: {exc}",
                        url=full_url,
                    ) from exc
                delay = self._backoff(attempt)
                log.info("%s: %s on %s (attempt %d); retrying in %.1fs", source, type(exc).__name__, full_url, attempt, delay)
                self._sleep(delay)
                continue
            except httpx.HTTPError as exc:
                raise SourceError(source, f"request failed: {type(exc).__name__}: {exc}", url=full_url) from exc

            status = response.status_code
            if status in allowed or 200 <= status < 300:
                return response
            if status == 429 or status >= 500:
                snippet = body_snippet(response)
                if last:
                    raise SourceError(
                        source, f"HTTP {status} after {attempt} attempts", url=full_url, status=status, snippet=snippet
                    )
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                if retry_after is not None and retry_after > MAX_RETRY_AFTER:
                    raise SourceError(
                        source,
                        f"HTTP {status} with Retry-After {retry_after:.0f}s (longer than {MAX_RETRY_AFTER:.0f}s); giving up",
                        url=full_url,
                        status=status,
                        snippet=snippet,
                    )
                delay = retry_after if retry_after is not None else self._backoff(attempt)
                log.info("%s: HTTP %d on %s (attempt %d); retrying in %.1fs", source, status, full_url, attempt, delay)
                self._sleep(delay)
                continue
            raise SourceError(source, f"HTTP {status}", url=full_url, status=status, snippet=body_snippet(response))
        raise AssertionError("unreachable")  # the loop always returns or raises

    # ---- internals ----------------------------------------------------------------------

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff with up to 50% random jitter: 1-1.5 s, 2-3 s, 4-6 s, ..."""
        base = min(self._backoff_cap, self._backoff_base * 2.0 ** (attempt - 1))
        return base * (1.0 + 0.5 * self._rng.random())

    def _pace(self, host: str) -> None:
        """Wait until at least the host's minimum interval has passed since its last request."""
        interval = self._host_intervals.get(host, self._min_interval)
        with self._registry_lock:
            lock = self._locks.setdefault(host, threading.Lock())
        with lock:
            previous = self._last_start.get(host)
            if previous is not None and interval > 0:
                wait = previous + interval - self._monotonic()
                if wait > 0:
                    self._sleep(wait)
            self._last_start[host] = self._monotonic()


def decode_json(response: httpx.Response, source: str) -> Any:
    """The JSON body of ``response``; raises :class:`SourceError` if it is not JSON."""
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(
            source,
            "invalid JSON in response",
            url=str(response.request.url),
            status=response.status_code,
            snippet=body_snippet(response),
        ) from exc


def body_snippet(response: httpx.Response) -> str:
    """The first characters of a response body, whitespace-collapsed, for error messages."""
    try:
        text = response.text
    except Exception:  # undecodable bodies still deserve an error message
        text = repr(response.content[:_SNIPPET_CHARS])
    return " ".join(text.split())[:_SNIPPET_CHARS]


def parse_retry_after(value: str | None) -> float | None:
    """Seconds to wait from a ``Retry-After`` header (delta-seconds or HTTP date), or None."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
