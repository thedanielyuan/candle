"""Test helpers for the data module: a routing mock transport and fake clocks.

Default data tests never touch the network.  :class:`Router` maps ``(host, path)`` to a
handler that receives the ``httpx.Request`` and returns an ``httpx.Response`` (or raises an
``httpx`` transport error), and records every request so tests can assert on pagination.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import httpx
import pandas as pd

from candle.config import Settings
from candle.core import utc_timestamp
from candle.data.http import Http

Handler = Callable[[httpx.Request], httpx.Response]


class FakeClock:
    """A monotonic clock and ``sleep`` that only advance when slept on, recording each sleep."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.t += max(0.0, float(seconds))


class Router:
    """Dispatch mocked HTTP requests by host and path; unknown routes fail loudly."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Handler] = {}
        self.requests: list[httpx.Request] = []
        self.hits: dict[tuple[str, str], int] = defaultdict(int)

    def add(self, host: str, path: str, handler: Handler | Any) -> "Router":
        """Register ``handler`` (a callable, or a JSON-able payload returned with HTTP 200)."""
        if not callable(handler):
            payload = handler
            handler = lambda request: httpx.Response(200, json=payload)  # noqa: E731
        self.routes[(host, path)] = handler
        return self

    def __call__(self, request: httpx.Request) -> httpx.Response:
        key = (request.url.host, request.url.path)
        self.requests.append(request)
        self.hits[key] += 1
        if key not in self.routes:
            raise AssertionError(f"unexpected request to {request.url}")
        return self.routes[key](request)

    def params(self, host: str, path: str) -> list[dict[str, str]]:
        """Query parameters of every request made to ``host`` + ``path``, in order."""
        return [
            dict(r.url.params)
            for r in self.requests
            if r.url.host == host and r.url.path == path
        ]

    def count(self, host: str, path: str | None = None) -> int:
        return sum(1 for r in self.requests if r.url.host == host and (path is None or r.url.path == path))


def make_http(router: Router, clock: FakeClock | None = None, **kwargs: Any) -> Http:
    """An :class:`Http` whose requests go to ``router`` and whose sleeps are instantaneous."""
    clock = clock or FakeClock()
    return Http(
        transport=httpx.MockTransport(router),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        **kwargs,
    )


def make_settings(tmp_path) -> Settings:
    return Settings(home=tmp_path)


def ts(value: Any) -> pd.Timestamp:
    return utc_timestamp(value)


def ms(value: Any) -> int:
    """Epoch milliseconds of a timestamp-like value."""
    return int(utc_timestamp(value).value // 1_000_000)


def secs(value: Any) -> int:
    """Epoch seconds of a timestamp-like value."""
    return int(utc_timestamp(value).value // 1_000_000_000)


def connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)
