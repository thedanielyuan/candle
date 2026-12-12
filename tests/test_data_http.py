"""The shared HTTP helper: retries, backoff, Retry-After, pacing and error messages."""

from __future__ import annotations

import httpx
import pytest

from candle.data.errors import SourceError
from candle.data.http import Http

from .helpers_data import FakeClock, Router, connect_error, make_http

URL = "https://api.example.test/v1/thing"


def sequence(*responses):
    """A handler that returns (or raises) the given items in order."""
    items = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = items.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(request)
        return item

    return handler


def test_get_json_sends_user_agent_and_params():
    router = Router().add("api.example.test", "/v1/thing", {"ok": 1})
    with make_http(router) as http:
        assert http.get_json(URL, source="demo", params={"a": 1}) == {"ok": 1}
    req = router.requests[0]
    assert req.headers["user-agent"] == "candle/0.1"
    assert req.url.params["a"] == "1"


def test_custom_user_agent_per_request():
    router = Router().add("api.example.test", "/v1/thing", {"ok": 1})
    with make_http(router) as http:
        http.get_json(URL, source="demo", headers={"User-Agent": "Mozilla/5.0"})
    assert router.requests[0].headers["user-agent"] == "Mozilla/5.0"


def test_retries_5xx_with_exponential_backoff_then_succeeds():
    clock = FakeClock()
    router = Router().add(
        "api.example.test",
        "/v1/thing",
        sequence(httpx.Response(502), httpx.Response(503), httpx.Response(200, json=[1])),
    )
    with make_http(router, clock, min_interval=0.0) as http:
        assert http.get_json(URL, source="demo") == [1]
    assert router.count("api.example.test") == 3
    backoffs = clock.sleeps
    assert len(backoffs) == 2
    # exponential with jitter: attempt 1 waits in [1, 1.5), attempt 2 in [2, 3)
    assert 1.0 <= backoffs[0] < 1.5
    assert 2.0 <= backoffs[1] < 3.0


def test_retries_timeouts_and_connection_errors():
    clock = FakeClock()
    router = Router().add(
        "api.example.test",
        "/v1/thing",
        sequence(
            httpx.ReadTimeout("slow"),
            connect_error,
            httpx.Response(200, json={"x": 2}),
        ),
    )
    with make_http(router, clock, min_interval=0.0) as http:
        assert http.get_json(URL, source="demo") == {"x": 2}
    assert router.count("api.example.test") == 3


def test_honours_retry_after_seconds_on_429():
    clock = FakeClock()
    router = Router().add(
        "api.example.test",
        "/v1/thing",
        sequence(httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json=[])),
    )
    with make_http(router, clock, min_interval=0.0) as http:
        http.get_json(URL, source="demo")
    assert clock.sleeps == [7.0]


def test_retry_after_too_long_gives_up_immediately():
    clock = FakeClock()
    router = Router().add(
        "api.example.test", "/v1/thing", lambda r: httpx.Response(429, headers={"Retry-After": "3600"})
    )
    with make_http(router, clock, min_interval=0.0) as http:
        with pytest.raises(SourceError, match="Retry-After"):
            http.get_json(URL, source="demo")
    assert router.count("api.example.test") == 1


def test_gives_up_after_max_attempts_with_informative_error():
    clock = FakeClock()
    router = Router().add(
        "api.example.test", "/v1/thing", lambda r: httpx.Response(500, text="internal trouble " * 50)
    )
    with make_http(router, clock, min_interval=0.0) as http:
        with pytest.raises(SourceError) as info:
            http.get_json(URL, source="demo", params={"q": "z"})
    err = info.value
    assert router.count("api.example.test") == 5
    assert len(clock.sleeps) == 4
    assert err.source == "demo"
    assert err.status == 500
    assert "api.example.test/v1/thing?q=z" in err.url
    message = str(err)
    assert "demo" in message and "HTTP 500" in message and "internal trouble" in message
    assert len(err.snippet) <= 200


def test_connection_failure_error_names_source_and_url():
    router = Router().add("api.example.test", "/v1/thing", connect_error)
    with make_http(router, min_interval=0.0) as http:
        with pytest.raises(SourceError) as info:
            http.get_json(URL, source="demo")
    assert info.value.status is None
    assert "ConnectError" in str(info.value) and "api.example.test" in str(info.value)
    assert router.count("api.example.test") == 5


def test_client_errors_are_not_retried():
    router = Router().add(
        "api.example.test", "/v1/thing", lambda r: httpx.Response(451, text="restricted location")
    )
    with make_http(router, min_interval=0.0) as http:
        with pytest.raises(SourceError, match="HTTP 451.*restricted location"):
            http.get_json(URL, source="demo")
    assert router.count("api.example.test") == 1


def test_allowed_status_is_returned_not_raised():
    router = Router().add("api.example.test", "/v1/thing", lambda r: httpx.Response(404, json={"detail": "no"}))
    with make_http(router, min_interval=0.0) as http:
        response = http.get(URL, source="demo", allow_status=(404,))
    assert response.status_code == 404


def test_invalid_json_raises_source_error():
    router = Router().add("api.example.test", "/v1/thing", lambda r: httpx.Response(200, text="<html>oops"))
    with make_http(router, min_interval=0.0) as http:
        with pytest.raises(SourceError, match="invalid JSON.*<html>oops"):
            http.get_json(URL, source="demo")


def test_polite_pacing_per_host():
    clock = FakeClock()
    router = Router().add("api.example.test", "/v1/thing", {"ok": 1}).add("other.example.test", "/x", {"ok": 2})
    with make_http(router, clock, min_interval=0.5) as http:
        http.get_json(URL, source="demo")
        http.get_json(URL, source="demo")
        http.get_json("https://other.example.test/x", source="demo")
    # the second request to the same host waits; the first request to another host does not
    assert clock.sleeps == [0.5]


def test_host_specific_interval_overrides_default():
    clock = FakeClock()
    router = Router().add("api.example.test", "/v1/thing", {"ok": 1})
    with make_http(router, clock, min_interval=0.1, host_intervals={"api.example.test": 2.0}) as http:
        http.get_json(URL, source="demo")
        http.get_json(URL, source="demo")
    assert clock.sleeps == [2.0]


def test_default_timeouts():
    http = Http()
    try:
        timeout = http.timeout
        assert timeout.connect == 10.0 and timeout.read == 30.0
    finally:
        http.close()
