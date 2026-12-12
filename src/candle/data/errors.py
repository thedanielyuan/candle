"""Exceptions raised by :mod:`candle.data`."""

from __future__ import annotations


class SourceError(RuntimeError):
    """A data source could not deliver what was asked of it.

    Carries the source name, the URL requested (with query string), the HTTP status if a
    response arrived, and a short snippet of the response body, so a failure in a log or an
    :class:`~candle.data.api.UpdateResult` says exactly what went wrong and where.
    """

    def __init__(
        self,
        source: str,
        message: str,
        *,
        url: str = "",
        status: int | None = None,
        snippet: str = "",
    ) -> None:
        self.source = source
        self.message = message
        self.url = url
        self.status = status
        self.snippet = snippet
        parts = [f"{source}: {message}"]
        if url:
            parts.append(f"[GET {url}" + (f" -> HTTP {status}]" if status is not None else "]"))
        if snippet:
            parts.append(f"body: {snippet!r}")
        super().__init__(" ".join(parts))


class DataMissing(LookupError):
    """A raw table has never been fetched (run ``candle.data.update()`` first)."""
