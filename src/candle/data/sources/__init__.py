"""One module per upstream API.  Each exposes ``fetch_*`` functions that take a
:class:`~candle.data.spec.FetchRequest` and return a :class:`~candle.data.spec.Fetched`;
:mod:`candle.data.catalog` wires them to the raw tables."""
