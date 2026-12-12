"""The HTML report: one self-contained page with the forecast and how far to trust it.

Public API::

    render_report(data)          -> str   complete HTML document
    write_report(data, path)     -> Path  render and write (UTF-8), creating parent folders
    render_site(data)            -> str   the public page: price, likely ranges, track record
    write_site(data, path)       -> Path  render the public page and write it, creating parent folders
    validate_report_data(data)   -> None  raises ReportDataError naming the bad field
    sample_report_data(seed=0)   -> dict  realistic fake input, for previews and tests

The input schema (every field, with units) is documented in :mod:`candle.report.schema`.
"""

from __future__ import annotations

from .render import render_report, render_site, write_report, write_site
from .sample import sample_report_data
from .schema import SCHEMA_VERSION, ReportData, ReportDataError, validate_report_data

__all__ = [
    "SCHEMA_VERSION",
    "ReportData",
    "ReportDataError",
    "render_report",
    "render_site",
    "sample_report_data",
    "validate_report_data",
    "write_report",
    "write_site",
]
