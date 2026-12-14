"""A self-contained, printable snapshot of Tide and its evidence."""
from __future__ import annotations

from datetime import datetime

from markupsafe import Markup

from . import fmt
from .render import _environment, _load_template


def render_tide(live: dict, *, generated_at: datetime | None = None) -> str:
    return _environment().get_template("tide_report.html.j2").render(
        tide=live, utc=datetime.fromisoformat, generated_at=generated_at or datetime.fromisoformat(live["issued_at"]),
        fmt=fmt, css=Markup(_load_template("tide.css")),
    )
