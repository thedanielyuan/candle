"""Render report data into one self-contained HTML document."""

from __future__ import annotations

import base64
import logging
from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
from importlib import resources
from pathlib import Path

import jinja2
from markupsafe import Markup

from . import fmt

from .outlook import hourly_view
from .schema import normalize
from .site import build_site_view
from .view import build_view

log = logging.getLogger("candle.report")

#: Templates live in this package's ``templates`` folder.
_TEMPLATE_PACKAGE = "candle.report"
_TEMPLATE_DIR = "templates"


def _load_template(name: str) -> str | None:
    """Template source read with importlib.resources, so it works from an installed package."""
    path = resources.files(_TEMPLATE_PACKAGE).joinpath(_TEMPLATE_DIR, *name.split("/"))
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=4)
def _inline_asset(name: str) -> str:
    """Keep dashboard artwork and type local, including in an installed wheel."""
    data = resources.files(_TEMPLATE_PACKAGE).joinpath(_TEMPLATE_DIR, "assets", name).read_bytes()
    return base64.b64encode(data).decode("ascii")


@lru_cache(maxsize=1)
def _environment() -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.FunctionLoader(_load_template),
        autoescape=True,
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


@lru_cache(maxsize=12)
def _assets(css: str = "report.css", js: tuple[str, ...] = ("report.js",)) -> dict[str, Markup]:
    """A stylesheet and scripts, inlined verbatim (never parsed as templates)."""
    texts = []
    for name in (css, *js):
        text = _load_template(name)
        if text is None:
            raise FileNotFoundError(f"report asset {name} is missing from {_TEMPLATE_PACKAGE}/{_TEMPLATE_DIR}")
        texts.append(text.strip())
    return {"css": Markup(texts[0]), "js": Markup("\n".join(texts[1:]))}


def render_report(data: Mapping) -> str:
    """The complete HTML document for ``data`` (see :mod:`candle.report.schema`).

    Validates first and raises :class:`~candle.report.schema.ReportDataError` naming the
    offending field.  The same input always gives byte-identical output.
    """
    view = build_view(normalize(data))
    html = _environment().get_template("report.html.j2").render(**view, **_assets())
    log.debug("rendered report: %d bytes", len(html.encode("utf-8")))
    return html


def write_report(data: Mapping, path: str | Path) -> Path:
    """Render ``data`` and write it to ``path`` as UTF-8, creating parent folders."""
    html = render_report(data)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    log.info("wrote report to %s (%d bytes)", out, len(html.encode("utf-8")))
    return out


def record():
    """Only reproductions of historical runs need the contest file."""
    from ..lab.live import record as historical_record
    return historical_record()


def render_site(data: Mapping, *, live: Mapping | None = None, news: Mapping | None = None) -> str:
    """The public page for ``data``: the price, where it is likely to be, and the track record.

    One self-contained file, like the report; it validates the same way and the same input always
    gives byte-identical output. The browser requests spot prices from the public streams
    and fallback snapshot feeds in :mod:`candle.report.site`.
    """
    normalized = normalize(data)
    view = build_site_view(normalized)
    assets = _assets("site.css", ("report.js", "site.js"))
    market = live.get("market") if live else None
    intraday = live.get("intraday") if live else None
    direction = live.get("direction") if live else None
    shadow = live.get("shadow") if live else None
    outlook = live.get("outlook") if live else None
    tide = live if live and live.get("model") == "tide_v1" else None
    if tide and tide["market_outlook"]["origin"] != view["config"]["origin"]:
        raise ValueError("Tide must use the same closing time for Bitcoin and the basket")
    intelligence = live.get("intelligence") if live else None
    signals = intelligence["signals"] if intelligence else {}
    sentiment = signals.get("news_sentiment", {})
    tones = {r["url"]: r["label"] for r in sentiment.get("stories", [])} if sentiment.get("status") == "ok" else {}
    if market:
        for snapshot, key in ((market, "as_of"), (intraday, "origin"), (direction, "origin"), (outlook, "origin")):
            if snapshot and snapshot[key] != view["config"]["origin"]:
                raise ValueError("Dashboard and forecast must use the same closing time")
        view["tabs"] = (("price", "Forecast"), ("market", "Market"), ("news", "News"), ("track-record", "Track record"))
        assets = assets.copy()
        view["geist"] = _inline_asset("geist-latin.woff2")
        view["lunar"] = _inline_asset("lunar.webp")
        view["earth"] = _inline_asset("earth.webp")
        view["still_frame"] = _inline_asset("totality.webp")
        view["hourly"] = hourly_view(market, outlook or direction, outlook or intraday, normalized["generated_at"])
        styles = ["intelligence"] if intelligence else []
        styles.extend(("dashboard", "plot", "alerts", "horizon", "quote", "terrain", "watch", "secondary"))
        for name in styles:
            scripts = () if name in {"intelligence", "plot", "watch", "secondary"} else (name + ".js",)
            extra = _assets(name + ".css", scripts)
            for key in assets:
                assets[key] += "\n" + extra[key]
        if tide:
            assets["css"] += "\n" + _assets("tide.css", ())["css"]
        for layer in ("sky", "limb", "corona", "diamond", "eclipse"):
            source = _load_template(layer + ".js")
            if source is None:
                raise FileNotFoundError(f"Missing eclipse layer {layer}")
            assets["js"] += "\n" + Markup(source.strip())
    html = _environment().get_template("site.html.j2").render(
        **view, **assets, market=market, intraday=intraday, direction=direction, shadow=shadow, news=news, fmt=fmt,
        outlook=outlook, tide=tide, contest=record() if outlook and not tide else None,
        intelligence=intelligence, signals=signals, tones=tones,
        signal_scores=live.get("intelligence_evaluation") if live else None,
        utc=datetime.fromisoformat, generated_at=normalized["generated_at"]
    )
    log.debug("rendered public page: %d bytes", len(html.encode("utf-8")))
    return html


def write_site(data: Mapping, path: str | Path) -> Path:
    """Render the public page for ``data`` and write it to ``path`` as UTF-8, creating parent folders."""
    html = render_site(data)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    log.info("wrote public page to %s (%d bytes)", out, len(html.encode("utf-8")))
    return out
