"""Helpers for the report tests: a strict HTML well-formedness check and URL extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

#: Elements that never have an end tag in HTML.
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
#: Attributes that make the browser fetch something.
URL_ATTRS = {"src", "href", "xlink:href", "action", "formaction", "poster", "data", "srcset", "background", "ping"}


@dataclass
class Page:
    """What the tests need to know about a parsed document."""

    ids: list[str] = field(default_factory=list)
    url_attrs: list[tuple[str, str, str]] = field(default_factory=list)  # (tag, attribute, value)
    style_attrs: list[str] = field(default_factory=list)
    styles: list[str] = field(default_factory=list)
    scripts: list[tuple[dict, str]] = field(default_factory=list)  # (attributes, content)
    tags: list[str] = field(default_factory=list)
    text: str = ""


class _Checker(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.page = Page()
        self.stack: list[tuple[str, tuple[int, int]]] = []
        self._text: list[str] = []
        self._raw: str | None = None
        self._raw_attrs: dict = {}
        self._raw_buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        self._element(tag, attrs)
        if tag not in VOID:
            self.stack.append((tag, self.getpos()))
        if tag in ("script", "style"):
            self._raw, self._raw_attrs, self._raw_buf = tag, dict(attrs), []

    def handle_startendtag(self, tag, attrs):
        self._element(tag, attrs)

    def _element(self, tag, attrs):
        self.page.tags.append(tag)
        for name, value in attrs:
            value = value or ""
            if name == "id":
                self.page.ids.append(value)
            if name in URL_ATTRS:
                self.page.url_attrs.append((tag, name, value))
            if name == "style":
                self.page.style_attrs.append(value)

    def handle_endtag(self, tag):
        if tag in VOID:
            raise AssertionError(f"end tag for void element </{tag}> at {self.getpos()}")
        if not self.stack:
            raise AssertionError(f"unexpected </{tag}> at {self.getpos()} with nothing open")
        open_tag, pos = self.stack.pop()
        if open_tag != tag:
            raise AssertionError(f"</{tag}> at {self.getpos()} closes <{open_tag}> opened at {pos}")
        if tag == self._raw:
            content = "".join(self._raw_buf)
            if tag == "script":
                self.page.scripts.append((self._raw_attrs, content))
            else:
                self.page.styles.append(content)
            self._raw = None

    def handle_data(self, data):
        if self._raw:
            self._raw_buf.append(data)
        else:
            self._text.append(data)


def parse_html(html: str) -> Page:
    """Parse ``html`` strictly: every element closed, properly nested, no stray end tags.

    Raises ``AssertionError`` describing the first problem.
    """
    assert html.lstrip().lower().startswith("<!doctype html>"), "document must start with <!DOCTYPE html>"
    checker = _Checker()
    checker.feed(html)
    checker.close()
    if checker.stack:
        raise AssertionError(f"unclosed elements: {checker.stack[-5:]}")
    page = checker.page
    page.text = re.sub(r"\s+", " ", "".join(checker._text))
    duplicates = {i for i in page.ids if page.ids.count(i) > 1}
    assert not duplicates, f"duplicate ids: {sorted(duplicates)}"
    return page


#: Anything in a script that could reach the network.
NETWORK_JS = re.compile(r"\b(fetch|XMLHttpRequest|sendBeacon|WebSocket|EventSource|importScripts)\b|\bimport\s*\(|\.src\s*=")
#: A url() pointing anywhere except a fragment inside the document.
EXTERNAL_CSS_URL = re.compile(r"url\(\s*(?!['\"]?#)", re.I)


def external_references(html: str) -> list[str]:
    """Every way ``html`` could make a request outside itself (empty when self-contained)."""
    page = parse_html(html)
    found = [f"<{tag} {name}={value!r}>" for tag, name, value in page.url_attrs if not value.startswith("#")]
    found += [f"element <{t}>" for t in page.tags if t in ("link", "img", "iframe", "object", "embed", "audio", "video", "source", "base")]
    for css in page.styles + page.style_attrs:
        if EXTERNAL_CSS_URL.search(css) or "@import" in css:
            found.append(f"css: {css[:80]!r}")
    for attrs, js in page.scripts:
        if "src" in attrs:
            found.append(f"script src={attrs['src']!r}")
        if attrs.get("type") == "application/json":
            continue
        match = NETWORK_JS.search(js)
        if match:
            found.append(f"script uses {match.group(0)!r}")
    found += [f"absolute URL {m!r}" for m in re.findall(r"(?:https?|ftp|wss?)://[^\s\"'<>)]*", html, re.I)]
    return found
