"""Check the generated Candle dashboard before packaging the GitHub Pages artifact."""

import argparse
import json
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

TABS = {"price", "market", "news", "track-record"}
PRIVATE = re.compile(
    r"file://|(?<![\w/])/(?:Users|home|root|tmp|private/var|var/folders)/|[a-z]:\\+Users\\+"
    r"|https?://(?:localhost|127\.0\.0\.1|[^/\s]+@)"
    r"|\b(?:gh[pousr]_|github_pat_|sk-)[\w-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\bBearer\s+[\w.-]{16,}|\b(?:api[_-]?key|password|access_token|client_secret)['\"]?\s*[:=]\s*['\"]?[\w-]{8,}",
    re.IGNORECASE,
)


class Dashboard(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tabs = set()
        self.sections = set()
        self.scripts = {}
        self.in_nav = False
        self.script = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"iframe", "link", "object", "embed", "base"} or {"src", "srcset"} & attrs.keys():
            raise ValueError("unexpected external asset")
        if tag == "nav":
            self.in_nav = True
        if tag == "a":
            href = attrs.get("href") or ""
            if not href.startswith(("#", "https://")):
                raise ValueError("unexpected dashboard link")
            if self.in_nav:
                self.tabs.add(href.removeprefix("#"))
        if tag == "section":
            self.sections.add(attrs.get("id"))
        if tag == "script":
            key = attrs.get("id") if attrs else "js"
            if attrs and (attrs.get("type") != "application/json" or key == "js"):
                raise ValueError("unexpected script type")
            if not key or key in self.scripts:
                raise ValueError("unexpected or duplicate script")
            self.script = key
            self.scripts[key] = ""

    def handle_data(self, data):
        if self.script:
            self.scripts[self.script] += data

    def handle_endtag(self, tag):
        if tag == "nav":
            self.in_nav = False
        if tag == "script":
            self.script = None


def validate(path: Path, *, now: datetime | None = None) -> str:
    if (path.name != "index.html" or path.is_symlink() or not path.is_file()
            or path.parent.is_symlink() or list(path.parent.iterdir()) != [path]):
        raise ValueError("publish only a single regular index.html in its own directory")
    html = path.read_text(encoding="utf-8")
    if PRIVATE.search(html):
        raise ValueError("possible private path or credential")
    page = Dashboard()
    page.feed(html)
    page.close()
    if ("<title>Bitcoin price and forecast · candle</title>" not in html
            or page.tabs != TABS or not TABS <= page.sections or not html.rstrip().endswith("</html>")):
        raise ValueError("expected the complete Candle dashboard")
    if set(page.scripts) != {"projection", "price-series", "site-config", "js"} or not page.scripts["js"].strip():
        raise ValueError("expected dashboard data and inline JavaScript")
    data = {key: json.loads(raw) for key, raw in page.scripts.items() if key != "js"}
    if (not isinstance(data["projection"], list) or not isinstance(data["price-series"], dict)
            or not isinstance(data["site-config"], dict) or not all(data.values())):
        raise ValueError("invalid dashboard data")
    current = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:00:00Z")
    if data["site-config"].get("origin") != current:
        raise ValueError(f"forecast origin must be the current UTC hour ({current})")
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    try:
        print("Validated Candle forecast for", validate(parser.parse_args().page))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
