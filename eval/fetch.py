"""Polite HTTP for the eval scripts: one request at a time, at most about 3
per second, with the eval's user agent, so the production site and search
service never see a burst from us.

Page Markdown (`<path>index.md`) and the page index are cached under
`data/`, which stays out of git, so scripts can be rerun without
fetching the site again.
"""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "page-search-eval"
SITE = "https://qdrant.tech"
MIN_INTERVAL_S = 0.34
DATA = Path(__file__).parent / "data"
PAGE_CACHE = DATA / "pages"

requests_sent = 0
_last_request = 0.0


def get(url: str, params: dict | None = None) -> bytes:
    global requests_sent, _last_request
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    wait = _last_request + MIN_INTERVAL_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    requests_sent += 1
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def manifest() -> list[dict]:
    """The pages of the site's page index, fetched once."""
    path = DATA / "docs-manifest.json"
    if not path.exists():
        path.write_bytes(get(f"{SITE}/docs-manifest.json"))
    return json.loads(path.read_text())["pages"]


def page_markdown(path: str) -> str:
    """The page's Markdown, or "" if the site doesn't serve it."""
    cached = PAGE_CACHE / (path.strip("/") or "index") / "index.md"
    if not cached.exists():
        try:
            text = get(f"{SITE}{path}index.md").decode()
        except Exception as e:  # noqa: BLE001 - a missing page is recorded as empty
            print(f"failed {path}: {e!r}")
            text = ""
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text)
    return cached.read_text()
