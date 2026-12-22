"""The systems under test. A searcher takes a query and returns pages in rank order.

Two kinds:

- `http://host:port`: a running service's `/api/search`, such as the current Rust service
- `path/to/file.py:factory`: a Python function that returns a searcher, so a variant
  can query Qdrant directly without a service. Options from `--option key=value`
  are passed to the factory as keyword arguments (strings).
"""

import importlib.util
import json
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from metrics import page_key

USER_AGENT = "page-search-eval"


@dataclass
class Hits:
    pages: list[str]
    server_ms: float | None = None


Searcher = Callable[[dict], Hits]


def http_searcher(url: str) -> Searcher:
    """Sends the query with its `section` and `partition` filters to `<url>/api/search`."""

    def search(query: dict) -> Hits:
        params = {"q": query["query"]}
        params |= {k: query[k] for k in ("section", "partition") if query.get(k)}
        request = urllib.request.Request(
            f"{url.rstrip('/')}/api/search?{urllib.parse.urlencode(params)}",
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.load(response)
        pages = dedupe(page_key(item.get("payload", {}).get("url", "")) for item in body.get("result", []))
        server_s = body.get("time")
        return Hits(pages, server_s * 1000 if isinstance(server_s, int | float) else None)

    return search


def python_searcher(spec: str, options: dict[str, str]) -> Searcher:
    """Loads `factory` from `file.py:factory` and calls it with the options."""
    path, _, name = spec.rpartition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if module_spec is None or module_spec.loader is None:
        raise SystemExit(f"can't load {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name)(**options)


def load(spec: str, options: dict[str, str] | None = None) -> Searcher:
    if spec.startswith(("http://", "https://")):
        if "search.qdrant.tech" in spec:
            raise SystemExit("the eval doesn't run against production; start a local service")
        return http_searcher(spec)
    return python_searcher(spec, options or {})


def dedupe(pages) -> list[str]:
    """Pages in order of first appearance: several hits on one page take one place."""
    return list(dict.fromkeys(pages))
