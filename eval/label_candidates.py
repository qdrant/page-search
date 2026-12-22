"""Gather candidate pages for labeling the real queries.

Labels made only from what the current search returns would reward the
current search, so candidates come from four sources:

- `search`: the service under test's `/api/search` (`--url`, never production)
  with the query's own filters
- `docs`: `/api/search` with `section=documentation` and no partition, for
  documentation queries searched with a partition, to find pages the
  partition filter hides
- `md`: the agents' section search, `/md/<section>?q=`. Its Markdown doesn't
  name the page of each section, so its headings are mapped back to the pages
  that have them (headings on more than two pages are skipped)
- `local`: BM25 over manifest titles, descriptions, and headings, no service

Writes one line per query: the query's fields plus `candidates`, one per
page: `{"path", "title", "description", "sources", "search_rank", "passage"}`.

A person then judges the candidates and writes
`{query: {"relevant": [paths], "uncertain": bool, "note": str}}` to a JSON
file. `apply` checks every path against the page index, adds `in_scope`
(false when no relevant page passes the query's own section and partition
filters, so the search can't return it), and writes the labeled set and a
review table of the uncertain queries.

    uv run label_candidates.py --url http://localhost:8005 data/real.jsonl data/real.candidates.jsonl
    uv run label_candidates.py apply data/real.candidates.jsonl \
        data/real.judgments.json data/real.labeled.jsonl data/real.review.md
"""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fetch
from build_generated import headings, normalize
from fetch import get, manifest, page_markdown

SERVICE = ""  # set from --url; the eval never queries production
LOCAL_TOP = 5


def page_key(url: str) -> str:
    return "/" + url.split("#")[0].split("?")[0].strip("/") + "/"


def api_search(query: str, section: str, partition: str) -> list[tuple[str, str]]:
    """`(page, passage)` of each hit, in order."""
    params = {"q": query}
    if section:
        params["section"] = section
    if partition:
        params["partition"] = partition
    body = json.loads(get(f"{SERVICE}/api/search", params))
    hits = []
    for item in body.get("result", []):
        payload = item.get("payload", {})
        passage = item.get("highlight") or payload.get("text") or ""
        hits.append((page_key(payload.get("url", "")), re.sub(r"<[^>]+>", "", str(passage))[:200]))
    return hits


def md_search(query: str, section: str, pages_by_heading: dict) -> list[tuple[str, str]]:
    """Pages whose headings appear in the `/md` search result."""
    try:
        text = get(f"{SERVICE}/md/{section}", {"q": query}).decode()
    except Exception as e:  # noqa: BLE001 - one source of several
        print(f"md failed for {query!r}: {e!r}")
        return []
    found = []
    for heading in headings(text) + re.findall(r"^#{4,6}\s+(.+)$", text, re.MULTILINE):
        paths = [p for p in pages_by_heading.get(normalize(heading), ()) if p.startswith(f"/{section}/")]
        if 1 <= len(paths) <= 2:
            found += [(p, heading) for p in paths]
    return found


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))


class Bm25:
    def __init__(self, docs: dict[str, list[str]], k1: float = 1.2, b: float = 0.75):
        self.docs = {path: Counter(words) for path, words in docs.items()}
        self.lengths = {path: len(words) for path, words in docs.items()}
        self.average = sum(self.lengths.values()) / len(docs)
        df = Counter(word for words in self.docs.values() for word in words)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def top(self, query: str, n: int) -> list[str]:
        scores = defaultdict(float)
        for word in set(tokens(query)):
            for path, counts in self.docs.items():
                tf = counts.get(word, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[path] / self.average)
                    scores[path] += self.idf[word] * tf * (self.k1 + 1) / (tf + norm)
        return [p for p, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:n]]


def main(in_path: str, out_path: str) -> None:
    pages = {p["path"]: p for p in manifest()}
    page_headings = {
        path: headings(page_markdown(path))
        for path in pages
        if path.strip("/").split("/")[0] in ("documentation", "blog", "articles", "course")
    }
    pages_by_heading = defaultdict(set)
    for path, items in page_headings.items():
        for heading in items:
            pages_by_heading[normalize(heading)].add(path)
    # Titles count twice: they say what the page is about.
    bm25 = Bm25(
        {
            path: tokens(
                f"{p['title']} {p['title']} {p.get('description', '')} " + " ".join(page_headings.get(path, []))
            )
            for path, p in pages.items()
        }
    )

    queries = [json.loads(line) for line in Path(in_path).read_text().splitlines() if line.strip()]
    with open(out_path, "w") as out:
        for i, query in enumerate(queries, 1):
            q, section, partition = query["query"], query["section"], query["partition"]
            found = defaultdict(lambda: {"sources": [], "search_rank": None, "passage": ""})

            def add(path: str, source: str, passage: str = "") -> None:
                entry = found[path]  # noqa: B023 - called within the same iteration
                if source not in entry["sources"]:
                    entry["sources"].append(source)
                if passage and not entry["passage"]:
                    entry["passage"] = passage

            ranked = []
            for path, passage in api_search(q, section, partition):
                if path not in ranked:
                    ranked.append(path)
                add(path, "search", passage)
                found[path]["search_rank"] = found[path]["search_rank"] or len(ranked)
            if section == "documentation" and partition:
                for path, passage in api_search(q, "documentation", ""):
                    add(path, "docs", passage)
            md_section = section.split(",")[0].split("/")[0] or "documentation"
            for path, heading in md_search(q, md_section, pages_by_heading):
                add(path, "md", heading)
            for path in bm25.top(q, LOCAL_TOP):
                add(path, "local")

            candidates = []
            for path, entry in found.items():
                page = pages.get(path, {})
                candidates.append(
                    {
                        "path": path,
                        "title": page.get("title", "(not in manifest)"),
                        "description": page.get("description", ""),
                        **entry,
                    }
                )
            out.write(json.dumps({**query, "candidates": candidates}) + "\n")
            if i % 25 == 0:
                print(f"{i}/{len(queries)} queries, {fetch.requests_sent} requests")
    print(f"{fetch.requests_sent} requests sent")


def in_scope(path: str, page: dict, section: str, partition: str) -> bool:
    """Whether the frontend's filters let this page through."""
    sections = [f"/{s.strip('/')}/" for s in section.split(",") if s.strip()]
    partitions = [p for p in partition.split(",") if p]
    return (not sections or any(path.startswith(s) for s in sections)) and (
        not partitions or page.get("partition") in partitions
    )


def review_row(record: dict, candidates: list[dict]) -> str:
    chosen = ", ".join(f"`{p}`" for p in record["relevant"]) or "(none)"
    alternatives = [c for c in candidates if c["path"] not in record["relevant"]]
    alternatives.sort(key=lambda c: (c["search_rank"] or 99, -len(c["sources"])))
    others = ", ".join(f"`{c['path']}`" for c in alternatives[:3])
    filters = record["section"][:30] + ("…" if len(record["section"]) > 30 else "")
    if record["partition"]:
        filters += f" / {record['partition']}"
    return f"| {record['query']} | {filters} | {chosen} | {record['note']} | {others} |"


def apply(candidates_path: str, judgments_path: str, out_path: str, review_path: str) -> None:
    pages = {p["path"]: p for p in manifest()}
    judgments = json.loads(Path(judgments_path).read_text())
    records, rows, unanswered = [], [], []
    for line in Path(candidates_path).read_text().splitlines():
        if not line.strip():
            continue
        query = json.loads(line)
        candidates = query.pop("candidates")
        judgment = judgments[query["query"]]
        unknown = [p for p in judgment["relevant"] if p not in pages]
        if unknown:
            raise SystemExit(f"{query['query']!r}: not in the page index: {unknown}")
        judged = sorted({c["path"] for c in candidates} | set(judgment["relevant"]))
        record = {
            **query,
            **judgment,
            "judged": judged,
            "set": "real",
            "in_scope": not judgment["relevant"]
            or any(in_scope(p, pages[p], query["section"], query["partition"]) for p in judgment["relevant"]),
        }
        records.append(record)
        if record["uncertain"]:
            if not record["relevant"]:
                unanswered.append(f"{record['query']} ({record['note']})")
            else:
                rows.append(review_row(record, candidates))

    with open(out_path, "w") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
    with open(review_path, "w") as out:
        out.write(
            f"# Uncertain labels ({len(rows)} of {len(records)} queries)\n\n"
            "Check the chosen pages; edit the judgments file and rerun `apply`.\n\n"
            "| Query | Filters | Chosen | Note | Top alternatives |\n|---|---|---|---|---|\n"
        )
        out.write("\n".join(rows) + "\n")
        if unanswered:
            out.write(f"\nAlso uncertain, with no relevant page: {'; '.join(unanswered)}\n")
    out_of_scope = sum(not r["in_scope"] for r in records)
    print(
        f"{len(records)} labeled, {sum(r['uncertain'] for r in records)} uncertain, "
        f"{sum(not r['relevant'] for r in records)} with no relevant page, "
        f"{out_of_scope} with relevant pages all outside the filters"
    )


if __name__ == "__main__":
    if sys.argv[1] == "apply":
        apply(*sys.argv[2:6])
    elif sys.argv[1] == "--url" and len(sys.argv) == 5:
        if "search.qdrant.tech" in sys.argv[2]:
            raise SystemExit("the eval doesn't run against production; start a local service")
        SERVICE = sys.argv[2].rstrip("/")
        main(sys.argv[3], sys.argv[4])
    else:
        raise SystemExit("usage: label_candidates.py --url URL QUERIES OUT | apply CANDIDATES JUDGMENTS OUT REVIEW")
