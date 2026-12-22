"""Build the generated query set: short queries made from page titles and
headings, each labeled with the page it came from.

Real queries need a person to label them; these don't, so the set can be
large and rebuilt whenever the site changes. A title or heading only becomes
a query when it points at one page: its normalized text appears on no other
page, and it isn't a generic heading such as "Overview" or "Next steps".
Queries are cut to what someone would type in a search box: lowercase, 1-4
words, without "How to", "in Qdrant", or a subtitle after a colon.

Filters: `section` is the page's top-level section; `partition` is empty, so
the set measures ranking rather than the frontend's partition filter.

    uv run build_generated.py data/generated.jsonl
"""

import json
import random
import re
import sys
from collections import defaultdict

import fetch
from fetch import manifest, page_markdown

SECTIONS = ("documentation", "blog", "articles", "course")
# How many queries each section gets: about 60% documentation.
QUOTAS = {"documentation": 120, "blog": 30, "articles": 25, "course": 25}
TITLE_SHARE = 0.4
SEED = 13
MAX_WORDS = 4

GENERIC = {
    "overview",
    "introduction",
    "intro",
    "prerequisites",
    "prerequisite",
    "next steps",
    "next step",
    "setup",
    "set up",
    "installation",
    "install",
    "example",
    "examples",
    "conclusion",
    "conclusions",
    "summary",
    "usage",
    "configuration",
    "getting started",
    "faq",
    "faqs",
    "resources",
    "what's next",
    "whats next",
    "what is next",
    "requirements",
    "references",
    "reference",
    "learn more",
    "results",
    "background",
    "the problem",
    "the solution",
    "solution",
    "problem",
    "challenge",
    "challenges",
    "key takeaways",
    "takeaways",
    "final thoughts",
    "wrapping up",
    "recap",
    "about",
    "notes",
    "note",
    "limitations",
    "options",
    "parameters",
    "response",
    "request",
    "output",
    "step",
    "steps",
    "testing",
    "test",
    "demo",
    "code",
    "the code",
    "implementation",
    "architecture",
    "how it works",
    "why qdrant",
    "why qdrant?",
    "get started",
    "quickstart",
    "quick start",
    "further reading",
    "outcome",
    "outcomes",
    "impact",
    "the results",
    "what's new",
    "highlights",
    "tutorial",
    "documentation",
    "home",
    "contents",
    "table of contents",
    "agenda",
    "speakers",
    "transcript",
    "watch the video",
    "video",
    "join us",
    "community",
    "support",
    "contact",
    "license",
    "ingestion",
    "search",
    "query",
    "deployment",
    "evaluation",
    "data",
    "dataset",
    "the dataset",
    "setup qdrant",
    "running the app",
    "run the app",
    "next",
    "questions",
    "q&a",
    "recommendations",
    "benchmarks",
}
# A heading is only specific enough as a query if it has a word outside
# these, doesn't start vaguely, and has two words or more.
VAGUE_STARTS = (
    "more ",
    "about ",
    "why ",
    "what ",
    "how ",
    "using ",
    "apply ",
    "start ",
    "future ",
    "understanding ",
    "quick ",
    "our ",
    "your ",
    "this ",
    "a ",
    "the ",
    "when ",
    "where ",
)
GENERIC_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "for",
    "in",
    "on",
    "with",
    "from",
    "by",
    "at",
    "as",
    "is",
    "are",
    "be",
    "it",
    "its",
    "this",
    "that",
    "your",
    "our",
    "you",
    "we",
    "more",
    "about",
    "how",
    "what",
    "why",
    "when",
    "where",
    "which",
    "using",
    "use",
    "used",
    "apply",
    "start",
    "here",
    "run",
    "running",
    "install",
    "cloud",
    "setup",
    "set",
    "up",
    "results",
    "result",
    "summary",
    "rule",
    "thumb",
    "fields",
    "field",
    "documents",
    "document",
    "messages",
    "message",
    "examples",
    "example",
    "end",
    "new",
    "data",
    "code",
    "snippets",
    "text",
    "output",
    "input",
    "quotes",
    "direction",
    "future",
    "key",
    "steps",
    "step",
    "guide",
    "basic",
    "basics",
    "simple",
    "first",
    "last",
    "final",
    "next",
    "best",
    "practices",
    "tips",
    "approach",
    "problem",
    "solution",
    "benefits",
    "benefit",
    "adds",
    "sets",
    "apart",
    "part",
    "all",
    "list",
    "get",
    "add",
    "create",
    "work",
    "works",
    "verify",
    "update",
    "explore",
    "pipeline",
    "further",
    "case",
    "glance",
    "impact",
    "make",
    "building",
    "build",
    "app",
    "sample",
    "request",
    "practical",
    "considerations",
    "theoretical",
    "background",
    "experimental",
    "findings",
    "training",
    "production",
    "readiness",
    "performance",
    "analysis",
    "trade-offs",
    "decision",
    "framework",
    "metrics",
    "overview",
    "response",
    "development",
    "environment",
    "failure",
    "modes",
    "version",
    "collection",
    "indexing",
    "it's",
    "not",
    "don't",
    "checking",
    "scores",
    "small",
    "team",
    "one",
    "server",
    "&",
    "+",
    "vs",
    "vs.",
    "option",
    "options",
    "details",
    "detail",
    "section",
    "how-to",
    "tutorial",
    "demo",
    "project",
    "system",
    "process",
}
GENERIC_PATTERNS = (
    r"(step|part|day|module|lesson|chapter|phase|section|option|method|approach|stage)\s*\d+.*",
    r"\d+(\.\d+)*",
    r"v?\d+\.\d+.*",
)


def headings(markdown: str) -> list[str]:
    """`#`..`###` headings outside code blocks."""
    found, fenced = [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        match = re.match(r"(#{1,3})\s+(.+?)\s*#*\s*$", line)
        if match and not fenced:
            found.append(match.group(2))
    return found


def normalize(text: str) -> str:
    """Plain lowercase words: no markup, links, or punctuation at the ends."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>|\{#[^}]*\}|[`*_]{1,2}(?=\w|$)|(?<=\w)[`*]", "", text)
    text = text.replace("`", "").replace("’", "'").replace("\\", "")
    text = re.sub(r"^[^\w(]+", "", text)
    return " ".join(text.lower().split()).strip(" .:;!?,-–—")


def specific_heading(query: str) -> bool:
    words = query.split()
    return len(words) > 1 and not query.startswith(VAGUE_STARTS) and any(w not in GENERIC_WORDS for w in words)


def short_form(text: str) -> str | None:
    """What a user would type for this title or heading, or None if it's too
    long, too short, or generic."""
    text = re.sub(r"\s*\([^)]*\)?", "", normalize(text))
    text = re.sub(r"^(\d+[.)]|step \d+:?)\s+", "", text)
    text = re.split(r"\s*[:|–—]\s+|\s+-\s+|\?", text)[0]
    text = re.sub(r"^(how to|how do i|how does|what is|what are|an?|the)\s+", "", text)
    text = re.sub(r"\s+(in|with|on|for|using|and)\s+qdrant( cloud)?$", "", text)
    text = re.sub(r"^qdrant\s+(?=\w+\s+\w+)", "", text)
    text = text.strip(" .:;!?,-()\"'")
    words = text.split()
    if not 1 <= len(words) <= MAX_WORDS or len(text) < 3 or not re.search(r"[a-z]", text):
        return None
    if text in GENERIC or any(re.fullmatch(p, text) for p in GENERIC_PATTERNS):
        return None
    return text


def page_texts(pages: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """For each page path: `(source, raw text)` for its title and headings."""
    texts = {}
    for i, page in enumerate(pages, 1):
        found = [("title", page["title"])]
        found += [("heading", h) for h in headings(page_markdown(page["path"]))]
        texts[page["path"]] = found
        if i % 100 == 0:
            print(f"{i}/{len(pages)} pages read")
    return texts


def candidates(pages: list[dict]) -> dict[str, list[dict]]:
    """Unambiguous queries per section: `{"query", "path", "source"}`."""
    texts = page_texts(pages)
    # Uniqueness is checked against every title and heading on the site,
    # in raw normalized form and as a short form.
    seen_on = defaultdict(set)
    for path, items in texts.items():
        for _, text in items:
            for form in {normalize(text), short_form(text)}:
                if form:
                    seen_on[form].add(path)

    by_section = defaultdict(list)
    for page in pages:
        section = page["path"].strip("/").split("/")[0]
        used = set()
        for source, text in texts[page["path"]]:
            query = short_form(text)
            if not query or query in used or len(seen_on[query]) > 1:
                continue
            if source == "heading" and not specific_heading(query):
                continue
            used.add(query)
            by_section[section].append({"query": query, "path": page["path"], "source": source})
    return by_section


def sample(by_section: dict[str, list[dict]]) -> list[dict]:
    """Per section, at most one query per page, with about TITLE_SHARE of
    them from titles."""
    rng = random.Random(SEED)
    picked = []
    for section, quota in QUOTAS.items():
        items = by_section[section]
        by_page = defaultdict(lambda: defaultdict(list))
        for item in items:
            by_page[item["path"]][item["source"]].append(item)
        paths = sorted(by_page)
        rng.shuffle(paths)
        want_titles = round(quota * TITLE_SHARE)
        chosen = []
        for path in paths:
            if len(chosen) == quota:
                break
            titles_so_far = sum(c["source"] == "title" for c in chosen)
            order = ["title", "heading"] if titles_so_far < want_titles else ["heading", "title"]
            for source in order:
                if by_page[path][source]:
                    chosen.append(rng.choice(by_page[path][source]))
                    break
        picked += [
            {
                "query": c["query"],
                "section": section,
                "partition": "",
                "relevant": [c["path"]],
                "set": "generated",
                "source": c["source"],
            }
            for c in chosen
        ]
    return picked


def main(out_path: str) -> None:
    pages = [p for p in manifest() if p["path"].strip("/").split("/")[0] in SECTIONS]
    by_section = candidates(pages)
    queries = sample(by_section)
    with open(out_path, "w") as out:
        out.writelines(json.dumps(query) + "\n" for query in queries)
    counts = {s: sum(q["section"] == s for q in queries) for s in QUOTAS}
    titles = sum(q["source"] == "title" for q in queries)
    print(
        f"{len(pages)} pages, {sum(map(len, by_section.values()))} unambiguous queries, "
        f"{len(queries)} sampled {counts}, {titles} from titles"
    )
    print(f"{fetch.requests_sent} requests sent")


if __name__ == "__main__":
    main(sys.argv[1])
