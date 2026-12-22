"""Turn an export of logged searches into the real-query set of the eval.

The export is a list of `{id, ts, q, qs, ua, status}` rows from the admin API
(`/admin/api/requests?endpoint=search`). The search box searches as you
type, so most rows are partial queries ("qu", "quan" before "quantization").
They're dropped the same way the admin panel's top queries drop them: a
search counts as partial if the same user agent searched for a longer query
that starts with it within 10 seconds.

Writes one JSON line per distinct query, most searched first:
`{"query", "section", "partition", "searches", "users"}`, where `section`
and `partition` are the filters it was searched with most often.

    uv run build_real.py ~/Downloads/searches.json data/real_all.jsonl data/real.jsonl [--head 150 --tail 50]

To grow the set without relabeling, `--exclude data/real.jsonl` skips queries already sampled.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs

PARTIAL_QUERY_WINDOW_MS = 10_000


def normalize(query: str) -> str:
    return " ".join(query.split()).lower()


def is_partial(row: dict, later_rows: list[dict]) -> bool:
    query = row["q"].lower()
    for later in later_rows:
        if later["ts"] - row["ts"] > PARTIAL_QUERY_WINDOW_MS:
            return False
        later_query = later["q"].lower()
        if len(later_query) > len(query) and later_query.startswith(query):
            return True
    return False


def final_searches(rows: list[dict]) -> list[dict]:
    """The searches that weren't typed on the way to a longer one."""
    by_agent = defaultdict(list)
    for row in rows:
        if row["status"] == 200 and row.get("q"):
            by_agent[row.get("ua")].append(row)
    finals = []
    for agent_rows in by_agent.values():
        agent_rows.sort(key=lambda r: r["ts"])
        for i, row in enumerate(agent_rows):
            if not is_partial(row, agent_rows[i + 1 :]):
                finals.append(row)
    return finals


def main(
    export_path: str,
    out_path: str,
    sample_path: str | None = None,
    head: int = 150,
    tail: int = 50,
    exclude: set[str] | None = None,
) -> None:
    rows = json.loads(Path(export_path).read_text())
    finals = final_searches(rows)

    searches = Counter()
    users = defaultdict(set)
    filters = defaultdict(Counter)
    for row in finals:
        query = normalize(row["q"])
        params = parse_qs(row["qs"])
        section = params.get("section", [""])[0]
        partition = params.get("partition", [""])[0]
        searches[query] += 1
        users[query].add(row.get("ua"))
        filters[query][(section, partition)] += 1

    records = []
    for query, _ in sorted(searches.items(), key=lambda kv: (-len(users[kv[0]]), -kv[1])):
        (section, partition), _ = filters[query].most_common(1)[0]
        records.append(
            {
                "query": query,
                "section": section,
                "partition": partition,
                "searches": searches[query],
                "users": len(users[query]),
            }
        )

    with open(out_path, "w") as out:
        out.writelines(json.dumps(record) + "\n" for record in records)
    print(f"{len(rows)} rows, {len(finals)} final searches, {len(records)} distinct queries")

    if sample_path:
        sample = select([r for r in records if r["query"] not in (exclude or set())], head, tail)
        with open(sample_path, "w") as out:
            out.writelines(json.dumps(record) + "\n" for record in sample)
        print(f"{len(sample)} queries sampled into {sample_path}")


def is_noise(query: str) -> bool:
    """Queries with no right answer: one or two letters, tests, links, and
    probes for script or SQL injection (markup, escapes, or quote pairs)."""
    return (
        len(query) < 3
        or query in NOISE_QUERIES
        or re.fullmatch(r"test\d*", query) is not None
        or any(marker in query for marker in NOISE_MARKERS)
        or not any(c.isalpha() for c in query)
        or query.count("'") > 1
    )


NOISE_QUERIES = {"asdf", "hello", "zzq832x", "iframe", "script", "div", "svg", "style", "html", "innerhtml"}
NOISE_MARKERS = (
    "<",
    ">",
    "&lt;",
    "&gt;",
    "&#",
    "{",
    "}",
    "alert(",
    "onerror",
    "javascript:",
    "http://",
    "https://",
    "1=1",
    "../",
    "\x00",
    "oast.",
    "uniquemark",
)


def select(records: list[dict], head: int = 150, tail: int = 50, seed: int = 7) -> list[dict]:
    """The `head` queries searched by the most people, and `tail` random ones
    of the rest, so rarer, longer queries are represented too."""
    import random

    useful = [r for r in records if not is_noise(r["query"])]
    rest = [r for r in useful[head:] if len(r["query"]) >= 4]
    return useful[:head] + random.Random(seed).sample(rest, min(tail, len(rest)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export")
    parser.add_argument("out")
    parser.add_argument("sample", nargs="?")
    parser.add_argument("--head", type=int, default=150, help="the most searched queries to take")
    parser.add_argument("--tail", type=int, default=50, help="random rarer queries to add")
    parser.add_argument("--exclude", nargs="*", default=[], help="query files whose queries to skip")
    args = parser.parse_args()
    excluded = {
        json.loads(line)["query"]
        for path in args.exclude
        for line in Path(path).read_text().splitlines()
        if line.strip()
    }
    main(args.export, args.out, args.sample, args.head, args.tail, excluded)
