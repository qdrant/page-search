"""Per-query scores, the dev and test split, and summaries per query set."""

import hashlib
import math
import statistics
from collections import defaultdict
from typing import TypedDict

TOP_K = 5


class Score(TypedDict):
    rank: int | None
    rr: float
    hit1: bool
    hit5: bool
    ndcg5: float
    unjudged5: float


def page_key(url: str) -> str:
    """`/documentation/x/`, `documentation/x` and `/documentation/x/#y` are the same page."""
    return "/" + url.split("#")[0].split("?")[0].strip("/") + "/"


def split_of(query: str) -> str:
    """`dev` or `test`, fixed by a hash of the query text so it never changes."""
    text = " ".join(query.split()).lower()
    return "dev" if int(hashlib.md5(text.encode()).hexdigest(), 16) % 2 == 0 else "test"


def score(pages: list[str], relevant: list[str], judged: list[str] | None = None) -> Score:
    """Scores of one ranked list of pages. `judged` lists every page a judge has seen for the query."""
    relevant_keys = {page_key(p) for p in relevant}
    judged_keys = relevant_keys | {page_key(p) for p in judged or []}
    top = pages[:TOP_K]
    rank = next((i + 1 for i, page in enumerate(top) if page in relevant_keys), None)
    dcg = sum(1 / math.log2(i + 2) for i, page in enumerate(top) if page in relevant_keys)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant_keys), TOP_K)))
    return {
        "rank": rank,
        "rr": 1 / rank if rank else 0.0,
        "hit1": rank == 1,
        "hit5": rank is not None,
        "ndcg5": dcg / ideal if ideal else 0.0,
        "unjudged5": sum(page not in judged_keys for page in top) / len(top) if top else 0.0,
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, round(p / 100 * (len(values) - 1)))]


SCORE_FIELDS = ("mrr", "hit1", "hit5", "ndcg5", "unjudged5")


def answerable(result: dict) -> bool:
    """Whether the query has a relevant page. Queries without one score 0 for every system, so they're left out of means."""
    return bool(result.get("relevant"))


def summarize(results: list[dict]) -> list[dict]:
    """One row per query set: mean scores over answerable queries, errors, and latency over all queries."""
    by_set = defaultdict(list)
    for result in results:
        by_set[result["set"]].append(result)
    rows = []
    for name, items in sorted(by_set.items()):
        scored = [r for r in items if "error" not in r]
        latencies = [r["ms"] for r in scored]
        counted = [r for r in scored if answerable(r)]
        row = {"set": name, "queries": len(items), "answerable": len(counted), "errors": len(items) - len(scored)}
        for field in SCORE_FIELDS:
            source = "rr" if field == "mrr" else field
            row[field] = statistics.mean(float(r[source]) for r in counted) if counted else float("nan")
        row |= {
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95),
            "p99_ms": percentile(latencies, 99),
        }
        rows.append(row)
    return rows
