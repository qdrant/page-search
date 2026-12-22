"""Compare two runs: metrics per query set with paired 95% intervals, and the queries that moved.

    uv run compare.py results/old.jsonl results/new.jsonl [--labels data/real.labeled.jsonl ...]

With `--labels`, both runs are rescored against the current labels (after
pooling). Without it, each run is scored against the labels it was run with.
A difference whose interval excludes 0 is marked with *. Scores count only
answerable queries, the ones with a relevant page.
"""

import argparse

from labels import by_query, read_jsonl, rescore
from metrics import SCORE_FIELDS, answerable, score, summarize
from stats import paired_diff_ci

SHOWN_PAGES = 3
SOURCE = {"mrr": "rr"}


def scored(path: str, labels: dict[str, dict] | None) -> list[dict]:
    results = read_jsonl(path)
    if labels is not None:
        return rescore(results, labels)
    return [r if "error" in r else r | score(r["pages"], r.get("relevant", []), r.get("judged")) for r in results]


def key(result: dict) -> tuple:
    return result["set"], result["query"], result.get("section"), result.get("partition")


def value(result: dict | None, field: str) -> float:
    """A failed or missing query scores 0, and counts as fully unjudged."""
    if result is None or "error" in result:
        return 1.0 if field == "unjudged5" else 0.0
    return float(result[SOURCE.get(field, field)])


def metrics_table(a: list[dict], b: list[dict]) -> list[str]:
    rows_a = {r["set"]: r for r in summarize(a)}
    rows_b = {r["set"]: r for r in summarize(b)}
    by_a, by_b = {key(r): r for r in a}, {key(r): r for r in b}
    lines = [
        "| Set | Queries | "
        + " | ".join(f"{f} A | {f} B | Δ [95% CI]" for f in SCORE_FIELDS)
        + " | p50 ms A | p50 ms B |",
        "|" + "---|" * (4 + 3 * len(SCORE_FIELDS)),
    ]
    for name in sorted(rows_a.keys() | rows_b.keys()):
        keys = sorted(k for k in by_a.keys() & by_b.keys() if k[0] == name and answerable(by_a[k]))
        cells = [name, str(len(keys))]
        for field in SCORE_FIELDS:
            xs = [value(by_a[k], field) for k in keys]
            ys = [value(by_b[k], field) for k in keys]
            diff, low, high = paired_diff_ci(xs, ys)
            mark = "*" if low > 0 or high < 0 else ""
            cells += [
                f"{sum(xs) / len(xs):.3f}" if xs else "-",
                f"{sum(ys) / len(ys):.3f}" if ys else "-",
                f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]{mark}",
            ]
        cells += [
            f"{rows_a.get(name, {}).get('p50_ms', float('nan')):.0f}",
            f"{rows_b.get(name, {}).get('p50_ms', float('nan')):.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def rank_text(result: dict | None) -> str:
    if result is None or "error" in result:
        return "error" if result else "missing"
    return str(result["rank"]) if result["rank"] else "-"


def pages_text(result: dict | None) -> str:
    pages = (result or {}).get("pages") or []
    return "<br>".join(f"`{p}`" for p in pages[:SHOWN_PAGES]) or "(none)"


def changes(a: list[dict], b: list[dict]) -> tuple[list[str], list[str]]:
    """Rows of the queries that got better and worse, biggest change first."""
    by_a, by_b = {key(r): r for r in a}, {key(r): r for r in b}
    moved = []
    for k in by_a.keys() | by_b.keys():
        ra, rb = by_a.get(k), by_b.get(k)
        if rank_text(ra) != rank_text(rb):
            moved.append((value(rb, "mrr") - value(ra, "mrr"), k, ra, rb))
    moved.sort(key=lambda m: (-abs(m[0]), m[1]))

    def row(m: tuple) -> str:
        _, (set_name, query, _, _), ra, rb = m
        relevant = ", ".join(f"`{p}`" for p in (ra or rb).get("relevant") or []) or "(none)"
        return (
            f"| {set_name} | {query} | {rank_text(ra)} → {rank_text(rb)} | {relevant} "
            f"| {pages_text(ra)} | {pages_text(rb)} |"
        )

    return [row(m) for m in moved if m[0] > 0], [row(m) for m in moved if m[0] <= 0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--labels", nargs="+", help="rescore both runs against these label files")
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    labels = by_query(args.labels) if args.labels else None
    a, b = scored(args.a, labels), scored(args.b, labels)
    print(f"# {args.a} (A) vs {args.b} (B)\n")
    print("\n".join(metrics_table(a, b)))
    if args.metrics_only:
        return
    better, worse = changes(a, b)
    header = "| Set | Query | Rank A → B | Relevant | Top pages A | Top pages B |\n|---|---|---|---|---|---|"
    for title, rows in ((f"Better in B ({len(better)})", better), (f"Worse in B ({len(worse)})", worse)):
        print(f"\n## {title}\n")
        print("\n".join([header, *rows]) if rows else "None.")


if __name__ == "__main__":
    main()
